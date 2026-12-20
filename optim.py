"""Camera optimisation with a given loss, convergence metrics, learning-rate tuning tables and dataset loading.

Shared core of experiments 2-5.
"""
import time

import numpy as np
import pandas as pd
import torch

from config import (LOGF_T, ROT_T, T_SCALE, T_STEPS, TRANS_FRAC, cache_dir, dev)
from utils import pose_errors

try:
    from pytorch3d.transforms import axis_angle_to_matrix
except ModuleNotFoundError as exc:
    if exc.name != "pytorch3d":
        raise

    def axis_angle_to_matrix(w):
        """Rodrigues rotation with a finite derivative at a zero update."""
        x, y, z = w.unbind(-1)
        zero = torch.zeros_like(x)
        cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
        angle = w.norm(dim=-1)[:, None, None]
        identity = torch.eye(3, dtype=w.dtype, device=w.device)
        return identity + torch.sinc(angle / torch.pi) * cross + 0.5 * torch.sinc(angle / (2 * torch.pi)).square() * (cross @ cross)

# Losses that are always compared in the final experiments (the three "best ours" entries are picked by tuning).
FIXED_CHOSEN = ["Dir-only", "P-MSE", "PoseNet(b=10)", "PoseNet(b=100)", "SE3-geo", "Ray-Plucker", "DenseRay",
                "Reproj-px", "SoftSqrt(zf=1,s=4)", "SoftGridSqrt(zf=1,s=4,r=48)"]


# ======================================================================================
# Data
# ======================================================================================
def load_split(scenes):
    """Load cached scenes (written by exp1) into one batch of cameras, GT cameras and scene points."""
    C, G, P, SID, S = [], [], [], [], []
    for sc_ in scenes:
        d = torch.load(cache_dir() / f"scene_{sc_:03d}.pt", weights_only=False)
        n = d["cams"]["R"].shape[0]
        C.append(d["cams"])
        G.append({k: v.expand(n, *v.shape[1:]).contiguous() for k, v in d["gt"].items()})
        P.append(d["pts"][:512][None].expand(n, -1, -1).contiguous())
        SID += [sc_] * n
        S.append(d["s"])
    cams = {k: torch.cat([c[k] for c in C]).to(dev) for k in C[0]}
    gt = {k: torch.cat([g[k] for g in G]).to(dev) for k in G[0]}
    pts = torch.cat(P).to(dev)
    thr_t = TRANS_FRAC * (gt["t"] - pts.mean(1)).norm(dim=1)
    return dict(cams=cams, gt=gt, ctx=dict(pts=pts), thr_t=thr_t, sid=np.array(SID),
                s=np.concatenate(S), rot0=pose_errors(cams, gt)["rot_deg"].cpu().numpy())


# ======================================================================================
# Optimisation
# ======================================================================================
def optimize(fn, D, lr, steps=T_STEPS, snaps=None, snap_every=50, snap_steps=None,
             translation_scale=T_SCALE, objective_trace=None, acceptance_fn=None,
             acceptance_trace=None, backtracks=3, acceptance_subset_fn=None, camera_trace=None,
             rotation_threshold_deg=ROT_T, log_focal_threshold=LOGF_T):
    """Optimise every camera of D independently (Adam + cosine LR) to match its GT camera under loss `fn`.

    Parameters per camera: translation offset dt (scaled by T_SCALE), rotation increment w (axis-angle) and log-focal lf.
    Returns the record of the three normalised error components, shape (steps+1, 3, B); a camera has converged
    when all components are < 1. `snaps` captures selected steps; `camera_trace`, when supplied, captures every camera batch.
    """
    cam0, gt = D["cams"], D["gt"]
    if steps < 1:
        raise ValueError("Optimization requires at least one step")
    K0 = cam0["K"]
    dt = torch.zeros_like(cam0["t"], requires_grad=True)
    w = torch.zeros_like(dt, requires_grad=True)
    lf = torch.zeros_like(K0[:, 0, 0], requires_grad=True)
    opt = torch.optim.Adam([dt, w, lf], lr=lr, eps=1e-12)
    parameters = [dt, w, lf]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    rec = []
    def camera():
        K = K0.clone()
        K[:, 0, 0] = K0[:, 0, 0] * lf.exp()
        K[:, 1, 1] = K0[:, 1, 1] * lf.exp()
        return dict(K=K, R=cam0["R"] @ axis_angle_to_matrix(w), t=cam0["t"] + translation_scale * dt)

    accepted_value = None
    for it in range(steps + 1):
        c = camera()
        capture_snapshot = snaps is not None and (it in snap_steps if snap_steps is not None else it % snap_every == 0)
        if capture_snapshot or camera_trace is not None:
            captured = {k: v.detach().clone() for k, v in c.items()}
            if capture_snapshot:
                snaps.append(captured)
            if camera_trace is not None:
                camera_trace.append(captured)
        with torch.no_grad():
            e = pose_errors(c, gt)
            comp = torch.stack([e["rot_deg"] / rotation_threshold_deg, e["trans"] / D["thr_t"],
                                e["logf"] / log_focal_threshold])
            rec.append(torch.nan_to_num(comp, nan=1e6, posinf=1e6, neginf=1e6))
        if acceptance_fn is not None:
            with torch.no_grad():
                if accepted_value is None:
                    accepted_value = acceptance_fn(c).detach().clone()
                if acceptance_trace is not None:
                    acceptance_trace.append(accepted_value.clone())
        if it == steps and objective_trace is None:
            break
        if it == steps:
            with torch.no_grad():
                values = fn(c, gt, D["ctx"])
        else:
            values = fn(c, gt, D["ctx"])
        if objective_trace is not None:
            objective_trace.append(values.detach().clone())
        if it == steps:
            break
        loss = values.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if acceptance_fn is not None:
            for param in parameters:
                if param.grad is not None:
                    param.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            before = [p.detach().clone() for p in parameters]
        opt.step()
        if acceptance_fn is not None:
            # Use gradients of the smooth surrogate to propose a camera, then
            # accept only a physically valid, non-worsening measured RGB score.
            with torch.no_grad():
                deltas = [p - old for p, old in zip(parameters, before)]
                accepted = torch.zeros_like(accepted_value, dtype=torch.bool)
                for retry in range(backtracks):
                    for p, old, delta in zip(parameters, before, deltas):
                        mask = accepted.reshape(-1, *([1] * (p.ndim - 1)))
                        p.copy_(torch.where(mask, p, old + delta * (0.5**retry)))
                    proposal = camera()
                    if acceptance_subset_fn is not None:
                        pending = torch.nonzero(~accepted, as_tuple=True)[0]
                        score = torch.full_like(accepted_value, float("inf"))
                        score[pending] = acceptance_subset_fn({key: value[pending] for key, value in proposal.items()}, pending)
                    else:
                        score = acceptance_fn(proposal)
                    take = ~accepted & torch.isfinite(score) & (score < accepted_value)
                    accepted_value = torch.where(take, score, accepted_value)
                    accepted |= take
                    if accepted.all():
                        break
                for p, old in zip(parameters, before):
                    mask = accepted.reshape(-1, *([1] * (p.ndim - 1)))
                    p.copy_(torch.where(mask, p, old))
                    for name in ("exp_avg", "exp_avg_sq"):
                        state = opt.state[p].get(name)
                        if state is not None:
                            state.mul_(mask)
        sched.step()
    return torch.stack(rec)


def metrics_from_record(Rc):
    """Convergence metrics from an error record (T+1, 3, B).

    ttc = first step after which the camera stays converged (T if it never does);
    speed = 1 - ttc/T, speed_hit = same with the first hit instead, speed90 = 90% error reduction.
    """
    comp = Rc.max(1).values
    succ = comp < 1
    T = comp.shape[0] - 1
    full = torch.full_like(comp[0], float(T))
    hit = torch.where(succ.any(0), succ.float().argmax(0).float(), full)
    bad = ~succ
    last_bad = (T - bad.flip(0).float().argmax(0)).float()
    stable = torch.where(bad.any(0), last_bad + 1, torch.zeros_like(last_bad))
    stable = torch.where(succ[-1], stable, full)
    red = comp <= 0.1 * comp[0]
    t90 = torch.where(red.any(0), red.float().argmax(0).float(), full)
    return dict(succ_final=succ[-1].float(), speed=1 - stable / T, speed_hit=1 - hit / T,
                speed90=1 - t90 / T, ttc=stable, comp_final=comp[-1], comp0=comp[0])


def time_per_step(fn, D, lr, reps=3, steps=30):
    """Median ms/step over `reps` repetitions after a warm-up (a single run is noisy and includes CUDA warm-up)."""
    optimize(fn, D, lr, steps=10)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.time()
        optimize(fn, D, lr, steps=steps)
        torch.cuda.synchronize()
        ts.append((time.time() - t0) / steps * 1e3)
    return float(np.median(ts))


def run_loss(fn, D, lr, timeit=False):
    """Optimise all cameras of D with `fn`. Returns (per-camera metrics DataFrame, success-vs-step curve, ms/step)."""
    Rc = optimize(fn, D, lr)
    m = metrics_from_record(Rc)
    df = pd.DataFrame({k: v.cpu().numpy() for k, v in m.items()})
    df["sid"], df["rot0"], df["s"] = D["sid"], D["rot0"], D["s"]
    ts = torch.arange(T_STEPS + 1, device=dev)[:, None]
    curve = ((m["ttc"][None] <= ts) & m["succ_final"].bool()[None]).float().mean(1).cpu().numpy()
    ms = time_per_step(fn, D, lr) if timeit else float("nan")
    return df, curve, ms


# ======================================================================================
# Learning-rate tuning results (written by exp2, read by exp2-exp5)
# ======================================================================================
def tuning_path():
    return cache_dir() / "exp2_tuning.csv"


def best_lr_table(tune):
    """One row per loss: the learning rate with the highest tuning score."""
    return tune.loc[tune.groupby("loss").score.idxmax()].set_index("loss")


def load_best_lr():
    if not tuning_path().exists():
        raise FileNotFoundError(f"{tuning_path()} not found; run exp2_convergence.py --stage run first")
    return best_lr_table(pd.read_csv(tuning_path()))


def chosen_losses(best):
    """Losses reported in the final comparisons: best Hard / Soft / SoftGrid (by tuning score) + fixed ones."""
    pick = lambda g: best[best.group == g].score.idxmax()
    return [pick("ours-hard"), pick("ours-soft"), pick("ours-softgrid")] + FIXED_CHOSEN
