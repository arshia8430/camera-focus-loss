"""Experiment 8: Scenarios evaluating geometric losses vs. plain pose MSE, measured with surface overlap (NSO),
dense correspondence re-projection error (DCRE), and DINO feature similarity (sim_dino).

Updated with:
  1. Multi-scale synthetic procedural indoor scenes (`synth_scene.py`).
  2. Deterministic, geometrically sound scenario cam generators (S0-S5).
  3. Evaluation every 30 steps (0, 30, 60, ..., 300) including PyTorch DINO feature similarity.
"""
import argparse
import json
import math
import re
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
import torchvision.transforms as T
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

from config import (CFG, IMG, LOGF_T, ROT_T, T_SCALE, TEST_SCENES, TRANS_FRAC, cache_dir, dev, exp_dir, seed_all,
                    set_results_dir)
from losses import LOSSES
from optim import chosen_losses, load_best_lr
from synth_scene import (MIN_MED, MIN_NEAR, ZNEAR, build_scenario_cams, make_scene, render_batch, sample_gt,
                         to_p3d)
from utils import cat_cams, holm, idx_cams, look_at_R, make_K, n_cams, pose_errors, to_tensor
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection
# ======================================================================================
# Constants
# ======================================================================================
EXP8_VERSION = "v3_synth_dino"
T_STEPS = 300                  # optimisation steps (cosine schedule)
CAL_STEPS = 500                # calibration check steps
METRIC_EVERY = 30              # metric evaluated at steps 0, 30, 60, ..., 300
GIF_EVERY = 5                  # snapshot / GIF frame every 5 steps
N_GT = 4                       # GT cameras per scenario
N_PER = 10                     # perturbed cameras per GT and scenario
N_EVAL_PER_GT = 3              # cameras per GT evaluated in metric stage
DEPTH_RES = 64                 # resolution of depth maps used by metrics
TAU = 0.03                     # relative depth tolerance of NSO visibility test
N_GIF = 20                     # GIFs per scenario
GIF_SEED = 11
PITCH_MAX = 0.7                # rad, pitch is clipped to +-PITCH_MAX in optimization
CAL_SCENES = [0, 1, 2]         # calibration scenes
EVAL_STEPS = list(range(0, T_STEPS + 1, METRIC_EVERY))
D2R = math.pi / 180.0
_trapz = getattr(np, "trapezoid", None) or np.trapz

SCEN_TITLES = {
    "S0": "S0 control (tiny perturbation)",
    "S1": "S1 different pose, same surface (strafe + turn)",
    "S2": "S2 near camera, strong view change (occlusion)",
    "S3": "S3 far camera, large shared surface",
    "S4a": "S4a focal length only",
    "S4b": "S4b dolly-zoom",
    "S4c": "S4c far + different FOV",
    "S5": "S5 large yaw",
}
SCENARIOS = list(SCEN_TITLES)

# DINO Feature Extractor setup
_DINO_MODEL = None
_DINO_TRANSFORM = T.Compose([
    T.Resize((224, 224), antialias=True),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_dino_model():
    global _DINO_MODEL
    if _DINO_MODEL is None:
        try:
            _DINO_MODEL = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True).to(dev)
        except Exception:
            _DINO_MODEL = torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True).to(dev)
        _DINO_MODEL.eval()
    return _DINO_MODEL


@torch.no_grad()
def compute_dino_similarity(img_cams, img_gtr):
    """Computes Cosine Similarity of DINO features between rendered RGB images img_cams and img_gtr (B, 3, H, W)."""
    model = get_dino_model()
    feat_cams = model(_DINO_TRANSFORM(img_cams))
    feat_gtr = model(_DINO_TRANSFORM(img_gtr))
    sim = Fnn.cosine_similarity(feat_cams, feat_gtr, dim=1)
    return sim.cpu().numpy()


# ======================================================================================
# Loss Setup & Setup Meta
# ======================================================================================
def loss_setup():
    best = load_best_lr()
    ours = chosen_losses(best)[:3]
    names = ["P-MSE", "SE3-geo"] + ours
    return names, {n: float(best.loc[n, "lr"]) for n in names}


def label(name, lr, ascii_=False):
    m = re.match(r"(Hard|Soft|SoftGrid)\((.*)\)", name)
    if not m:
        return f"{name} (lr={lr:g})"
    sym = {"zf": "z_f", "s": "s" if ascii_ else "σ", "r": "r" if ascii_ else "ρ"}
    kv = [p.split("=") for p in m.group(2).split(",")]
    return f"{m.group(1)} ({', '.join(f'{sym[k]}={v}' for k, v in kv)}, lr={lr:g})"


def loss_colors(names):
    cols = {"P-MSE": "#404040", "SE3-geo": "#a6a6a6"}
    for n, c in zip(names[2:], ["#9ecae1", "#4292c6", "#08519c"]):
        cols[n] = c
    return cols


def save_meta(names, lrs):
    meta = dict(version=EXP8_VERSION, losses=names, lr=lrs, T_STEPS=T_STEPS, T_SCALE=T_SCALE, TAU=TAU,
                DEPTH_RES=DEPTH_RES, METRIC_EVERY=METRIC_EVERY, GIF_EVERY=GIF_EVERY, N_GT=N_GT, N_PER=N_PER,
                N_EVAL_PER_GT=N_EVAL_PER_GT, optimizer="Adam(eps=1e-12), cosine to 1%")
    json.dump(meta, open(exp_dir("exp8") / "meta.json", "w"), indent=1)


def load_meta():
    return json.json.load(open(exp_dir("exp8") / "meta.json"))


# ======================================================================================
# Camera Parametrisation & Optimisation
# ======================================================================================
def cam_from_params(eye, yaw, pitch, f, roll):
    d = torch.stack([torch.cos(pitch) * torch.cos(yaw), torch.sin(pitch), torch.cos(pitch) * torch.sin(yaw)], 1)
    return dict(K=make_K(f), R=look_at_R(eye, eye + d, roll), t=eye)


def cam_angles(cam):
    fwd = cam["R"][:, :, 2]
    return torch.atan2(fwd[:, 2], fwd[:, 0]), torch.asin(fwd[:, 1].clamp(-1, 1))


def cam_roll(cam):
    eye, fwd = cam["t"], cam["R"][:, :, 2]
    R0 = look_at_R(eye, eye + fwd, torch.zeros(len(eye), device=dev))
    M = R0.transpose(1, 2) @ cam["R"]
    return torch.atan2(M[:, 1, 0], M[:, 0, 0])


def expand_cam(c, n):
    return {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in c.items()}


def to_dev(c):
    return {k: v.to(dev) for k, v in c.items()}


def param_success(err, thr_t):
    return (err[..., 0] < ROT_T) & (err[..., 1] < thr_t) & (err[..., 2] < LOGF_T)


def optimize_lookat(fn, cam0, gt, lr, steps=T_STEPS, snap_every=GIF_EVERY):
    B = n_cams(cam0)
    eye0, f0 = cam0["t"], cam0["K"][:, 0, 0]
    yaw0, pitch0 = cam_angles(cam0)
    roll = cam_roll(gt)
    dt = torch.zeros(B, 3, device=dev, requires_grad=True)
    dy = torch.zeros(B, device=dev, requires_grad=True)
    dp = torch.zeros(B, device=dev, requires_grad=True)
    lf = torch.zeros(B, device=dev, requires_grad=True)
    opt = torch.optim.Adam([dt, dy, dp, lf], lr=lr, eps=1e-12)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    snaps, errs = [], []
    for it in range(steps + 1):
        eye, yaw = eye0 + T_SCALE * dt, yaw0 + dy
        pitch = (pitch0 + dp).clamp(-PITCH_MAX, PITCH_MAX)
        c = cam_from_params(eye, yaw, pitch, f0 * torch.exp(lf), roll)
        if it % snap_every == 0:
            with torch.no_grad():
                e = pose_errors(c, gt)
                snaps.append(torch.cat([eye, yaw[:, None], pitch[:, None], lf[:, None]], 1).detach().clone())
                errs.append(torch.stack([e["rot_deg"], e["trans"], e["logf"]], 1))
        if it == steps:
            break
        loss = fn(c, gt, None).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return torch.stack(snaps), torch.nan_to_num(torch.stack(errs), nan=1e6, posinf=1e6, neginf=1e6)


def cams_from_snaps(sn, f0, roll):
    return cam_from_params(sn[:, :3], sn[:, 3], sn[:, 4], f0 * torch.exp(sn[:, 5]), roll)


# ======================================================================================
# Metrics: Depth Rendering, NSO, DCRE
# ======================================================================================
def _kres(K, res):
    s = res / IMG
    K2 = K.clone()
    K2[:, 0, 0], K2[:, 1, 1] = K[:, 0, 0] * s, K[:, 1, 1] * s
    K2[:, 0, 2], K2[:, 1, 2] = (K[:, 0, 2] + .5) * s - .5, (K[:, 1, 2] + .5) * s - .5
    return K2


def _p3d_res(cam, res):
    Rwc = cam["R"].transpose(1, 2)
    tvec = -(Rwc @ cam["t"][:, :, None])[:, :, 0]
    size = torch.tensor([[res, res]], dtype=torch.float32, device=dev).expand(n_cams(cam), 2)
    cams = cameras_from_opencv_projection(Rwc, tvec, _kres(cam["K"], res), size)
    cams.znear = torch.full((n_cams(cam),), ZNEAR, dtype=torch.float32, device=dev)
    return cams


from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
_raster = MeshRasterizer(raster_settings=RasterizationSettings(image_size=DEPTH_RES, blur_radius=0.0, faces_per_pixel=1))


@torch.no_grad()
def render_depth(mesh, cam, res=DEPTH_RES, bs=64):
    assert res == DEPTH_RES
    out = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        z = _raster(mesh.extend(n_cams(c)), cameras=_p3d_res(c, res)).zbuf[..., 0]
        out.append(torch.where(z > 0, z, torch.zeros_like(z)))
    return torch.cat(out)


_GRID = {}


def _grid(res):
    if res not in _GRID:
        j, i = torch.meshgrid(torch.arange(res, device=dev), torch.arange(res, device=dev), indexing="ij")
        _GRID[res] = (i.flatten().float(), j.flatten().float())
    return _GRID[res]


def unproject(cam, D):
    res = D.shape[-1]
    K = _kres(cam["K"], res)
    u, v = _grid(res)
    d = D.flatten(1)
    x = (u[None] - K[:, 0, 2, None]) / K[:, 0, 0, None] * d
    y = (v[None] - K[:, 1, 2, None]) / K[:, 1, 1, None] * d
    pc = torch.stack([x, y, d], -1)
    return cam["t"][:, None] + pc @ cam["R"].transpose(1, 2)


def to_cam_pixels(cam, X, res):
    K = _kres(cam["K"], res)
    pc = (X - cam["t"][:, None]) @ cam["R"]
    z = pc[..., 2]
    zc = z.clamp_min(1e-6)
    return K[:, 0, 0, None] * pc[..., 0] / zc + K[:, 0, 2, None], K[:, 1, 1, None] * pc[..., 1] / zc + K[:, 1, 2, None], z


@torch.no_grad()
def nso_dir(ca, Da, cb, Db, tau=TAU):
    B, res = Da.shape[0], Da.shape[-1]
    va = Da.flatten(1) > 0
    u, v, z = to_cam_pixels(cb, unproject(ca, Da), res)
    ui, vi = u.round().long(), v.round().long()
    Dbf = Db.flatten(1)
    vis = torch.zeros_like(va)
    for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        uu, vv = ui + du, vi + dv
        inside = (uu >= 0) & (uu < res) & (vv >= 0) & (vv < res)
        d = Dbf.gather(1, vv.clamp(0, res - 1) * res + uu.clamp(0, res - 1))
        vis |= inside & (d > 0) & ((z - d).abs() <= tau * d)
    vis &= va & (z > 0) & (ui >= 0) & (ui < res) & (vi >= 0) & (vi < res)
    return vis.float().sum(1) / va.float().sum(1).clamp_min(1), vis.view(B, res, res)


@torch.no_grad()
def dcre_dir(ca, Da, cb, deltas=(0.01, 0.05)):
    res = Da.shape[-1]
    va = Da.flatten(1) > 0
    u, v, z = to_cam_pixels(cb, unproject(ca, Da), res)
    gu, gv = _grid(res)
    err = torch.sqrt((u - gu) ** 2 + (v - gv) ** 2) / (res * math.sqrt(2))
    inb = (z > 0) & (u >= -.5) & (u < res - .5) & (v >= -.5) & (v < res - .5)
    err = torch.where(inb, err, torch.ones_like(err)).clamp(max=1.0)
    n = va.float().sum(1).clamp_min(1)
    return (err * va).sum(1) / n, [((err <= dl) & va).float().sum(1) / n for dl in deltas]


@torch.no_grad()
def pair_metrics(cc, Dc, cg, Dg, tau=TAU, bs=256, want_vis=False):
    keys = ["nso_ab", "nso_ba", "nso_min", "nso_sym", "dcre_gc", "dcre_cg", "dcre_sym", "al01", "al05"]
    out = {k: [] for k in keys}
    vis_all = []
    for i in range(0, n_cams(cc), bs):
        sl = slice(i, i + bs)
        c, g, dc, dg = idx_cams(cc, sl), idx_cams(cg, sl), Dc[sl], Dg[sl]
        ab, vis = nso_dir(c, dc, g, dg, tau)
        ba, _ = nso_dir(g, dg, c, dc, tau)
        e_gc, al = dcre_dir(g, dg, c)
        e_cg, _ = dcre_dir(c, dc, g)
        for k, v in zip(keys, [ab, ba, torch.minimum(ab, ba), (ab + ba) / 2, e_gc, e_cg, (e_gc + e_cg) / 2, al[0], al[1]]):
            out[k].append(v.cpu())
        if want_vis:
            vis_all.append(vis.cpu())
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    if want_vis:
        res["vis"] = torch.cat(vis_all)
    return res


# ======================================================================================
# Stage Pairs (Deterministic synthetic generation)
# ======================================================================================
def pairs_path(seed):
    return cache_dir() / f"exp8_pairs_{seed:03d}.pt"


def load_pairs(seed):
    return torch.load(pairs_path(seed), weights_only=False)


def build_pairs(seed):
    sc = make_scene(seed, textured=True)
    g_rng = np.random.default_rng(8000 + seed)
    unit = float(sc["unit"])

    gts_list = [sample_gt(g_rng, sc) for _ in range(N_GT)]
    gts = cat_cams(gts_list)
    roll = cam_roll(gts).cpu().numpy()
    f0 = gts["K"][:, 0, 0].cpu().numpy()

    scen, counts = {}, []
    for name in SCENARIOS:
        rows = []
        for gi in range(N_GT):
            gt1 = idx_cams(gts, [gi])
            cams_dict = build_scenario_cams(name, gt1, sc, n_cams_=N_PER, seed=gi * 100 + seed)
            cam = cam_from_params(to_tensor(cams_dict["eye"]), to_tensor(cams_dict["yaw"]),
                                  to_tensor(cams_dict["pitch"]), to_tensor(cams_dict["f"]),
                                  torch.full((N_PER,), float(roll[gi]), device=dev))
            e = pose_errors(cam, expand_cam(gt1, N_PER))
            rot, trans = e["rot_deg"].cpu().numpy(), e["trans"].cpu().numpy()

            Dc = render_depth(sc["mesh"], cam)
            Dg = render_depth(sc["mesh"], gt1)
            met = pair_metrics(cam, Dc, expand_cam(gt1, N_PER), Dg.expand(N_PER, -1, -1))

            for k in range(N_PER):
                rows.append(dict(
                    eye=cams_dict["eye"][k], yaw=cams_dict["yaw"][k], pitch=cams_dict["pitch"][k],
                    f=cams_dict["f"][k], gt=gi, nso_ab=met["nso_ab"][k], nso_ba=met["nso_ba"][k],
                    nso_min=met["nso_min"][k], rot=rot[k], trans=trans[k], lf=float(cams_dict["lf"][k])
                ))

        rank = np.tile(np.arange(N_PER), N_GT)
        scen[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        scen[name]["rank"] = rank
        counts.append(dict(scene=seed, scenario=name, n=len(rows), used=True))

    torch.save(dict(version=EXP8_VERSION, scene=seed, gts={k: v.cpu() for k, v in gts.items()},
                    roll=roll, scen=scen, counts=counts), pairs_path(seed))


def stage_pairs():
    seed_all(CFG["seed"])
    seeds = CAL_SCENES + list(TEST_SCENES)
    for seed in seeds:
        f = pairs_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("version") == EXP8_VERSION:
            continue
        t0 = time.time()
        build_pairs(seed)
        print(f"pairs scene {seed} ready ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()


# ======================================================================================
# Stage Opt
# ======================================================================================
def opt_path(seed):
    return cache_dir() / f"exp8_opt_{seed:03d}.pt"


def load_opt(seed):
    return torch.load(opt_path(seed), weights_only=False)


def scene_batch(P):
    names = [n for n in SCENARIOS if n in P["scen"]]
    cams, sid, cidx, gidx, rank = [], [], [], [], []
    gts = to_dev(P["gts"])
    for si, n in enumerate(names):
        s = P["scen"][n]
        gi = torch.as_tensor(s["gt"], device=dev)
        roll = to_tensor(P["roll"])[gi]
        cams.append(cam_from_params(to_tensor(s["eye"]), to_tensor(s["yaw"]), to_tensor(s["pitch"]),
                                    to_tensor(s["f"]), roll))
        m = len(s["gt"])
        sid.append(np.full(m, si))
        cidx.append(np.arange(m))
        gidx.append(s["gt"])
        rank.append(s["rank"])
    gidx = np.concatenate(gidx)
    gt = {k: v[torch.as_tensor(gidx, device=dev)] for k, v in gts.items()}
    return cat_cams(cams), gt, dict(names=names, scen_id=np.concatenate(sid), cam_idx=np.concatenate(cidx),
                                    gt_idx=gidx, rank=np.concatenate(rank))


def stage_opt():
    seed_all(CFG["seed"])
    names, lrs = loss_setup()
    save_meta(names, lrs)
    for seed in CAL_SCENES + list(TEST_SCENES):
        f = opt_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("version") == EXP8_VERSION:
            continue
        P = load_pairs(seed)
        cam0, gt, meta = scene_batch(P)
        snaps, errs, ms = {}, {}, {}
        for L in names:
            torch.cuda.synchronize()
            t0 = time.time()
            s, e = optimize_lookat(LOSSES[L][0], cam0, gt, lrs[L], T_STEPS, GIF_EVERY)
            torch.cuda.synchronize()
            ms[L] = (time.time() - t0) / T_STEPS * 1e3
            snaps[L], errs[L] = s.cpu(), e.cpu()
        torch.save(dict(version=EXP8_VERSION, scene=seed, steps=T_STEPS, losses=names, snaps=snaps, errs=errs, ms=ms, **meta), f)
        print(f"opt scene {seed}: completed")


# ======================================================================================
# Stage Metric (Includes NSO, DCRE and DINO feature similarity)
# ======================================================================================
def metric_scene(seed, names):
    P, O = load_pairs(seed), load_opt(seed)
    sc = make_scene(seed, textured=True)
    cam0, gt_all, meta = scene_batch(P)
    sel = np.nonzero(meta["rank"] < N_EVAL_PER_GT)[0]
    sel_t = torch.as_tensor(sel, device=dev)
    gts = to_dev(P["gts"])
    Dgt = render_depth(sc["mesh"], gts)
    thr_gt = TRANS_FRAC * (gts["t"] - sc["pts"].mean(0)).norm(dim=1)
    f0, roll = cam0["K"][sel_t, 0, 0], cam_roll(idx_cams(gt_all, sel_t))
    gi = torch.as_tensor(meta["gt_idx"][sel], device=dev)
    ks = [s // GIF_EVERY for s in EVAL_STEPS]
    nk, ns = len(ks), len(sel)

    # Render GT RGBs for DINO
    gtr_all = idx_cams(gts, gi)
    img_gtr_all, _ = render_batch(sc["mesh"], gtr_all)

    frames = []
    for L in names:
        sn = O["snaps"][L][ks][:, sel].to(dev)
        err = O["errs"][L][ks][:, sel].to(dev)
        bad = ~torch.isfinite(sn).all(-1)
        sn = torch.where(bad[..., None], sn[:1].expand_as(sn), sn)

        flat = sn.reshape(nk * ns, 6)
        rep = lambda x: x.repeat(nk)
        cams = cams_from_snaps(flat, rep(f0), rep(roll))
        gtr = idx_cams(gts, rep(gi))
        D = render_depth(sc["mesh"], cams)
        m = pair_metrics(cams, D, gtr, Dgt[rep(gi)])

        # Compute RGB renders & DINO similarity for metric steps
        img_cams, _ = render_batch(sc["mesh"], cams)
        img_gtr_rep = img_gtr_all.repeat(nk, 1, 1, 1)
        sim_dino = compute_dino_similarity(img_cams, img_gtr_rep)

        badf = bad.reshape(-1).cpu().numpy()
        for k in ("nso_ab", "nso_ba", "nso_min", "nso_sym", "al01", "al05"):
            m[k][badf] = 0.0
        for k in ("dcre_gc", "dcre_cg", "dcre_sym"):
            m[k][badf] = 1.0
        sim_dino[badf] = 0.0

        succ = param_success(err.reshape(-1, 3), rep(thr_gt[gi])).cpu().numpy()
        df = pd.DataFrame(m)
        df["sim_dino"] = sim_dino
        df["rot_deg"], df["trans"], df["logf"] = err.reshape(-1, 3).cpu().numpy().T
        df["succ"] = succ
        df["scene"], df["loss"] = seed, L
        df["step"] = np.repeat(EVAL_STEPS, ns)
        df["gt"] = np.tile(meta["gt_idx"][sel], nk)
        df["cam"] = np.tile(meta["cam_idx"][sel], nk)
        df["scenario"] = np.tile(np.array(meta["names"])[meta["scen_id"][sel]], nk)
        frames.append(df)

    make_scene.cache_clear()
    return pd.concat(frames, ignore_index=True)


def stage_metric():
    seed_all(CFG["seed"])
    names = load_meta()["losses"]
    parts = []
    for seed in TEST_SCENES:
        t0 = time.time()
        parts.append(metric_scene(seed, names))
        print(f"metric scene {seed}: {len(parts[-1])} rows ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(exp_dir("exp8") / "exp8_metric.csv.gz", index=False)


# ======================================================================================
# Stage Analyze (3-Panel Plots: NSO_min, DCRE, sim_dino)
# ======================================================================================
def cluster_mean_ci(v, scenes, B=1000, seed=0):
    v, scenes = np.asarray(v, float), np.asarray(scenes)
    ok = ~np.isnan(v)
    v, scenes = v[ok], scenes[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    u, inv = np.unique(scenes, return_inverse=True)
    S = np.bincount(inv, weights=v, minlength=len(u))
    C = np.bincount(inv, minlength=len(u)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    bm = S[idx].sum(1) / np.maximum(C[idx].sum(1), 1)
    return S.sum() / C.sum(), *np.percentile(bm, [2.5, 97.5])


def plot_scenario(df, scen, names, lrs, out):
    cols = loss_colors(names)
    d = df[df.scenario == scen]
    n_cam = d[["scene", "gt", "cam"]].drop_duplicates().shape[0]
    n_sc = d.scene.nunique()

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    metrics_spec = [
        ("nso_min", "NSO_min (higher = better)"),
        ("dcre_gc", "DCRE (lower = better)"),
        ("sim_dino", "DINO Similarity (higher = better)")
    ]

    for a, (col, ttl) in zip(ax, metrics_spec):
        for L in names:
            dl = d[d.loss == L]
            st, mu, lo, hi = [], [], [], []
            for s in EVAL_STEPS:
                ds = dl[dl.step == s]
                m_, l_, h_ = cluster_mean_ci(ds[col].values, ds.scene.values)
                st.append(s)
                mu.append(m_)
                lo.append(l_)
                hi.append(h_)
            a.plot(st, mu, "-o", ms=3, color=cols[L], label=label(L, lrs[L]))
            a.fill_between(st, lo, hi, color=cols[L], alpha=.18, lw=0)
        a.set_title(ttl)
        a.set_xlabel("optimisation step")
        a.set_ylabel(col)
        a.set_xlim(0, T_STEPS)
        a.grid(alpha=.3)

    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(SCEN_TITLES[scen])
    fig.tight_layout(rect=(0, .03, 1, .95))
    fig.savefig(out / "figs" / f"curve_{scen}.png", dpi=140)
    plt.close(fig)


def stage_analyze():
    out = exp_dir("exp8")
    (out / "figs").mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    df = pd.read_csv(out / "exp8_metric.csv.gz")
    scens = [s for s in SCENARIOS if s in set(df.scenario)]
    for s in scens:
        plot_scenario(df, s, names, lrs, out)
    print("analysis finished")


# ======================================================================================
# Stage GIFs (Includes DINO score in overlays)
# ======================================================================================
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_gif(sc, P, O, si, cj, names, lrs, gif_path, scene, font, fsmall):
    s = P["scen"][O["names"][si]]
    b = int(np.nonzero((O["scen_id"] == si) & (O["cam_idx"] == cj))[0][0])
    gi = int(s["gt"][cj])
    nF = O["snaps"][names[0]].shape[0]
    gts = to_dev(P["gts"])
    gt1 = idx_cams(gts, [gi])
    f0 = torch.full((nF,), float(s["f"][cj]), device=dev)
    roll = torch.full((nF,), float(P["roll"][gi]), device=dev)

    cam_l = []
    for L in names:
        sn = O["snaps"][L][:, b].to(dev)
        bad = ~torch.isfinite(sn).all(-1)
        sn = torch.where(bad[:, None], sn[:1].expand_as(sn), sn)
        cam_l.append(cams_from_snaps(sn, f0, roll))
    cams = cat_cams(cam_l)
    n = n_cams(cams)

    img, _ = render_batch(sc["mesh"], cams)
    gt_img, _ = render_batch(sc["mesh"], gt1)
    sim_dino_all = compute_dino_similarity(img, gt_img.repeat(n, 1, 1, 1))

    D = render_depth(sc["mesh"], cams)
    Dg = render_depth(sc["mesh"], gt1)
    m = pair_metrics(cams, D, expand_cam(gt1, n), Dg.expand(n, -1, -1), want_vis=True)

    nso = m["nso_min"].reshape(len(names), nF)
    dcre = m["dcre_gc"].reshape(len(names), nF)
    dino_s = sim_dino_all.reshape(len(names), nF)

    gt_u8 = (gt_img[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    W, HDR, TXT = IMG * (1 + len(names)), 24, 60
    frames = []
    for k in range(nF):
        cv = Image.new("RGB", (W, HDR + IMG + TXT), "white")
        d = ImageDraw.Draw(cv)
        d.text((6, 4), f"{SCEN_TITLES[O['names'][si]]} | step {k * GIF_EVERY:3d}/{T_STEPS}", fill="black", font=font)
        cv.paste(Image.fromarray(gt_u8), (0, HDR))
        d.text((4, HDR + IMG + 4), "GT camera", fill="black", font=font)
        for p, L in enumerate(names, start=1):
            u8 = (img[(p - 1) * nF + k].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
            cv.paste(Image.fromarray(u8), (p * IMG, HDR))
            d.text((p * IMG + 4, HDR + IMG + 3), label(L, lrs[L], ascii_=True), fill="black", font=fsmall)
            d.text((p * IMG + 4, HDR + IMG + 18), f"NSO {nso[p - 1, k]:.3f} | DCRE {dcre[p - 1, k]:.3f}", fill="black", font=font)
            d.text((p * IMG + 4, HDR + IMG + 34), f"DINO {dino_s[p - 1, k]:.3f}", fill="black", font=font)
        frames.append(cv)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=70, loop=0)


def stage_gifs():
    seed_all(CFG["seed"])
    out = exp_dir("exp8")
    gdir = out / "gifs"
    gdir.mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    rng = np.random.default_rng(GIF_SEED)
    P_ = {s: load_pairs(s) for s in TEST_SCENES}
    font, fsmall = _font(13), _font(11)
    for scene in TEST_SCENES:
        sc = make_scene(scene, textured=True)
        O = load_opt(scene)
        for si, sn in enumerate(O["names"]):
            make_gif(sc, P_[scene], O, si, 0, names, lrs, gdir / f"{sn}_scene{scene}.gif", scene, font, fsmall)
        make_scene.cache_clear()


# ======================================================================================
# CLI
# ======================================================================================
STAGES = dict(pairs=stage_pairs, opt=stage_opt, metric=stage_metric, analyze=stage_analyze, gifs=stage_gifs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        set_results_dir(args.out)
    todo = ["pairs", "opt", "metric", "analyze", "gifs"] if args.stage == "all" else [args.stage]
    for s in todo:
        print(f"===== exp8 stage: {s}")
        STAGES[s]()


if __name__ == "__main__":
    main()