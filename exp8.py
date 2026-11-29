"""Experiment 8: focus-point losses vs. pose baselines on engineered camera-perturbation SCENARIOS (S0-S5) in
procedural indoor scenes.  Quality is measured with
  * NSO   - normalised surface overlap between the optimised and the GT view (pixel and surface-area weighted),
  * DCRE  - dense correspondence re-projection error (fraction of the image diagonal),
  * DINO  - cosine similarity of DINOv2 embeddings of the two renders (same encoder as experiments 1-5),
  * success rate in pose space (rotation / translation / log-focal thresholds of config.py).

Protocol (all of it is done here, nothing is inherited from other experiments)
  pairs   : per scene, 4 GT cameras; per (GT, scenario) 80 PROPOSALS -> filtered by validity (clearance, not inside
            geometry, depth statistics) and by the scenario's measured criteria (SCEN_RULES) -> <= 10 cameras spread
            over the accepted difficulty range.  Acceptance statistics are saved.
  tune    : learning rates AND the Hard/Soft/SoftGrid hyper-parameters are selected on separate tuning scenes
            (TUNE_SCENES8) with exactly the optimiser / parametrisation / number of steps used for testing.
  opt     : every camera of every test scene is optimised with every selected loss (yaw, pitch, roll, eye, log-focal are
            all free parameters; nothing of the GT is used except through the loss).
  metric  : ALL cameras are evaluated at steps 0, 30, ..., 300 (no subsampling).
  analyze : curves with scene-cluster bootstrap CIs, final / AUC tables, paired Wilcoxon tests (Holm-corrected).
  gifs    : qualitative GIFs (easy / medium / hard camera of every scenario for a few scenes).
"""
import argparse
import json
import math
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

from config import (CFG, IMG, LOGF_T, LR_GRID, ROT_T, T_SCALE, TEST_SCENES, TRANS_FRAC, cache_dir, dev, exp_dir,
                    seed_all, set_results_dir)
from losses import LOSSES, LOSS_GROUP
from optim import best_lr_table, chosen_losses, metrics_from_record
from synth_scene import ZNEAR, build_scenario_cams, cam_valid, make_scene, render_batch, sample_gt
from utils import cat_cams, embed, holm, idx_cams, look_at_R, make_K, n_cams, pose_errors, to_tensor
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.utils import cameras_from_opencv_projection

# ======================================================================================
# Constants
# ======================================================================================
EXP8_VERSION = "v4_valid_tuned"
T_STEPS = 300                  # optimisation steps (Adam, cosine schedule) - same for tuning and testing
METRIC_EVERY = 30              # metrics at steps 0, 30, ..., 300
GIF_EVERY = 5                  # snapshot every 5 steps
N_GT = 4                       # GT cameras per scene
N_PER = 10                     # cameras kept per (GT, scenario)
OVER = 8                       # proposals per kept camera
MIN_ACCEPT = 3                 # (GT, scenario) pairs with fewer accepted cameras are dropped (and reported)
DEPTH_RES = 64                 # resolution of the depth maps used by NSO / DCRE
TAU = 0.03                     # relative depth tolerance of the NSO visibility test
PITCH_MAX = 0.7                # rad, pitch clamp in the optimiser (GT pitch <= 0.45, proposals <= 0.65)
TUNE_SCENES8 = list(range(100, 106))   # tuning scenes (disjoint from TEST_SCENES = 10..39)
N_GIF_SCENES, N_GIF_CAMS = 3, 3
D2R = math.pi / 180.0
EVAL_STEPS = list(range(0, T_STEPS + 1, METRIC_EVERY))
_trapz = getattr(np, "trapezoid", None) or np.trapz
QUICK = dict(on=False)

SCEN_TITLES = {
    "S0": "S0 control (tiny perturbation)",
    "S1": "S1 different pose, same surface (strafe + turn)",
    "S2": "S2 near camera, strong view change (occlusion)",
    "S3": "S3 far camera, large shared surface",
    "S4a": "S4a focal length only",
    "S4b": "S4b dolly-zoom",
    "S4c": "S4c dolly-zoom + strafe + yaw",
    "S5": "S5 large yaw (25-85% of the FOV)",
}
SCENARIOS = list(SCEN_TITLES)

# Acceptance criteria, evaluated on the RENDERED depth maps of (proposal, GT):
#   nso   = area-weighted NSO_min, occ = fraction of GT surface that lies inside the proposal's frame but is hidden,
#   dratio = |eye - focus| / |eye_GT - focus|,  tratio = |eye - eye_GT| / z_ref.
SCEN_RULES = {
    "S0":  lambda f: f["nso"] >= 0.90,
    "S1":  lambda f: (f["nso"] >= 0.35) & (f["nso"] <= 0.90) & (f["tratio"] >= 0.15),
    "S2":  lambda f: (f["dratio"] <= 0.70) & (f["nso"] >= 0.10) & (f["nso"] <= 0.85) & (f["occ"] >= 0.05),
    "S3":  lambda f: (f["dratio"] >= 1.20) & (f["nso"] >= 0.40),
    "S4a": lambda f: f["nso"] >= 0.30,
    "S4b": lambda f: (f["nso"] >= 0.40) & (f["tratio"] >= 0.10),
    "S4c": lambda f: (f["nso"] >= 0.40) & (f["tratio"] >= 0.10),
    "S5":  lambda f: f["nso"] >= 0.05,
}


def test_scenes():
    return TEST_SCENES[:2] if QUICK["on"] else list(TEST_SCENES)


def tune_scenes():
    return TUNE_SCENES8[:1] if QUICK["on"] else list(TUNE_SCENES8)


def lr_grid():
    return LR_GRID[1:4] if QUICK["on"] else list(LR_GRID)


# ======================================================================================
# Loss selection (tuned here, see stage_tune)
# ======================================================================================
def tuning_path():
    return cache_dir() / "exp8_tuning.csv"


def tune_candidates():
    return [n for n, g in LOSS_GROUP.items() if g in ("ours-hard", "ours-soft", "ours-softgrid")] + ["P-MSE", "SE3-geo"]


def loss_setup():
    if not tuning_path().exists():
        raise FileNotFoundError(f"{tuning_path()} not found; run `python exp8.py --stage tune` first")
    best = best_lr_table(pd.read_csv(tuning_path()))
    names = ["P-MSE", "SE3-geo"] + chosen_losses(best)[:3]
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


def signature(names, lrs):
    return json.dumps(dict(version=EXP8_VERSION, losses=names, lr=lrs, T_STEPS=T_STEPS, T_SCALE=T_SCALE, N_GT=N_GT,
                           N_PER=N_PER, OVER=OVER, TAU=TAU, DEPTH_RES=DEPTH_RES, rules=sorted(SCEN_RULES)), sort_keys=True)


def save_meta(names, lrs):
    meta = dict(version=EXP8_VERSION, losses=names, lr=lrs, T_STEPS=T_STEPS, T_SCALE=T_SCALE, TAU=TAU,
                DEPTH_RES=DEPTH_RES, METRIC_EVERY=METRIC_EVERY, GIF_EVERY=GIF_EVERY, N_GT=N_GT, N_PER=N_PER, OVER=OVER,
                MIN_ACCEPT=MIN_ACCEPT, test_scenes=test_scenes(), tune_scenes=tune_scenes(),
                optimizer="Adam(eps=1e-12), cosine to 1%, free: eye, yaw, pitch, roll, log-focal",
                thresholds=dict(rot_deg=ROT_T, trans_frac=TRANS_FRAC, logf=LOGF_T))
    json.dump(meta, open(exp_dir("exp8") / "meta.json", "w"), indent=1)


def load_meta():
    return json.load(open(exp_dir("exp8") / "meta.json"))


# ======================================================================================
# Camera parametrisation & optimisation (roll is a FREE parameter: no GT information is used)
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
    """Adam + cosine schedule on (eye offset, yaw, pitch, roll, log-focal) of every camera independently.
    Returns snaps (n, B, 7) = [eye(3), yaw, pitch, log-focal ratio, roll] and errs (n, B, 3) = [rot deg, trans, |logf|]."""
    B = n_cams(cam0)
    eye0, f0 = cam0["t"], cam0["K"][:, 0, 0]
    yaw0, pitch0 = cam_angles(cam0)
    roll0 = cam_roll(cam0)
    z = lambda *s: torch.zeros(*s, device=dev, requires_grad=True)
    dt, dy, dp, dr, lf = z(B, 3), z(B), z(B), z(B), z(B)
    opt = torch.optim.Adam([dt, dy, dp, dr, lf], lr=lr, eps=1e-12)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    snaps, errs = [], []
    for it in range(steps + 1):
        eye, yaw, roll = eye0 + T_SCALE * dt, yaw0 + dy, roll0 + dr
        pitch = (pitch0 + dp).clamp(-PITCH_MAX, PITCH_MAX)
        c = cam_from_params(eye, yaw, pitch, f0 * torch.exp(lf), roll)
        if it % snap_every == 0:
            with torch.no_grad():
                e = pose_errors(c, gt)
                snaps.append(torch.cat([eye, yaw[:, None], pitch[:, None], lf[:, None], roll[:, None]], 1).detach().clone())
                errs.append(torch.stack([e["rot_deg"], e["trans"], e["logf"]], 1))
        if it == steps:
            break
        loss = fn(c, gt, None).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return torch.stack(snaps), torch.nan_to_num(torch.stack(errs), nan=1e6, posinf=1e6, neginf=1e6)


def cams_from_snaps(sn, f0):
    return cam_from_params(sn[:, :3], sn[:, 3], sn[:, 4], f0 * torch.exp(sn[:, 5]), sn[:, 6])


# ======================================================================================
# Metrics: depth rendering, NSO (pixel + area weighted), DCRE.
# Pixel convention everywhere: pixel (i, j) has its centre at (i + 0.5, j + 0.5) and K is in the PyTorch3D /
# OpenCV-"edge" convention used by the RGB renderer (principal point = IMG / 2).
# ======================================================================================
def _kres(K, res):
    s = res / IMG
    K2 = K.clone()
    K2[:, 0, 0], K2[:, 1, 1], K2[:, 0, 2], K2[:, 1, 2] = K[:, 0, 0] * s, K[:, 1, 1] * s, K[:, 0, 2] * s, K[:, 1, 2] * s
    return K2


def _p3d_res(cam, res):
    Rwc = cam["R"].transpose(1, 2)
    tvec = -(Rwc @ cam["t"][:, :, None])[:, :, 0]
    size = torch.tensor([[res, res]], dtype=torch.float32, device=dev).expand(n_cams(cam), 2)
    cams = cameras_from_opencv_projection(Rwc, tvec, _kres(cam["K"], res), size)
    cams.znear = torch.full((n_cams(cam),), ZNEAR, dtype=torch.float32, device=dev)
    return cams


_raster = MeshRasterizer(raster_settings=RasterizationSettings(image_size=DEPTH_RES, blur_radius=0.0, faces_per_pixel=1))


@torch.no_grad()
def render_depth(mesh, cam, res=DEPTH_RES, bs=64):
    """z-depth maps (B,res,res); 0 where nothing is hit."""
    assert res == DEPTH_RES
    out = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        z = _raster(mesh.extend(n_cams(c)), cameras=_p3d_res(c, res)).zbuf[..., 0]
        out.append(torch.where(z > 0, z, torch.zeros_like(z)))
    return torch.cat(out)


_GRID = {}


def _grid(res):
    """Pixel centres (u = column + .5, v = row + .5), flattened row-major."""
    if res not in _GRID:
        j, i = torch.meshgrid(torch.arange(res, device=dev), torch.arange(res, device=dev), indexing="ij")
        _GRID[res] = (i.flatten().float() + 0.5, j.flatten().float() + 0.5)
    return _GRID[res]


def unproject(cam, D):
    res = D.shape[-1]
    K = _kres(cam["K"], res)
    u, v = _grid(res)
    d = D.flatten(1)
    pc = torch.stack([(u[None] - K[:, 0, 2, None]) / K[:, 0, 0, None] * d,
                      (v[None] - K[:, 1, 2, None]) / K[:, 1, 1, None] * d, d], -1)
    return cam["t"][:, None] + pc @ cam["R"].transpose(1, 2)


def to_cam_pixels(cam, X, res):
    K = _kres(cam["K"], res)
    pc = (X - cam["t"][:, None]) @ cam["R"]
    z = pc[..., 2]
    zc = z.clamp_min(1e-6)
    return K[:, 0, 0, None] * pc[..., 0] / zc + K[:, 0, 2, None], K[:, 1, 1, None] * pc[..., 1] / zc + K[:, 1, 2, None], z


def _surface_weights(cam, D, X):
    """Surface area represented by every pixel (world units^2): |dX/du x dX/dv| from the unprojected points; at depth
    discontinuities (neighbour depth jump > 10%) the fronto-parallel footprint (d / f)^2 is used instead."""
    B, res = D.shape[0], D.shape[-1]
    Xg = X.view(B, res, res, 3)
    dxu = torch.cat([Xg[:, :, 1:] - Xg[:, :, :-1], Xg[:, :, -1:] - Xg[:, :, -2:-1]], 2)
    dxv = torch.cat([Xg[:, 1:] - Xg[:, :-1], Xg[:, -1:] - Xg[:, -2:-1]], 1)
    area = torch.cross(dxu, dxv, dim=-1).norm(dim=-1)
    ju = torch.nn.functional.pad((D[:, :, 1:] - D[:, :, :-1]).abs(), (0, 1)) / D.clamp_min(1e-6)
    jv = torch.nn.functional.pad((D[:, 1:] - D[:, :-1]).abs(), (0, 0, 0, 1)) / D.clamp_min(1e-6)
    nominal = (D / _kres(cam["K"], res)[:, 0, 0, None, None]) ** 2
    w = torch.where((ju < 0.1) & (jv < 0.1), area, nominal)
    return (w * (D > 0)).flatten(1)


@torch.no_grad()
def nso_dir(ca, Da, cb, Db, tau=TAU):
    """NSO(a -> b): share of the surface seen by camera a that is also visible in camera b (depth test, nearest cell
    and its 4 neighbours, tolerance tau * depth). Returns (pixel-weighted, area-weighted, hidden-in-frame fraction, map)."""
    B, res = Da.shape[0], Da.shape[-1]
    va = Da.flatten(1) > 0
    X = unproject(ca, Da)
    u, v, z = to_cam_pixels(cb, X, res)
    ui, vi = torch.floor(u).long(), torch.floor(v).long()
    Dbf = Db.flatten(1)
    vis = torch.zeros_like(va)
    for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        uu, vv = ui + du, vi + dv
        inside = (uu >= 0) & (uu < res) & (vv >= 0) & (vv < res)
        d = Dbf.gather(1, vv.clamp(0, res - 1) * res + uu.clamp(0, res - 1))
        vis |= inside & (d > 0) & ((z - d).abs() <= tau * d)
    inframe = va & (z > 0) & (u >= 0) & (u < res) & (v >= 0) & (v < res)
    vis &= inframe
    w = _surface_weights(ca, Da, X)
    n_pix = va.float().sum(1).clamp_min(1)
    return (vis.float().sum(1) / n_pix, (vis.float() * w).sum(1) / w.sum(1).clamp_min(1e-12),
            (inframe & ~vis).float().sum(1) / n_pix, vis.view(B, res, res))


@torch.no_grad()
def dcre_dir(ca, Da, cb, deltas=(0.01, 0.05)):
    """Dense correspondence re-projection error: the 3D point of every pixel of a is projected into b and compared with
    the pixel itself; normalised by the image diagonal, saturated at 1 (also for points leaving the frame)."""
    res = Da.shape[-1]
    va = Da.flatten(1) > 0
    u, v, z = to_cam_pixels(cb, unproject(ca, Da), res)
    gu, gv = _grid(res)
    err = torch.sqrt((u - gu) ** 2 + (v - gv) ** 2) / (res * math.sqrt(2))
    inb = (z > 0) & (u >= 0) & (u < res) & (v >= 0) & (v < res)
    err = torch.where(inb, err, torch.ones_like(err)).clamp(max=1.0)
    n = va.float().sum(1).clamp_min(1)
    return (err * va).sum(1) / n, [((err <= dl) & va).float().sum(1) / n for dl in deltas]


PAIR_KEYS = ["nso_ab", "nso_ba", "nso_min", "nso_sym", "nsoA_ab", "nsoA_ba", "nsoA_min", "occ_gc",
             "dcre_gc", "dcre_cg", "dcre_sym", "al01", "al05"]
GOOD_ZERO = ["nso_ab", "nso_ba", "nso_min", "nso_sym", "nsoA_ab", "nsoA_ba", "nsoA_min", "al01", "al05"]
BAD_ONE = ["dcre_gc", "dcre_cg", "dcre_sym", "occ_gc"]


@torch.no_grad()
def pair_metrics(cc, Dc, cg, Dg, tau=TAU, bs=256, want_vis=False):
    """Metrics between camera batch cc (depths Dc) and GT batch cg (depths Dg). 'ab' = cam -> GT, 'ba' = GT -> cam."""
    out = {k: [] for k in PAIR_KEYS}
    vis_all = []
    for i in range(0, n_cams(cc), bs):
        sl = slice(i, i + bs)
        c, g, dc, dg = idx_cams(cc, sl), idx_cams(cg, sl), Dc[sl], Dg[sl]
        ab, abA, _, vis = nso_dir(c, dc, g, dg, tau)
        ba, baA, occ, _ = nso_dir(g, dg, c, dc, tau)
        e_gc, al = dcre_dir(g, dg, c)
        e_cg, _ = dcre_dir(c, dc, g)
        vals = [ab, ba, torch.minimum(ab, ba), (ab + ba) / 2, abA, baA, torch.minimum(abA, baA), occ,
                e_gc, e_cg, (e_gc + e_cg) / 2, al[0], al[1]]
        for k, v in zip(PAIR_KEYS, vals):
            out[k].append(v.cpu())
        if want_vis:
            vis_all.append(vis.cpu())
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    if want_vis:
        res["vis"] = torch.cat(vis_all)
    return res


# ======================================================================================
# Stage pairs: GT cameras + accepted scenario cameras (rendered-depth acceptance)
# ======================================================================================
def pairs_path(seed):
    return cache_dir() / f"exp8_pairs_{seed:03d}.pt"


def load_pairs(seed):
    return torch.load(pairs_path(seed), weights_only=False)


def build_pairs(seed):
    sc = make_scene(seed, textured=False)                   # geometry only: depth maps do not need textures
    g_rng = np.random.default_rng(8000 + seed)
    gts = cat_cams([sample_gt(g_rng, sc) for _ in range(N_GT)])
    focus = sc["focus"].astype(np.float64)
    thr_gt = (TRANS_FRAC * (gts["t"] - sc["pts"].mean(0)).norm(dim=1)).cpu().numpy()
    Dg_all = render_depth(sc["mesh"], gts)
    scen, counts = {}, []
    n_prop = N_PER * OVER
    for name in SCENARIOS:
        rows = []
        for gi in range(N_GT):
            gt1 = idx_cams(gts, [gi])
            cd = build_scenario_cams(name, gt1, sc, n_cams_=n_prop, seed=gi * 100 + seed)
            cam = cam_from_params(*(to_tensor(cd[k]) for k in ("eye", "yaw", "pitch", "f", "roll")))
            valid = np.nonzero(cam_valid(cam, sc).cpu().numpy())[0]
            rec = dict(scene=seed, scenario=name, gt=gi, n_prop=n_prop, n_valid=len(valid), n_accept=0, n_used=0)
            if len(valid) > 0:
                cam_v = idx_cams(cam, torch.as_tensor(valid, device=dev))
                m = len(valid)
                gexp = expand_cam(gt1, m)
                Dc = render_depth(sc["mesh"], cam_v)
                met = pair_metrics(cam_v, Dc, gexp, Dg_all[gi:gi + 1].expand(m, -1, -1))
                e = pose_errors(cam_v, gexp)
                eye_np = cd["eye"][valid].astype(np.float64)
                feat = dict(nso=met["nsoA_min"], occ=met["occ_gc"],
                            dratio=np.linalg.norm(eye_np - focus, axis=1) / max(np.linalg.norm(gt1["t"][0].cpu().numpy() - focus), 1e-6),
                            tratio=e["trans"].cpu().numpy() / cd["zref"][valid])
                acc = np.nonzero(SCEN_RULES[name](feat))[0]
                rec["n_accept"] = len(acc)
                if len(acc) >= MIN_ACCEPT:
                    order = acc[np.argsort(-met["nsoA_min"][acc])]        # easiest (largest overlap) first
                    pick = order[np.unique(np.linspace(0, len(order) - 1, min(N_PER, len(order))).round().astype(int))]
                    rec["n_used"] = len(pick)
                    rot, tr = e["rot_deg"].cpu().numpy(), e["trans"].cpu().numpy()
                    for k in pick:
                        j = valid[k]
                        rows.append(dict(eye=cd["eye"][j], yaw=cd["yaw"][j], pitch=cd["pitch"][j], f=cd["f"][j],
                                         roll=cd["roll"][j], lf=cd["lf"][j], gt=gi, rot=rot[k], trans=tr[k],
                                         dratio=feat["dratio"][k], tratio=feat["tratio"][k],
                                         **{q: met[q][k] for q in PAIR_KEYS}))
            counts.append(rec)
        if rows:
            scen[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    torch.save(dict(version=EXP8_VERSION, scene=seed, gts={k: v.cpu() for k, v in gts.items()}, thr_gt=thr_gt,
                    scen=scen, counts=counts), pairs_path(seed))


def stage_pairs(seeds=None):
    seed_all(CFG["seed"])
    for seed in (seeds if seeds is not None else tune_scenes() + test_scenes()):
        f = pairs_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("version") == EXP8_VERSION:
            continue
        t0 = time.time()
        build_pairs(seed)
        print(f"pairs scene {seed} ready ({time.time() - t0:.0f}s)")
        make_scene.cache_clear()
        torch.cuda.empty_cache()


# ======================================================================================
# Batching of all scenario cameras of one scene
# ======================================================================================
def scene_batch(P):
    names = [n for n in SCENARIOS if n in P["scen"]]
    cams, sid, cidx, gidx = [], [], [], []
    gts = to_dev(P["gts"])
    for si, n in enumerate(names):
        s = P["scen"][n]
        cams.append(cam_from_params(*(to_tensor(s[k]) for k in ("eye", "yaw", "pitch", "f", "roll"))))
        m = len(s["gt"])
        sid.append(np.full(m, si)); cidx.append(np.arange(m)); gidx.append(s["gt"])
    gidx = np.concatenate(gidx)
    gt = {k: v[torch.as_tensor(gidx, device=dev)] for k, v in gts.items()}
    return cat_cams(cams), gt, dict(names=names, scen_id=np.concatenate(sid), cam_idx=np.concatenate(cidx),
                                    gt_idx=gidx, thr=np.asarray(P["thr_gt"])[gidx])


# ======================================================================================
# Stage tune: hyper-parameters (zf, sigma, rho) and learning rates, on tuning scenes only
# ======================================================================================
def stage_tune():
    seed_all(CFG["seed"])
    stage_pairs(tune_scenes())
    parts = []
    for s in tune_scenes():
        cam0, gt, meta = scene_batch(load_pairs(s))
        parts.append((cam0, gt, meta["thr"]))
    cam0 = cat_cams([p[0] for p in parts])
    gt = cat_cams([p[1] for p in parts])
    thr = torch.as_tensor(np.concatenate([p[2] for p in parts]), device=dev, dtype=torch.float32)
    print(f"tuning on {n_cams(cam0)} cameras from scenes {tune_scenes()}")
    rows = []
    for name in tune_candidates():
        for lr in lr_grid():
            _, e = optimize_lookat(LOSSES[name][0], cam0, gt, lr, T_STEPS, snap_every=1)         # (T+1, B, 3)
            comp = torch.stack([e[..., 0] / ROT_T, e[..., 1] / thr[None], e[..., 2] / LOGF_T], 1)   # (T+1, 3, B)
            m = metrics_from_record(comp)
            err = float(m["comp_final"].median().clamp_min(1e-6))
            speed = float(m["speed"].mean())
            rows.append(dict(loss=name, group=LOSS_GROUP[name], lr=lr, speed=speed, succ_final=float(m["succ_final"].mean()),
                             med_err=err, score=speed - CFG["LR_ERROR_WEIGHT"] * math.log10(err)))
        print(f"tuned {name}: best score {max(r['score'] for r in rows if r['loss'] == name):.3f}")
    pd.DataFrame(rows).to_csv(tuning_path(), index=False)
    names, lrs = loss_setup()
    print("selected:", {n: lrs[n] for n in names})


# ======================================================================================
# Stage opt
# ======================================================================================
def opt_path(seed):
    return cache_dir() / f"exp8_opt_{seed:03d}.pt"


def load_opt(seed):
    return torch.load(opt_path(seed), weights_only=False)


def stage_opt():
    seed_all(CFG["seed"])
    names, lrs = loss_setup()
    save_meta(names, lrs)
    sig = signature(names, lrs)
    for seed in test_scenes():
        f = opt_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("sig") == sig:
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
        torch.save(dict(version=EXP8_VERSION, sig=sig, scene=seed, steps=T_STEPS, losses=names, snaps=snaps, errs=errs,
                        ms=ms, **meta), f)
        print(f"opt scene {seed}: {n_cams(cam0)} cameras done")


# ======================================================================================
# Stage metric: ALL cameras, every METRIC_EVERY steps (NSO, DCRE, DINOv2 similarity, success)
# ======================================================================================
def metric_scene(seed, names, chunk=512):
    P, O = load_pairs(seed), load_opt(seed)
    sc = make_scene(seed, textured=True)
    cam0, _, meta = scene_batch(P)
    gts = to_dev(P["gts"])
    Dgt = render_depth(sc["mesh"], gts)
    gi = torch.as_tensor(meta["gt_idx"], device=dev)
    thr = to_tensor(meta["thr"])
    f0 = cam0["K"][:, 0, 0]
    ks = [s // GIF_EVERY for s in EVAL_STEPS]
    nk, ns = len(ks), n_cams(cam0)
    with torch.no_grad():
        eg = embed(render_batch(sc["mesh"], idx_cams(gts, gi))[0], "dino")                  # GT embeddings (ns, D)
    egr = eg.repeat(nk, 1)
    frames = []
    for L in names:
        sn = O["snaps"][L][ks].to(dev)                                                    # (nk, ns, 7)
        err = O["errs"][L][ks].to(dev)
        bad = ~torch.isfinite(sn).all(-1)
        sn = torch.where(bad[..., None], sn[:1].expand_as(sn), sn)
        cams = cams_from_snaps(sn.reshape(nk * ns, 7), f0.repeat(nk))
        rep_gi = gi.repeat(nk)
        gtr = idx_cams(gts, rep_gi)
        D = render_depth(sc["mesh"], cams)
        m = pair_metrics(cams, D, gtr, Dgt[rep_gi])
        sims = []
        for a in range(0, nk * ns, chunk):
            img, _ = render_batch(sc["mesh"], idx_cams(cams, slice(a, a + chunk)))
            sims.append((embed(img, "dino") * egr[a:a + chunk]).sum(-1).cpu())
        sim = torch.cat(sims).numpy()
        badf = bad.reshape(-1).cpu().numpy()
        for k in GOOD_ZERO:
            m[k][badf] = 0.0
        for k in BAD_ONE:
            m[k][badf] = 1.0
        sim[badf] = 0.0
        succ = param_success(err.reshape(-1, 3), thr.repeat(nk)).cpu().numpy()
        df = pd.DataFrame(m)
        df["sim_dino"] = sim
        df["rot_deg"], df["trans"], df["logf"] = err.reshape(-1, 3).cpu().numpy().T
        df["succ"] = succ.astype(float)
        df["scene"], df["loss"] = seed, L
        df["step"] = np.repeat(EVAL_STEPS, ns)
        df["gt"] = np.tile(meta["gt_idx"], nk)
        df["cam"] = np.tile(meta["cam_idx"], nk)
        df["scenario"] = np.tile(np.array(meta["names"])[meta["scen_id"]], nk)
        frames.append(df)
        del cams, D, gtr
    make_scene.cache_clear()
    return pd.concat(frames, ignore_index=True)


def stage_metric():
    seed_all(CFG["seed"])
    names = load_meta()["losses"]
    parts = []
    for seed in test_scenes():
        t0 = time.time()
        parts.append(metric_scene(seed, names))
        print(f"metric scene {seed}: {len(parts[-1])} rows ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    pd.concat(parts, ignore_index=True).to_csv(exp_dir("exp8") / "exp8_metric.csv.gz", index=False)


# ======================================================================================
# Stage analyze: curves, tables, paired tests, scenario validation
# ======================================================================================
PLOT_METRICS = [("nsoA_min", "NSO (surface-weighted, min of both directions; higher = better)"),
                ("dcre_sym", "DCRE (symmetric; lower = better)"),
                ("sim_dino", "DINOv2 similarity (higher = better)"),
                ("succ", "success rate (pose thresholds)")]
TEST_METRICS = ["nsoA_min", "dcre_sym", "sim_dino", "succ"]


def cluster_mean_ci(v, scenes, B=1000, seed=0):
    """Mean and 95% CI by bootstrapping whole scenes (cameras of one scene are not independent)."""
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
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for a, (col, ttl) in zip(ax.ravel(), PLOT_METRICS):
        for L in names:
            dl = d[d.loss == L]
            res = [cluster_mean_ci(dl[dl.step == s][col].values, dl[dl.step == s].scene.values) for s in EVAL_STEPS]
            mu, lo, hi = (np.array(x) for x in zip(*res))
            a.plot(EVAL_STEPS, mu, "-o", ms=3, color=cols[L], label=label(L, lrs[L]))
            a.fill_between(EVAL_STEPS, lo, hi, color=cols[L], alpha=.18, lw=0)
        a.set_title(ttl, fontsize=10)
        a.set_xlabel("optimisation step")
        a.set_xlim(0, T_STEPS)
        a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8, loc="lower right")
    n_cam = d[["scene", "gt", "cam"]].drop_duplicates().shape[0]
    fig.suptitle(f"{SCEN_TITLES[scen]}   ({d.scene.nunique()} scenes, {n_cam} cameras; shaded = 95% scene-bootstrap CI)")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "figs" / f"curve_{scen}.png", dpi=140)
    plt.close(fig)


def camera_auc(df, cols):
    """Per-camera area under the metric-vs-step curve, divided by T_STEPS (= mean value over the optimisation)."""
    keys = ["scenario", "loss", "scene", "gt", "cam"]
    out = []
    for c in cols:
        pv = df.pivot_table(index=keys, columns="step", values=c)
        out.append(pd.Series(_trapz(pv.values, pv.columns.values.astype(float), axis=1) / T_STEPS, index=pv.index, name=c))
    return pd.concat(out, axis=1).reset_index()


def paired_tests(per_scene, ours, baselines, metrics, tag, B=2000):
    """Paired comparison across scenes (per-scene means): Wilcoxon signed-rank + bootstrap CI of the mean difference.
    Holm correction within every (scenario, metric) family."""
    rows = []
    for scen, ds in per_scene.groupby("scenario"):
        for met in metrics:
            pv = ds.pivot(index="scene", columns="loss", values=met)
            fam = []
            for o in ours:
                for b in baselines:
                    d = (pv[o] - pv[b]).dropna().values
                    if len(d) < 5:
                        continue
                    p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="wilcox").pvalue
                    bm = d[np.random.default_rng(0).integers(0, len(d), (B, len(d)))].mean(1)
                    fam.append(dict(scenario=scen, metric=met, agg=tag, ours=o, baseline=b, n_scenes=len(d),
                                    mean_diff=d.mean(), ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5), p=p))
            if fam:
                adj = holm([r["p"] for r in fam])
                for r, a in zip(fam, adj):
                    r["p_holm"] = a
                rows += fam
    return pd.DataFrame(rows)


def scenario_validation(out):
    """What the accepted scenario cameras actually look like (measured), and how many proposals were accepted."""
    recs, cnt = [], []
    for s in test_scenes():
        P = load_pairs(s)
        cnt += P["counts"]
        for n, d in P["scen"].items():
            df = pd.DataFrame({k: d[k] for k in ("nsoA_min", "nsoA_ab", "nsoA_ba", "occ_gc", "dratio", "tratio", "rot", "lf",
                                                 "dcre_sym")})
            df["scenario"], df["scene"] = n, s
            recs.append(df)
    cnt = pd.DataFrame(cnt)
    cnt.to_csv(out / "scenario_counts.csv", index=False)
    g = cnt.groupby("scenario")[["n_prop", "n_valid", "n_accept", "n_used"]].sum()
    g["accept_rate_of_valid"] = g.n_accept / g.n_valid.clip(lower=1)
    g["gt_dropped"] = cnt[cnt.n_used == 0].groupby("scenario").size().reindex(g.index).fillna(0).astype(int)
    r = pd.concat(recs)
    r["abs_lf"] = r.lf.abs()
    q = r.groupby("scenario")[["nsoA_min", "occ_gc", "dratio", "tratio", "rot", "abs_lf", "dcre_sym"]].describe(percentiles=[.1, .5, .9])
    q.columns = ["_".join(c) for c in q.columns]
    pd.concat([g, q], axis=1).to_csv(out / "scenario_validation.csv")
    print(g)


def stage_analyze():
    out = exp_dir("exp8")
    (out / "figs").mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    df = pd.read_csv(out / "exp8_metric.csv.gz")
    scens = [s for s in SCENARIOS if s in set(df.scenario)]
    for s in scens:
        plot_scenario(df, s, names, lrs, out)
    ours = names[2:]
    base = ["P-MSE", "SE3-geo"]
    fin = df[df.step == T_STEPS]
    rows = []
    for (s, L), d in fin.groupby(["scenario", "loss"]):
        row = dict(scenario=s, loss=L, label=label(L, lrs[L]), n_cams=len(d), n_scenes=d.scene.nunique())
        for c in TEST_METRICS:
            row[c], row[c + "_lo"], row[c + "_hi"] = cluster_mean_ci(d[c].values, d.scene.values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary_final.csv", index=False)
    auc = camera_auc(df, TEST_METRICS)
    rows = []
    for (s, L), d in auc.groupby(["scenario", "loss"]):
        row = dict(scenario=s, loss=L, label=label(L, lrs[L]))
        for c in TEST_METRICS:
            row[c], row[c + "_lo"], row[c + "_hi"] = cluster_mean_ci(d[c].values, d.scene.values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary_auc.csv", index=False)
    ps_fin = fin.groupby(["scenario", "loss", "scene"])[TEST_METRICS].mean().reset_index()
    ps_auc = auc.groupby(["scenario", "loss", "scene"])[TEST_METRICS].mean().reset_index()
    pd.concat([paired_tests(ps_fin, ours, base, TEST_METRICS, "final"),
               paired_tests(ps_auc, ours, base, TEST_METRICS, "auc")]).to_csv(out / "paired_tests.csv", index=False)
    scenario_validation(out)
    print("analysis finished")


# ======================================================================================
# Stage gifs
# ======================================================================================
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_gif(sc, P, O, si, cj, names, lrs, gif_path, font, fsmall):
    s = P["scen"][O["names"][si]]
    b = int(np.nonzero((O["scen_id"] == si) & (O["cam_idx"] == cj))[0][0])
    gi = int(s["gt"][cj])
    nF = O["snaps"][names[0]].shape[0]
    gt1 = idx_cams(to_dev(P["gts"]), [gi])
    f0 = torch.full((nF,), float(s["f"][cj]), device=dev)
    cam_l = []
    for L in names:
        sn = O["snaps"][L][:, b].to(dev)
        bad = ~torch.isfinite(sn).all(-1)
        sn = torch.where(bad[:, None], sn[:1].expand_as(sn), sn)
        cam_l.append(cams_from_snaps(sn, f0))
    cams = cat_cams(cam_l)
    n = n_cams(cams)
    img, _ = render_batch(sc["mesh"], cams)
    gt_img, _ = render_batch(sc["mesh"], gt1)
    with torch.no_grad():
        sim = (embed(img, "dino") * embed(gt_img, "dino")).sum(-1).cpu().numpy().reshape(len(names), nF)
    m = pair_metrics(cams, render_depth(sc["mesh"], cams), expand_cam(gt1, n), render_depth(sc["mesh"], gt1).expand(n, -1, -1))
    nso, dcre = m["nsoA_min"].reshape(len(names), nF), m["dcre_sym"].reshape(len(names), nF)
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
            d.text((p * IMG + 4, HDR + IMG + 34), f"DINO {sim[p - 1, k]:.3f}", fill="black", font=font)
        frames.append(cv)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=70, loop=0)


def stage_gifs():
    seed_all(CFG["seed"])
    gdir = exp_dir("exp8") / "gifs"
    gdir.mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    font, fsmall = _font(13), _font(11)
    for scene in test_scenes()[:N_GIF_SCENES]:
        sc, P, O = make_scene(scene, textured=True), load_pairs(scene), load_opt(scene)
        for si, sn in enumerate(O["names"]):
            first_gt = np.nonzero(P["scen"][sn]["gt"] == P["scen"][sn]["gt"][0])[0]     # cameras of one GT, easy -> hard
            for r, cj in enumerate(first_gt[np.unique(np.linspace(0, len(first_gt) - 1, N_GIF_CAMS).round().astype(int))]):
                make_gif(sc, P, O, si, int(cj), names, lrs, gdir / f"{sn}_scene{scene}_cam{r}.gif", font, fsmall)
        make_scene.cache_clear()


# ======================================================================================
# CLI
# ======================================================================================
STAGES = dict(pairs=stage_pairs, tune=stage_tune, opt=stage_opt, metric=stage_metric, analyze=stage_analyze, gifs=stage_gifs)
ORDER = ["pairs", "tune", "opt", "metric", "analyze", "gifs"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=ORDER + ["all"], default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 test scenes, 1 tuning scene, 3 learning rates")
    args = ap.parse_args()
    if args.out:
        set_results_dir(args.out)
    QUICK["on"] = args.quick
    if args.quick and not args.out:
        set_results_dir("results_quick")
    for s in (ORDER if args.stage == "all" else [args.stage]):
        print(f"===== exp8 stage: {s}")
        STAGES[s]()


if __name__ == "__main__":
    main()