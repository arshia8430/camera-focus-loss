"""Experiment 8: scenarios in which the geometric losses may beat plain pose MSE, measured with surface overlap.

Idea: P-MSE treats position, rotation and focal length as unrelated numbers. Our focus-point losses know the
geometry. We therefore build camera pairs (a GT camera and perturbed cameras) of different *mechanisms* (scenarios
S0-S5), optimise the perturbed cameras towards the GT with five losses (P-MSE, SE3-geo and our best Hard / Soft /
SoftGrid, with the learning rates of exp2_tuning.csv) and measure, every METRIC_EVERY steps, how well the camera views
the same surface as the GT camera.

Metrics (computed on depth only, i.e. on the bare mesh; colours / textures are used only for the GIFs)
    NSO  normalised surface overlap, Rau et al., ECCV 2020 (Eq. 1-3):
         NSO(x->y) = #pixels of x whose back-projected 3D point is visible in y / #pixels of x.
         NSO_min = min(NSO(c->g), NSO(g->c))   (main metric),  NSO_sym = mean of both.
         "Visible in y" = the point projects inside y and its depth agrees with y's depth map within TAU * depth
         (checked on the nearest pixel and its 4 neighbours). The cos(normal) weighting of the paper is NOT used.
    DCRE dense correspondence re-projection error (Wald et al.): the GT depth map is back-projected, the 3D points are
         projected into the candidate camera and the pixel displacement is averaged. It is normalised by the image
         diagonal, capped at 1 (points behind the camera / outside the image count as 1). dcre_gc is the standard
         direction, dcre_sym a two-sided extension of ours. aligned@d = fraction of GT pixels with error <= d * diagonal.
    The camera roll is fixed to the GT roll; position, yaw, pitch and focal length are free.

Stages (python exp8_overlap_scenarios.py --stage X --out results):
    validate  unit tests of the metrics + data checks (run first)
    pairs     builds the scenario cameras of every scene (geometry only)           -> cache/exp8_pairs_XXX.pt
              (proposals are ranked with a coarse occupancy-grid proxy, see scenario_meta.py; a camera is accepted
              only if its RENDERED NSO / pose satisfies the scenario rule)
    opt       optimises every camera with every loss, snapshot every GIF_EVERY      -> cache/exp8_opt_XXX.pt
    metric    NSO / DCRE every METRIC_EVERY steps on a subset of cameras            -> exp8/exp8_metric.csv.gz
    analyze   one figure per scenario (NSO_min and DCRE panels), tables, tests      -> exp8/figs, exp8/*.csv
    gifs      N_GIF textured GIFs per scenario (the only stage that loads textures) -> exp8/gifs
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
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw, ImageFont
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection
from scipy import stats
from scipy.spatial import cKDTree

from config import (CFG, IMG, LOGF_T, ROT_T, T_SCALE, TEST_SCENES, TRANS_FRAC, cache_dir, dev, exp_dir, seed_all,
                    set_results_dir)
from losses import LOSSES
from optim import chosen_losses, load_best_lr
from scene import MIN_MED, MIN_NEAR, ZNEAR, _safe_bs, make_scene, render_batch, sample_gt
from scenario_meta import ProxyWorld
from utils import cat_cams, holm, idx_cams, look_at_R, make_K, n_cams, pose_errors, to_tensor

# ======================================================================================
# Constants
# ======================================================================================
EXP8_VERSION = "v2"
T_STEPS = 300                  # optimisation steps (cosine schedule over exactly these steps)
CAL_STEPS = 500                # calibration check: the learning rates were tuned for 500 steps
METRIC_EVERY = 20              # metric evaluated at steps 0, 20, ..., 300
GIF_EVERY = 5                  # snapshot / GIF frame every 5 steps
N_GT_POOL = 40                 # GT cameras sampled per scene
N_GT = 4                       # GT cameras per scenario
N_PER = 10                     # cameras per GT and scenario
N_EVAL_PER_GT = 3              # cameras per GT that are evaluated (metric stage)
USE_PROXY = True               # coarse occupancy-grid proxy that ranks the proposals (acceptance is ALWAYS the rendered NSO)
PROXY_RES = 24                 # resolution of the coarse depth maps of the proxy
PROXY_POINTS = 1_000_000       # surface points sampled from the mesh to build the occupancy grid
PROXY_RANGE_M = 14.0           # ray-marching range of the proxy [m]
PROXY_MAX_ERR = 0.15           # proxy is switched off for a scene if its median relative depth error vs. the rasteriser is larger
PROPOSALS = 200                # proposals per proxy round (ranked by the proxy, cheap)
VERIFY_BS = 32                 # cameras rasterised per round (the best-ranked ones)
MAX_ROUNDS = 3                 # rounds per (scenario, GT); proxy scenarios get one extra blind round as a safety net
PROXY_BAR = -0.35              # proposals whose predicted margin is below this are hopeless and are not rasterised
PROXY_SURE = 0.05              # predicted margin from which a proposal counts as "surely inside" (kept in random order)
FEAS_PROPOSALS = 120           # proposals per GT used to rank the GTs of S2 / S3 by feasibility
MIN_CAMS = 20                  # a scene needs at least this many valid cameras for a scenario
DEPTH_RES = 64                 # resolution of the depth maps used by the metrics
TAU = 0.03                     # relative depth tolerance of the visibility test
N_GIF = 20                     # GIFs per scenario
GIF_SEED = 11
PITCH_MAX = 0.7                # rad, pitch is clipped to +-PITCH_MAX in the optimisation
CAL_SCENES = [0, 1, 2]         # tune scenes: only used for the 300 vs 500 steps calibration check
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


# ======================================================================================
# Losses of this experiment (learning rates come from the tuning table, nothing is re-tuned)
# ======================================================================================
def loss_setup():
    """(names, lrs): P-MSE, SE3-geo and the best Hard / Soft / SoftGrid of exp2_tuning.csv, with their learning rates."""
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
    return json.load(open(exp_dir("exp8") / "meta.json"))


# ======================================================================================
# Cameras parametrised by (eye, yaw, pitch, focal); the roll is fixed
# ======================================================================================
def cam_from_params(eye, yaw, pitch, f, roll):
    d = torch.stack([torch.cos(pitch) * torch.cos(yaw), torch.sin(pitch), torch.cos(pitch) * torch.sin(yaw)], 1)
    return dict(K=make_K(f), R=look_at_R(eye, eye + d, roll), t=eye)


def cam_angles(cam):
    fwd = cam["R"][:, :, 2]
    return torch.atan2(fwd[:, 2], fwd[:, 0]), torch.asin(fwd[:, 1].clamp(-1, 1))


def cam_roll(cam):
    """Roll of a camera relative to the roll-free look-at rotation: R = look_at_R(eye, eye + fwd, 0) @ Rz(roll)."""
    eye, fwd = cam["t"], cam["R"][:, :, 2]
    R0 = look_at_R(eye, eye + fwd, torch.zeros(len(eye), device=dev))
    M = R0.transpose(1, 2) @ cam["R"]
    return torch.atan2(M[:, 1, 0], M[:, 0, 0])


def expand_cam(c, n):
    return {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in c.items()}


def to_dev(c):
    return {k: v.to(dev) for k, v in c.items()}


def param_success(err, thr_t):
    """err (...,3) = rot_deg, trans, |logf|; thr_t (B,) translation threshold. Same thresholds as exp2."""
    return (err[..., 0] < ROT_T) & (err[..., 1] < thr_t) & (err[..., 2] < LOGF_T)


def optimize_lookat(fn, cam0, gt, lr, steps=T_STEPS, snap_every=GIF_EVERY):
    """Adam + cosine optimisation of eye (offset scaled by T_SCALE), yaw, pitch and log focal; roll = GT roll.

    Returns snaps (S,B,6) = [eye(3), yaw, pitch, logf] and errs (S,B,3) = [rot_deg, trans, |logf|] every `snap_every`
    steps (step 0 included)."""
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
    """sn (N,6) snapshot rows -> cameras. Non-finite rows must be fixed by the caller."""
    return cam_from_params(sn[:, :3], sn[:, 3], sn[:, 4], f0 * torch.exp(sn[:, 5]), roll)


# ======================================================================================
# Geometry-only scenes and depth rendering
# ======================================================================================
def get_geom(seed):
    """Geometry-only scene (no textures, cached on disk): mesh, pts, unit, cands, rad."""
    f = cache_dir() / f"geom_{seed:03d}.pt"
    if not f.exists():
        sc = make_scene(seed, textured=False)
        torch.save(dict(V=sc["mesh"].verts_packed().cpu(), F=sc["mesh"].faces_packed().cpu(), pts=sc["pts"].cpu(),
                        cands=sc["cands"], unit=float(sc["unit"]), rad=float(sc["rad"])), f)
        make_scene.cache_clear()
    d = torch.load(f, weights_only=False)
    return dict(mesh=Meshes([d["V"].to(dev)], [d["F"].to(dev)]), center=torch.zeros(3, device=dev), rad=d["rad"],
                pts=d["pts"].to(dev), unit=d["unit"], cands=d["cands"])


def geom_of_mesh(mesh):
    return Meshes([mesh.verts_packed()], [mesh.faces_packed()])


def _kres(K, res):
    """Intrinsics of the IMG x IMG camera for a res x res image (pixel centres at integer coordinates)."""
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


_raster = MeshRasterizer(raster_settings=RasterizationSettings(image_size=DEPTH_RES, blur_radius=0.0, faces_per_pixel=1))


@torch.no_grad()
def render_depth(geom, cam, res=DEPTH_RES, bs=64):
    """z-depth maps (B,res,res), 0 where nothing is hit. Rasterisation only: no shader, no texture."""
    assert res == DEPTH_RES
    bs = _safe_bs(geom, bs, textured=False)
    out = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        z = _raster(geom.extend(n_cams(c)), cameras=_p3d_res(c, res)).zbuf[..., 0]
        out.append(torch.where(z > 0, z, torch.zeros_like(z)))
    return torch.cat(out)


# ======================================================================================
# Metrics: NSO and DCRE
# ======================================================================================
_GRID = {}


def _grid(res):
    if res not in _GRID:
        j, i = torch.meshgrid(torch.arange(res, device=dev), torch.arange(res, device=dev), indexing="ij")
        _GRID[res] = (i.flatten().float(), j.flatten().float())
    return _GRID[res]


def unproject(cam, D):
    """Depth maps (B,res,res) -> world points (B,res*res,3). Pixel centres are at integer coordinates."""
    res = D.shape[-1]
    K = _kres(cam["K"], res)
    u, v = _grid(res)
    d = D.flatten(1)
    x = (u[None] - K[:, 0, 2, None]) / K[:, 0, 0, None] * d
    y = (v[None] - K[:, 1, 2, None]) / K[:, 1, 1, None] * d
    pc = torch.stack([x, y, d], -1)
    return cam["t"][:, None] + pc @ cam["R"].transpose(1, 2)


def to_cam_pixels(cam, X, res):
    """World points (B,N,3) -> pixel coordinates (u,v) and depth z in the camera."""
    K = _kres(cam["K"], res)
    pc = (X - cam["t"][:, None]) @ cam["R"]
    z = pc[..., 2]
    zc = z.clamp_min(1e-6)
    return K[:, 0, 0, None] * pc[..., 0] / zc + K[:, 0, 2, None], K[:, 1, 1, None] * pc[..., 1] / zc + K[:, 1, 2, None], z


@torch.no_grad()
def nso_dir(ca, Da, cb, Db, tau=TAU):
    """NSO(a->b): fraction of the pixels of a (with depth) whose 3D point is visible in b. Also returns the (B,res,res)
    boolean map of the visible pixels of a. Visible = inside b, in front of b, and |z_b - D_b| <= tau * D_b on the
    nearest pixel or one of its 4 neighbours (avoids false occlusion at depth edges)."""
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
    """Pixel displacement (normalised by the image diagonal, capped at 1) of the points of a when projected into b,
    averaged over the pixels of a with depth; plus aligned@delta fractions."""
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
    """All overlap metrics between candidate cameras c and GT cameras g (same batch size). nso_ab = NSO(c->g),
    nso_ba = NSO(g->c). Returns a dict of CPU numpy arrays (+ 'vis': visible-pixel map of c in g if want_vis)."""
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
# Scenario generators (all lengths in scene units; `unit` = scene units per metre) and acceptance rules
# ======================================================================================
def _angles(v):
    return np.arctan2(v[:, 2], v[:, 0]), np.arcsin(np.clip(v[:, 1] / np.linalg.norm(v, axis=1), -1, 1))


def _perp(g, n, fwd):
    v = g.normal(size=(n, 3))
    v -= (v @ fwd)[:, None] * fwd
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def gen_S0(g, n, c):
    d = g.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return dict(eye=c["eye0"] + 0.05 * c["Z"] * d, yaw=c["yaw0"] + g.uniform(-3, 3, n) * D2R,
                pitch=c["pitch0"] + g.uniform(-3, 3, n) * D2R, lf=g.uniform(-.03, .03, n))


def gen_S1(g, n, c):
    p = c["eye0"] + c["Z"] * c["fwd"]                       # fixation point: image centre of the GT at depth Z
    phi, m = g.uniform(0, 2 * np.pi, n), g.uniform(.3, 1.0, n) * c["Z"]
    eye = c["eye0"] + np.stack([m * np.cos(phi), g.uniform(-.1, .1, n) * c["Z"], m * np.sin(phi)], 1)
    yaw, pitch = _angles(p - eye)
    return dict(eye=eye, yaw=yaw, pitch=pitch, lf=g.uniform(-.05, .05, n))


def gen_S2(g, n, c):
    eye = c["eye0"] + (g.uniform(.10, .40, n) * c["unit"])[:, None] * _perp(g, n, c["fwd"])
    return dict(eye=eye, yaw=c["yaw0"] + g.uniform(-5, 5, n) * D2R, pitch=c["pitch0"] + g.uniform(-5, 5, n) * D2R,
                lf=np.zeros(n))


def gen_S3(g, n, c):
    d = np.linalg.norm(c["cands"][:, [0, 2]] - c["eye0"][[0, 2]], axis=1)
    pool = np.nonzero((d >= 3 * c["unit"]) & (d <= 8 * c["unit"]) & (d >= 2 * c["Z"]))[0]
    if len(pool) == 0 or c["dom_pt"] is None:
        return None
    eye = c["cands"][g.choice(pool, n)]
    yaw, pitch = _angles(c["dom_pt"] - eye)
    return dict(eye=eye, yaw=yaw, pitch=pitch, lf=g.uniform(-.05, .05, n))


def gen_S4a(g, n, c):
    lf = g.choice([-1., 1.], n) * g.uniform(.22, .51, n)    # focal x0.6 ... x1.7, never close to 1
    return dict(eye=np.tile(c["eye0"], (n, 1)), yaw=np.full(n, c["yaw0"]), pitch=np.full(n, c["pitch0"]), lf=lf)


def _dolly(g, n, c):
    m = g.uniform(-1.0, 0.5, n) * c["Z"]
    m = np.where(np.abs(m) < .1 * c["Z"], .1 * c["Z"] * np.where(m >= 0, 1, -1), m)
    return m, c["eye0"] + m[:, None] * c["fwd"], np.log(1 - m / c["Z"])   # f' = f (1 - m/Z) keeps the plane at Z fixed


def gen_S4b(g, n, c):
    _, eye, lf = _dolly(g, n, c)
    return dict(eye=eye, yaw=np.full(n, c["yaw0"]), pitch=np.full(n, c["pitch0"]), lf=lf)


def gen_S4c(g, n, c):
    _, eye, lf = _dolly(g, n, c)
    eye = eye + (g.choice([-1., 1.], n) * .2 * c["Z"])[:, None] * c["right"]
    return dict(eye=eye, yaw=c["yaw0"] + g.uniform(-5, 5, n) * D2R, pitch=np.full(n, c["pitch0"]), lf=lf)


S5_YAWS = [10, 30, 60, 90, 150]


def gen_S5(g, n, c):
    slot = np.arange(n) % (2 * len(S5_YAWS))
    yaw = c["yaw0"] + g.choice([-1., 1.], n) * np.array(S5_YAWS)[slot // 2] * D2R
    return dict(eye=np.tile(c["eye0"], (n, 1)), yaw=yaw, pitch=c["pitch0"] + g.uniform(-20, 20, n) * D2R,
                lf=np.zeros(n), slot=slot)


ACCEPT = {
    "S0": lambda m, c: np.ones(len(m["nso_min"]), bool),
    "S1": lambda m, c: (m["nso_min"] >= .6) & (m["rot"] >= 15) & (m["trans"] >= .3 * c["Z"]),
    "S2": lambda m, c: (m["nso_min"] <= .5) & (m["trans"] <= .4 * c["unit"]),
    "S3": lambda m, c: m["nso_min"] >= .5,
    "S4a": lambda m, c: (np.maximum(m["nso_ab"], m["nso_ba"]) >= .9) & (np.minimum(m["nso_ab"], m["nso_ba"]) <= .7),
    "S4b": lambda m, c: m["nso_min"] >= .5,
    "S4c": lambda m, c: m["nso_min"] >= .5,
    "S5": lambda m, c: np.ones(len(m["nso_min"]), bool),
}
GEN = dict(S0=gen_S0, S1=gen_S1, S2=gen_S2, S3=gen_S3, S4a=gen_S4a, S4b=gen_S4b, S4c=gen_S4c, S5=gen_S5)
SLOT_CAP = {"S5": 2}                      # S5: exactly two cameras per yaw value
EYE_FIXED = {"S0", "S4a", "S5"}           # scenarios in which the eye stays (nearly) at the GT eye

# Exact pre-filters that need no rendering (they are sub-expressions of ACCEPT, so they never change what is accepted).
POSE_RULE = {
    "S1": lambda m, c: (m["rot"] >= 15) & (m["trans"] >= .3 * c["Z"]),
    "S2": lambda m, c: m["trans"] <= .4 * c["unit"],
}
# Predicted margin of the NSO part of ACCEPT from the proxy's coarse NSO (a, b) = (NSO(c->g), NSO(g->c)):
# >= 0 means "the rule is expected to hold". Scenarios without an NSO rule (S0, S5) are not ranked.
_PM_GE5 = lambda a, b: np.minimum(a, b) - .5
PRED_MARGIN = {
    "S1": lambda a, b: np.minimum(a, b) - .6,
    "S2": lambda a, b: .5 - np.minimum(a, b),
    "S3": _PM_GE5,
    "S4a": lambda a, b: np.minimum(np.maximum(a, b) - .9, .7 - np.minimum(a, b)),
    "S4b": _PM_GE5,
    "S4c": _PM_GE5,
}


# ======================================================================================
# GT statistics used to choose the GTs of S2 / S3
# ======================================================================================
@torch.no_grad()
def depth_discontinuity(D):
    """Fraction of pixels whose depth ratio to the right or lower neighbour exceeds 1.5. D (B,H,W)."""
    flag = torch.zeros_like(D, dtype=torch.bool)
    for a, b, sl in ((D[:, :, 1:], D[:, :, :-1], (slice(None), slice(None), slice(None, -1))),
                     (D[:, 1:, :], D[:, :-1, :], (slice(None), slice(None, -1), slice(None)))):
        ok = (a > 0) & (b > 0)
        r = torch.maximum(a, b) / torch.minimum(a, b).clamp_min(1e-6)
        flag[sl] |= ok & (r > 1.5)
    return flag.float().mean((1, 2))


@torch.no_grad()
def dominant_surface(cam, D):
    """(share, centre) of the dominant planar surface of one view (cam batch of 1, D (H,W)): share = fraction of the
    pixels with a valid normal whose normal is within 15 deg of the modal normal; centre = mean 3D point of them."""
    res = D.shape[-1]
    X = unproject(cam, D[None])[0].view(res, res, 3)
    a, b = X[:-1, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, :-1]
    n = torch.cross(a, b, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d0, d1, d2 = D[:-1, :-1], D[:-1, 1:], D[1:, :-1]
    ok = (d0 > 0) & (d1 > 0) & (d2 > 0) & ((d1 - d0).abs() < .1 * d0) & ((d2 - d0).abs() < .1 * d0)
    sgn = torch.where((n * (cam["t"][0] - X[:-1, :-1])).sum(-1) < 0, -1.0, 1.0)
    n = n * sgn[..., None]
    N, P = n[ok], X[:-1, :-1][ok]
    if len(N) < 50:
        return 0.0, None
    sim = N @ N.T
    inl = sim >= math.cos(15 * D2R)
    j = int(inl.sum(1).argmax())
    return float(inl[j].float().mean()), P[inl[j]].mean(0).cpu().numpy()


# ======================================================================================
# stage pairs
# ======================================================================================
def pairs_path(seed):
    return cache_dir() / f"exp8_pairs_{seed:03d}.pt"


def load_pairs(seed):
    return torch.load(pairs_path(seed), weights_only=False)


def _gt_context(gts, i, Z, unit, cands, dom_pt):
    R = gts["R"][i].cpu().numpy()
    fwd = R[:, 2]
    return dict(eye0=gts["t"][i].cpu().numpy(), fwd=fwd, right=R[:, 0], yaw0=math.atan2(fwd[2], fwd[0]),
                pitch0=math.asin(float(np.clip(fwd[1], -1, 1))), Z=Z, unit=unit, cands=cands, dom_pt=dom_pt)


def _valid_depth(D, unit):
    """Same view test as scene._depth_ok (>= 90 % of the pixels hit, <= 3 % closer than MIN_NEAR, median depth >=
    MIN_MED) but on the depth maps D (B,H,W) that are rendered anyway for the metrics (no extra 224 px rasterisation)."""
    hit = D > 0
    zi = torch.where(hit, D, torch.full_like(D, 1e9))
    near = (zi < MIN_NEAR * unit).float().mean((1, 2))
    med = zi.flatten(1).median(1).values
    return (hit.float().mean((1, 2)) >= .9) & (near <= .03) & (med >= MIN_MED * unit)


_WORLD = {}


def get_world(seed, geom):
    """Proxy world of a scene (None if switched off or if it cannot be built). It is re-sampled from the cached mesh
    (nothing is stored on disk) and only the last scene is kept."""
    if not USE_PROXY:
        return None
    if seed not in _WORLD:
        _WORLD.clear()
        try:
            torch.manual_seed(8000 + seed)
            pts = sample_points_from_meshes(geom["mesh"], PROXY_POINTS)[0]
            _WORLD[seed] = ProxyWorld(pts, geom["unit"], IMG)
            del pts
        except Exception as e:                      # the proxy only accelerates the search: fall back to blind sampling
            print(f"[exp8] proxy world unavailable for scene {seed} ({type(e).__name__}: {e}); blind sampling")
            _WORLD[seed] = None
        torch.cuda.empty_cache()
    return _WORLD[seed]


def _proxy_depth_error(world, gts, Dg, unit):
    """Median relative error of the proxy's coarse depth w.r.t. the rasterised depth (both of the GT cameras)."""
    Dp = world.depth(gts, PROXY_RES, PROXY_RANGE_M * unit)
    Dr = Fnn.interpolate(Dg[:, None], size=(PROXY_RES, PROXY_RES), mode="nearest")[:, 0]
    ok = (Dp > 0) & (Dr > 0)
    if not bool(ok.any()):
        return 1.0
    return float(((Dp - Dr).abs() / Dr.clamp_min(1e-6))[ok].median())


def _propose(name, c, n, roll, tree, g_rng, gt1):
    """n random cameras of scenario `name` around the GT `gt1`, already passed through the cheap *exact* filters (pitch
    limit, eye in free space, pose rule). Nothing is rendered. Returns None if the generator cannot produce cameras,
    else a dict with the number of proposals `n`, the number kept `m` and, for the kept ones, eye / yaw / pitch / f /
    rot / trans / slot arrays and the camera batch `cam`."""
    P = GEN[name](g_rng, n, c)
    if P is None:
        return None
    n = len(P["lf"])
    eye, yaw, pitch = P["eye"], P["yaw"], P["pitch"]
    ok = np.abs(pitch) <= PITCH_MAX
    if name not in EYE_FIXED:
        ok &= tree.query(eye[:, [0, 2]])[0] <= .3 * c["unit"]       # eye must be in free space (near a valid eye)
    sel = np.nonzero(ok)[0]
    if len(sel) == 0:
        return dict(n=n, m=0)
    f = c["f0"] * np.exp(P["lf"][sel])
    cam = cam_from_params(to_tensor(eye[sel]), to_tensor(yaw[sel]), to_tensor(pitch[sel]), to_tensor(f),
                          torch.full((len(sel),), roll, device=dev))
    e = pose_errors(cam, expand_cam(gt1, len(sel)))
    rot, trans = e["rot_deg"].cpu().numpy(), e["trans"].cpu().numpy()
    keep = POSE_RULE[name](dict(rot=rot, trans=trans), c) if name in POSE_RULE else np.ones(len(sel), bool)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return dict(n=n, m=0)
    src = sel[idx]
    slot = P["slot"][src].astype(int) if "slot" in P else np.zeros(len(idx), int)
    return dict(n=n, m=len(idx), eye=eye[src], yaw=yaw[src], pitch=pitch[src], f=f[idx], rot=rot[idx], trans=trans[idx],
                slot=slot, cam=idx_cams(cam, torch.as_tensor(idx, device=dev)))


def _proxy_scores(name, world, cam, gt1, Dg_c, c):
    """(margin, valid) of the cameras `cam` according to the proxy: margin >= 0 = the NSO rule of the scenario is
    expected to hold; valid = the view looks acceptable (same test as _valid_depth, with slack for the coarse depth)."""
    m = n_cams(cam)
    Dc = world.depth(cam, PROXY_RES, PROXY_RANGE_M * c["unit"])
    gtx, Dgx = expand_cam(gt1, m), Dg_c.expand(m, -1, -1)
    ab = world.nso(cam, Dc, gtx, Dgx, PROXY_RES, TAU).cpu().numpy()      # NSO(c -> g)
    ba = world.nso(gtx, Dgx, cam, Dc, PROXY_RES, TAU).cpu().numpy()      # NSO(g -> c)
    hit, near, med = world.view_stats(Dc, c["unit"], MIN_NEAR)
    valid = ((hit >= .8) & (near <= .06) & (med >= .8 * MIN_MED * c["unit"])).cpu().numpy()
    return PRED_MARGIN[name](ab, ba), valid


def _fill(name, gi, c, roll, geom, gts_dev, Dg, tree, g_rng, world=None):
    """Cameras of one (scenario, GT): up to N_PER accepted ones. Returns (rows, stats).

    Per round: random proposals -> exact pose pre-filter (no rendering) -> ranking by the coarse proxy -> the best
    VERIFY_BS are rasterised once (64 px depth) -> view test -> NSO / DCRE -> ACCEPT (the rendered NSO decides).
    Scenarios with a proxy rule get MAX_ROUNDS proxy rounds plus one blind round (random proposals, no proxy) as a
    safety net against a wrong proxy; the other scenarios use blind rounds only."""
    acc_fn, cap = ACCEPT[name], SLOT_CAP.get(name, N_PER)
    gt1 = idx_cams(gts_dev, [gi])
    use_proxy = world is not None and name in PRED_MARGIN
    Dg_c = world.depth(gt1, PROXY_RES, PROXY_RANGE_M * c["unit"]) if use_proxy else None
    modes = ["proxy"] * MAX_ROUNDS + ["blind"] if use_proxy else ["blind"] * MAX_ROUNDS
    kept, slots = [], {}
    st = dict(proposed=0, pose_ok=0, proxy_ok=0, raster=0, accepted=0)
    for mode in modes:
        if len(kept) >= N_PER:
            break
        p = _propose(name, c, PROPOSALS if mode == "proxy" else VERIFY_BS, roll, tree, g_rng, gt1)
        if p is None:
            break
        st["proposed"] += p["n"]
        st["pose_ok"] += p["m"]
        if p["m"] == 0:
            continue
        order = np.arange(p["m"])
        if mode == "proxy":
            margin, valid = _proxy_scores(name, world, p["cam"], gt1, Dg_c, c)
            cand = np.nonzero(valid & (margin >= PROXY_BAR))[0]
            sure = cand[margin[cand] >= PROXY_SURE]                  # expected to satisfy the rule: random order, so the
            rest = cand[margin[cand] < PROXY_SURE]                   # accepted cameras are not all at the extreme end
            order = np.concatenate([g_rng.permutation(sure), rest[np.argsort(-margin[rest], kind="stable")]]).astype(int)
            st["proxy_ok"] += len(order)
        order = order[:VERIFY_BS]
        if len(order) == 0:
            continue
        cv = idx_cams(p["cam"], torch.as_tensor(order, device=dev))
        Dc = render_depth(geom["mesh"], cv)
        st["raster"] += len(order)
        good = np.nonzero(_valid_depth(Dc, c["unit"]).cpu().numpy())[0]
        if len(good) == 0:
            continue
        order, gsel = order[good], torch.as_tensor(good, device=dev)
        cv, Dc = idx_cams(cv, gsel), Dc[gsel]
        m = len(order)
        met = pair_metrics(cv, Dc, expand_cam(gt1, m), Dg[gi][None].expand(m, -1, -1))
        met["rot"], met["trans"] = p["rot"][order], p["trans"][order]
        for j in np.nonzero(acc_fn(met, c))[0]:
            k = order[j]
            s_ = int(p["slot"][k])
            if slots.get(s_, 0) >= cap or len(kept) >= N_PER:
                continue
            slots[s_] = slots.get(s_, 0) + 1
            kept.append(dict(eye=p["eye"][k], yaw=p["yaw"][k], pitch=p["pitch"][k], f=p["f"][k], gt=gi,
                             nso_ab=met["nso_ab"][j], nso_ba=met["nso_ba"][j], nso_min=met["nso_min"][j],
                             rot=met["rot"][j], trans=met["trans"][j], lf=float(np.log(p["f"][k] / c["f0"]))))
    st["accepted"] = len(kept)
    return kept, st


def build_pairs(seed):
    geom = get_geom(seed)
    world = get_world(seed, geom)
    g_rng = np.random.default_rng(8000 + seed)
    unit, mesh = geom["unit"], geom["mesh"]
    # --- 40 GT cameras; #0 is the GT of the exp1 cache (validated in batches on the 64 px depth)
    d0 = torch.load(cache_dir() / f"scene_{seed:03d}.pt", weights_only=False)
    gl = [to_dev(d0["gt"])]
    tries = 0
    while len(gl) < N_GT_POOL and tries < 20 * N_GT_POOL:
        m = 2 * (N_GT_POOL - len(gl)) + 8
        tries += m
        cand = cat_cams([sample_gt(g_rng, geom) for _ in range(m)])
        ok = np.nonzero(_valid_depth(render_depth(mesh, cand), unit).cpu().numpy())[0]
        gl += [idx_cams(cand, [int(j)]) for j in ok[:N_GT_POOL - len(gl)]]
    if len(gl) < N_GT_POOL:
        raise RuntimeError(f"scene {seed}: only {len(gl)} valid GT cameras")
    gts = cat_cams(gl)
    Dg = render_depth(mesh, gts)
    if world is not None:                                   # safety net: is the proxy consistent with the rasteriser here?
        err = _proxy_depth_error(world, gts, Dg, unit)
        print(f"  scene {seed}: proxy median relative depth error {err:.3f}", end=" ")
        if err > PROXY_MAX_ERR:
            print(f"> {PROXY_MAX_ERR}: proxy switched off for this scene (blind sampling)")
            world = None
        else:
            print("(ok)")
    Zs = np.array([float(torch.quantile(Dg[i][Dg[i] > 0], .25)) for i in range(N_GT_POOL)])
    disc = depth_discontinuity(Dg).cpu().numpy()
    dom = [dominant_surface(idx_cams(gts, [i]), Dg[i]) for i in range(N_GT_POOL)]
    share, dom_pt = np.array([d[0] for d in dom]), [d[1] for d in dom]
    roll = cam_roll(gts).cpu().numpy()
    f0 = gts["K"][:, 0, 0].cpu().numpy()
    tree = cKDTree(geom["cands"][:, [0, 2]])

    def ctx(gi):
        c = _gt_context(gts, gi, Zs[gi], unit, geom["cands"], dom_pt[gi])
        c["f0"] = f0[gi]
        return c

    first = list(range(N_GT))
    gt_sets = {s: first for s in SCENARIOS}
    old = dict(S2=[int(i) for i in np.argsort(-disc)[:N_GT]],                       # most depth discontinuities
               S3=[int(i) for i in np.argsort(-share)[:N_GT] if share[i] >= .4])    # largest dominant plane
    for name in ("S2", "S3"):                               # GTs around which the scenario is actually buildable
        gt_sets[name] = old[name]
        if world is None:
            continue
        score = np.zeros(N_GT_POOL, int)
        for gi in range(N_GT_POOL):
            if name == "S3" and dom_pt[gi] is None:
                continue
            c, gt1 = ctx(gi), idx_cams(gts, [gi])
            p = _propose(name, c, FEAS_PROPOSALS, float(roll[gi]), tree, g_rng, gt1)
            if p is None or p["m"] == 0:
                continue
            margin, valid = _proxy_scores(name, world, p["cam"], gt1, world.depth(gt1, PROXY_RES, PROXY_RANGE_M * unit), c)
            score[gi] = int((valid & (margin >= 0)).sum())
        best = [int(i) for i in np.argsort(-score, kind="stable") if score[i] > 0][:N_GT]
        gt_sets[name] = best + [i for i in old[name] if i not in best][:N_GT - len(best)]
    scen, counts = {}, []
    for name in SCENARIOS:
        t0 = time.time()
        rows, tot = [], dict(proposed=0, pose_ok=0, proxy_ok=0, raster=0, accepted=0)
        for gi in gt_sets[name]:
            r, st = _fill(name, gi, ctx(gi), float(roll[gi]), geom, gts, Dg, tree, g_rng, world)
            rows += r
            for k in tot:
                tot[k] += st[k]
        used = len(rows) >= MIN_CAMS
        print(f"  scene {seed} {name}: {len(rows)} cams ({'used' if used else 'DROPPED'}), proposed {tot['proposed']}, "
              f"pose-ok {tot['pose_ok']}, proxy-ok {tot['proxy_ok']}, rasterised {tot['raster']} "
              f"({time.time() - t0:.0f}s)", flush=True)
        counts.append(dict(scene=seed, scenario=name, n=len(rows), used=used, gts=gt_sets[name],
                           per_gt=[sum(r["gt"] == g for r in rows) for g in gt_sets[name]], **tot))
        if used:
            rank = np.zeros(len(rows), int)
            seen = {}
            for k, r in enumerate(rows):
                rank[k] = seen.get(r["gt"], 0)
                seen[r["gt"]] = rank[k] + 1
            scen[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            scen[name]["rank"] = rank
    torch.save(dict(version=EXP8_VERSION, scene=seed, gts={k: v.cpu() for k, v in gts.items()}, Z=Zs, roll=roll,
                    disc=disc, share=share, scen=scen, counts=counts), pairs_path(seed))


def _pdist(rot, trans, Z, lf):
    return rot / 90. + trans / Z + np.abs(lf)


def scenario_check(seeds):
    """scenario_counts.csv and scenario_check.png (initial NSO_min vs. parametric distance, + random exp1 cameras)."""
    out = exp_dir("exp8")
    rows, pts = [], {s: [] for s in SCENARIOS}
    for seed in seeds:
        P = load_pairs(seed)
        rows += P["counts"]
        for name, s in P["scen"].items():
            pts[name].append(np.stack([_pdist(s["rot"], s["trans"], P["Z"][s["gt"]], s["lf"]), s["nso_min"]], 1))
    pd.DataFrame(rows).to_csv(out / "scenario_counts.csv", index=False)
    ref = []
    for seed in [s for s in seeds if s in TEST_SCENES][:3]:      # random exp1 cameras of 3 scenes as reference cloud
        P, geom = load_pairs(seed), get_geom(seed)
        d = torch.load(cache_dir() / f"scene_{seed:03d}.pt", weights_only=False)
        cams, gt = to_dev(d["cams"]), to_dev(d["gt"])
        n = n_cams(cams)
        Dg = render_depth(geom["mesh"], gt)
        m = pair_metrics(cams, render_depth(geom["mesh"], cams), expand_cam(gt, n), Dg.expand(n, -1, -1))
        e = pose_errors(cams, expand_cam(gt, n))
        lf = np.log(cams["K"][:, 0, 0].cpu().numpy() / gt["K"][0, 0, 0].item())
        ref.append(np.stack([_pdist(e["rot_deg"].cpu().numpy(), e["trans"].cpu().numpy(), P["Z"][0], lf), m["nso_min"]], 1))
    ref = np.concatenate(ref) if ref else None
    fig, ax = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    for a, name in zip(ax.flat, SCENARIOS):
        if ref is not None:
            a.scatter(ref[:, 0], ref[:, 1], s=3, c="#cccccc", label="random exp1 cameras")
        if pts[name]:
            p = np.concatenate(pts[name])
            a.scatter(p[:, 0], p[:, 1], s=4, c="#08519c", label=f"{name} (n={len(p)})")
        a.set_title(SCEN_TITLES[name], fontsize=9)
        a.set_xlim(0, 4)
        a.legend(fontsize=7, loc="upper right")
    fig.supxlabel("parametric distance = rot/90deg + trans/Z + |log f ratio|")
    fig.supylabel("initial NSO_min")
    fig.tight_layout()
    fig.savefig(out / "scenario_check.png", dpi=130)
    plt.close(fig)


def stage_pairs():
    seed_all(CFG["seed"])
    seeds = CAL_SCENES + list(TEST_SCENES)
    for seed in seeds:
        f = pairs_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("version") == EXP8_VERSION:
            continue
        t0 = time.time()
        build_pairs(seed)
        n = {k: len(v["gt"]) for k, v in load_pairs(seed)["scen"].items()}
        print(f"pairs scene {seed}: {n} ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    scenario_check(seeds)


# ======================================================================================
# stage opt
# ======================================================================================
def opt_path(seed):
    return cache_dir() / f"exp8_opt_{seed:03d}.pt"


def load_opt(seed):
    return torch.load(opt_path(seed), weights_only=False)


def scene_batch(P):
    """All cameras of a scene (every used scenario) in one batch. Returns cams, GT cams (one per camera), meta."""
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
    print("losses:", {n: lrs[n] for n in names})
    for seed in CAL_SCENES + list(TEST_SCENES):
        f = opt_path(seed)
        if f.exists() and torch.load(f, weights_only=False).get("version") == EXP8_VERSION:
            continue
        P = load_pairs(seed)
        cam0, gt, meta = scene_batch(P)
        snaps, errs, ms, cal = {}, {}, {}, {}
        for L in names:
            torch.cuda.synchronize()
            t0 = time.time()
            s, e = optimize_lookat(LOSSES[L][0], cam0, gt, lrs[L], T_STEPS, GIF_EVERY)
            torch.cuda.synchronize()
            ms[L] = (time.time() - t0) / T_STEPS * 1e3
            snaps[L], errs[L] = s.cpu(), e.cpu()
            if seed in CAL_SCENES:                                   # same cameras, cosine over 500 instead of 300 steps
                cal[L] = optimize_lookat(LOSSES[L][0], cam0, gt, lrs[L], CAL_STEPS, CAL_STEPS)[1][-1].cpu()
        torch.save(dict(version=EXP8_VERSION, scene=seed, steps=T_STEPS, losses=names, snaps=snaps, errs=errs, ms=ms,
                        cal=cal, **meta), f)
        print(f"opt scene {seed}: {n_cams(cam0)} cameras, ms/step (batch) " + ", ".join(f"{k}={v:.1f}" for k, v in ms.items()))
    write_calibration(names)


def write_calibration(names):
    rows = []
    for seed in CAL_SCENES:
        if not opt_path(seed).exists():
            continue
        O, geom = load_opt(seed), get_geom(seed)
        P = load_pairs(seed)
        gt_t = P["gts"]["t"].to(dev)
        thr_gt = TRANS_FRAC * (gt_t - geom["pts"].mean(0)).norm(dim=1)
        thr = thr_gt[torch.as_tensor(O["gt_idx"], device=dev)].cpu()
        for L in names:
            s300 = param_success(O["errs"][L][-1], thr).float().numpy()
            s500 = param_success(O["cal"][L], thr).float().numpy()
            for si, sn in enumerate(O["names"]):
                m = O["scen_id"] == si
                rows.append(dict(scene=seed, scenario=sn, loss=L, succ_300=s300[m].mean(), succ_500=s500[m].mean()))
    if rows:
        df = pd.DataFrame(rows).groupby(["scenario", "loss"], as_index=False)[["succ_300", "succ_500"]].mean()
        df.to_csv(exp_dir("exp8") / "calibration_300_vs_500.csv", index=False)
        print(df.to_string(index=False))


# ======================================================================================
# stage metric
# ======================================================================================
def metric_scene(seed, names):
    P, O, geom = load_pairs(seed), load_opt(seed), get_geom(seed)
    cam0, gt_all, meta = scene_batch(P)
    sel = np.nonzero(meta["rank"] < N_EVAL_PER_GT)[0]
    sel_t = torch.as_tensor(sel, device=dev)
    gts = to_dev(P["gts"])
    Dgt = render_depth(geom["mesh"], gts)
    thr_gt = TRANS_FRAC * (gts["t"] - geom["pts"].mean(0)).norm(dim=1)
    f0, roll = cam0["K"][sel_t, 0, 0], cam_roll(idx_cams(gt_all, sel_t))
    gi = torch.as_tensor(meta["gt_idx"][sel], device=dev)
    ks = [s // GIF_EVERY for s in EVAL_STEPS]
    nk, ns = len(ks), len(sel)
    frames = []
    for L in names:
        sn = O["snaps"][L][ks][:, sel].to(dev)                           # (nk, ns, 6)
        err = O["errs"][L][ks][:, sel].to(dev)
        bad = ~torch.isfinite(sn).all(-1)                                 # diverged -> evaluate step 0, then overwrite
        sn = torch.where(bad[..., None], sn[:1].expand_as(sn), sn)
        flat = sn.reshape(nk * ns, 6)
        rep = lambda x: x.repeat(nk)
        cams = cams_from_snaps(flat, rep(f0), rep(roll))
        gtr = idx_cams(gts, rep(gi))
        D = render_depth(geom["mesh"], cams)
        m = pair_metrics(cams, D, gtr, Dgt[rep(gi)])
        badf = bad.reshape(-1).cpu().numpy()
        for k in ("nso_ab", "nso_ba", "nso_min", "nso_sym", "al01", "al05"):
            m[k][badf] = 0.0
        for k in ("dcre_gc", "dcre_cg", "dcre_sym"):
            m[k][badf] = 1.0
        succ = param_success(err.reshape(-1, 3), rep(thr_gt[gi])).cpu().numpy()
        df = pd.DataFrame(m)
        df["rot_deg"], df["trans"], df["logf"] = err.reshape(-1, 3).cpu().numpy().T
        df["succ"] = succ
        df["scene"], df["loss"] = seed, L
        df["step"] = np.repeat(EVAL_STEPS, ns)
        df["gt"] = np.tile(meta["gt_idx"][sel], nk)
        df["cam"] = np.tile(meta["cam_idx"][sel], nk)
        df["scenario"] = np.tile(np.array(meta["names"])[meta["scen_id"][sel]], nk)
        frames.append(df)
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
    print("saved", len(df), "rows")


# ======================================================================================
# stage analyze
# ======================================================================================
def cluster_mean_ci(v, scenes, B=1000, seed=0):
    """Mean and 95% cluster-bootstrap CI (whole scenes are resampled)."""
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


def camera_features(df):
    """One row per (scenario, loss, scene, gt, cam): final value, AUC, worst value, time to 0.95 ..."""
    df = df.sort_values(["scenario", "loss", "scene", "gt", "cam", "step"]).reset_index(drop=True)
    nT = len(EVAL_STEPS)
    assert len(df) % nT == 0
    M, Dm, Sm = (df[c].to_numpy().reshape(-1, nT) for c in ("nso_min", "dcre_gc", "succ"))
    x = np.array(EVAL_STEPS, float)
    t95 = np.full(len(M), np.nan)
    for i, row in enumerate(M):
        j = np.nonzero(row >= .95)[0]
        if len(j):
            j = j[0]
            t95[i] = 0.0 if j == 0 else x[j - 1] + (.95 - row[j - 1]) / max(row[j] - row[j - 1], 1e-9) * (x[j] - x[j - 1])
    feat = df.iloc[::nT][["scenario", "loss", "scene", "gt", "cam"]].reset_index(drop=True)
    feat["nso_final"], feat["nso_auc"] = M[:, -1], _trapz(M, x, axis=1) / x[-1]
    feat["nso_worst"], feat["t95"] = M.min(1), t95
    feat["reached95"] = (~np.isnan(t95)).astype(float)
    feat["dcre_final"], feat["succ_final"] = Dm[:, -1], Sm[:, -1].astype(float)
    return feat


def plot_scenario(df, scen, names, lrs, out):
    cols = loss_colors(names)
    d = df[df.scenario == scen]
    n_cam = d[["scene", "gt", "cam"]].drop_duplicates().shape[0]
    n_sc = d.scene.nunique()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    table = []
    for a, (col, ttl) in zip(ax, [("nso_min", "NSO_min (higher = better)"), ("dcre_gc", "DCRE (lower = better)")]):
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
                table.append(dict(scenario=scen, metric=col, loss=L, step=s, mean=m_, ci_lo=l_, ci_hi=h_))
            a.plot(st, mu, "-o", ms=3, color=cols[L], label=label(L, lrs[L]))
            a.fill_between(st, lo, hi, color=cols[L], alpha=.18, lw=0)
        a.set_title(ttl)
        a.set_xlabel("optimisation step")
        a.set_ylabel(col)
        a.set_xlim(0, T_STEPS)
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(SCEN_TITLES[scen])
    fig.text(.5, .005, f"Adam, cosine, T={T_STEPS}, T_SCALE={T_SCALE:g} | {n_cam} cameras, {n_sc} scenes | "
                       f"TAU={TAU}, DEPTH_RES={DEPTH_RES} | mean with 95% scene-cluster bootstrap CI", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, .95))
    fig.savefig(out / "figs" / f"curve_{scen}.png", dpi=140)
    plt.close(fig)
    pd.DataFrame(table).to_csv(out / "figs" / f"curve_{scen}.csv", index=False)


def stage_analyze():
    out = exp_dir("exp8")
    (out / "figs").mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    df = pd.read_csv(out / "exp8_metric.csv.gz")
    scens = [s for s in SCENARIOS if s in set(df.scenario)]
    for s in scens:
        plot_scenario(df, s, names, lrs, out)
    feat = camera_features(df)
    feat.to_csv(out / "camera_features.csv.gz", index=False)
    # ---- summary: scenario x loss, mean + 95% CI over scenes
    cols = ["nso_final", "nso_auc", "nso_worst", "dcre_final", "succ_final", "reached95"]
    rows = []
    for (s, L), g in feat.groupby(["scenario", "loss"]):
        r = dict(scenario=s, loss=L, n_cams=len(g), n_scenes=g.scene.nunique())
        for c in cols:
            m_, lo, hi = cluster_mean_ci(g[c].values, g.scene.values)
            r[c], r[c + "_lo"], r[c + "_hi"] = m_, lo, hi
        m_, lo, hi = cluster_mean_ci(g.t95.values, g.scene.values)         # mean over the cameras that reach 0.95
        r["t95_mean_reached"], r["t95_lo"], r["t95_hi"] = m_, lo, hi
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    # ---- paired differences of our losses against P-MSE and SE3-geo (scene means, Wilcoxon + Holm)
    ours, base = names[2:], ["P-MSE", "SE3-geo"]
    prow = []
    for s in scens:
        fs = feat[feat.scenario == s]
        for met in ("nso_final", "nso_auc", "dcre_final"):
            pv = fs.pivot_table(index=["scene", "gt", "cam"], columns="loss", values=met)
            for o in ours:
                for b in base:
                    diff = (pv[o] - pv[b]).groupby(level="scene").mean().dropna()
                    mu, lo, hi = cluster_mean_ci(diff.values, np.arange(len(diff)))
                    try:
                        p = stats.wilcoxon(diff.values).pvalue
                    except ValueError:
                        p = 1.0
                    prow.append(dict(scenario=s, metric=met, ours=o, baseline=b, n_scenes=len(diff), diff_mean=mu,
                                     ci_lo=lo, ci_hi=hi, p=p))
    pr = pd.DataFrame(prow)
    pr["p_holm"] = holm(pr.p.values)
    pr.to_csv(out / "paired_vs_baselines.csv", index=False)
    # ---- compact bar chart: final NSO_min per scenario and loss
    cols_ = loss_colors(names)
    summ = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    w = .16
    for i, L in enumerate(names):
        g = summ[summ.loss == L].set_index("scenario").reindex(scens)
        ax.bar(np.arange(len(scens)) + (i - 2) * w, g.nso_final, w, color=cols_[L], label=label(L, lrs[L]),
               yerr=[g.nso_final - g.nso_final_lo, g.nso_final_hi - g.nso_final], capsize=2)
    ax.set_xticks(range(len(scens)))
    ax.set_xticklabels(scens)
    ax.set_ylabel(f"NSO_min at step {T_STEPS}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "figs" / "summary_bars.png", dpi=140)
    plt.close(fig)
    print(pr[pr.metric == "nso_final"].to_string(index=False))


# ======================================================================================
# stage gifs (textured: the only stage where textures are decoded)
# ======================================================================================
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _curve_panel(w, h, nso, colors, k, font):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    x0, x1, y0, y1 = 46, w - 14, 8, h - 24
    d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150))
    for yy in (0, .5, 1.):
        yp = y1 - (y1 - y0) * yy
        d.line([x0, yp, x1, yp], fill=(225, 225, 225))
        d.text((8, yp - 7), f"{yy:.1f}", fill="black", font=font)
    yp = y1 - (y1 - y0) * .95
    d.line([x0, yp, x1, yp], fill=(0, 170, 0))
    nF = nso.shape[1]
    X = lambda i: x0 + (x1 - x0) * i / (nF - 1)
    for li in range(nso.shape[0]):
        pts = [(X(i), y1 - (y1 - y0) * float(nso[li, i])) for i in range(k + 1)]
        if len(pts) > 1:
            d.line(pts, fill=colors[li], width=2)
    d.line([X(k), y0, X(k), y1], fill=(0, 0, 0))
    d.text((x0, y1 + 5), f"NSO_min over the optimisation (step 0 ... {T_STEPS}); green line = 0.95", fill="black", font=font)
    return im


def make_gif(sc, geom, P, O, si, cj, names, lrs, gif_path, scene, font, fsmall):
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
    img, _ = render_batch(sc["mesh"], cams)                              # textured colour renders (the only ones)
    gt_img, _ = render_batch(sc["mesh"], gt1)
    D = render_depth(geom, cams)
    Dg = render_depth(geom, gt1)
    m = pair_metrics(cams, D, expand_cam(gt1, n), Dg.expand(n, -1, -1), want_vis=True)
    vis = (Fnn.interpolate(m["vis"].to(dev)[:, None].float(), size=(IMG, IMG), mode="nearest")[:, 0] > .5).cpu().numpy()
    u8 = (img.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
    green, red = np.array([0, 200, 0], np.float32), np.array([220, 0, 0], np.float32)
    ov = np.where(vis[..., None], u8 * .75 + green * .25, u8 * .65 + red * .35).astype(np.uint8)
    nso = m["nso_min"].reshape(len(names), nF)
    dcre = m["dcre_gc"].reshape(len(names), nF)
    colors = [tuple(int(255 * c) for c in to_rgb(loss_colors(names)[L])) for L in names]
    gt_u8 = (gt_img[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    W, HDR, TXT, CUR = IMG * (1 + len(names)), 24, 52, 112
    frames = []
    for k in range(nF):
        cv = Image.new("RGB", (W, HDR + IMG + TXT + CUR), "white")
        d = ImageDraw.Draw(cv)
        d.text((6, 4), f"{SCEN_TITLES[O['names'][si]]} | scene {scene} | step {k * GIF_EVERY:3d}/{T_STEPS}"
                       f"   (green = surface also seen by the GT, red = not)", fill="black", font=font)
        cv.paste(Image.fromarray(gt_u8), (0, HDR))
        d.text((4, HDR + IMG + 4), "GT camera", fill="black", font=font)
        for p, L in enumerate(names, start=1):
            q = (p - 1) * nF + k
            cv.paste(Image.fromarray(ov[q]), (p * IMG, HDR))
            if nso[p - 1, k] >= .95:
                d.rectangle([p * IMG, HDR, p * IMG + IMG - 1, HDR + IMG - 1], outline=(0, 170, 0), width=4)
            d.text((p * IMG + 4, HDR + IMG + 3), label(L, lrs[L], ascii_=True), fill="black", font=fsmall)
            d.text((p * IMG + 4, HDR + IMG + 18), f"NSO_min {nso[p - 1, k]:.3f}", fill="black", font=font)
            d.text((p * IMG + 4, HDR + IMG + 34), f"DCRE {dcre[p - 1, k]:.3f}", fill="black", font=font)
        cv.paste(_curve_panel(W, CUR, nso, colors, k, font), (0, HDR + IMG + TXT))
        frames.append(cv)
    frames += [frames[-1]] * 12
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=70, loop=0)
    return dict(scenario=O["names"][si], scene=scene, cam=cj, gt=gi,
                **{f"{L}|nso_final": float(nso[i, -1]) for i, L in enumerate(names)},
                **{f"{L}|dcre_final": float(dcre[i, -1]) for i, L in enumerate(names)}, nso0=float(nso[0, 0]))


def stage_gifs():
    seed_all(CFG["seed"])
    out = exp_dir("exp8")
    gdir = out / "gifs"
    gdir.mkdir(exist_ok=True)
    meta = load_meta()
    names, lrs = meta["losses"], meta["lr"]
    rng = np.random.default_rng(GIF_SEED)
    P_ = {s: load_pairs(s) for s in TEST_SCENES}
    pick = []                                  # (scenario index name, scene, camera) chosen at random with a fixed seed
    for sn in SCENARIOS:
        avail = [s for s in TEST_SCENES if sn in P_[s]["scen"]]
        for sc_id in rng.permutation(avail)[:N_GIF]:
            pick.append((sn, int(sc_id), int(rng.integers(len(P_[int(sc_id)]["scen"][sn]["gt"])))))
    font, fsmall = _font(13), _font(11)
    rows = []
    for scene in sorted({p[1] for p in pick}):
        sc = make_scene(scene, textured=True)                           # assembled once per scene
        geom = geom_of_mesh(sc["mesh"])
        O = load_opt(scene)
        for sn, sc_id, cj in [p for p in pick if p[1] == scene]:
            si = O["names"].index(sn)
            rows.append(make_gif(sc, geom, P_[scene], O, si, cj, names, lrs, gdir / f"{sn}_scene{scene}.gif", scene,
                                 font, fsmall))
            print(f"gif {len(rows)}/{len(pick)}", end="\r")
        make_scene.cache_clear()
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / "gif_summary.csv", index=False)
    print("\nzip:", shutil.make_archive(str(out / "gifs"), "zip", gdir))


# ======================================================================================
# stage validate
# ======================================================================================
def _room():
    s, h = 3.0, 1.5
    V = torch.tensor([[x, y, z] for x in (-s, s) for y in (-h, h) for z in (-s, s)], dtype=torch.float32, device=dev)
    F = torch.tensor([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=torch.int64, device=dev)
    return Meshes([V], [F])


def _tcam(yaw=math.pi / 2, pitch=0., roll=0., f=IMG / 2, eye=(0., 0., 0.)):
    one = lambda v: torch.tensor([v], dtype=torch.float32, device=dev)
    return cam_from_params(to_tensor(np.array(eye, np.float32))[None], one(yaw), one(pitch), one(f), one(roll))


def _pm(room, c, g):
    Dc, Dg = render_depth(room, c), render_depth(room, g)
    return pair_metrics(c, Dc, g, Dg)


def stage_validate():
    seed_all(CFG["seed"])
    res = []

    def rec(name, ok, info):
        st = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        res.append(dict(test=name, status=st, info=info))
        print(f"[{st}] {name}: {info}")

    room, g = _room(), _tcam()
    m = _pm(room, g, g)
    rec("c = g  =>  NSO_min >= 0.999, DCRE <= 0.001", m["nso_min"][0] >= .999 and m["dcre_gc"][0] <= .001,
        f"nso_min={m['nso_min'][0]:.4f} dcre={m['dcre_gc'][0]:.5f}")
    Dg = render_depth(room, g)
    u, v, _ = to_cam_pixels(g, unproject(g, Dg), DEPTH_RES)
    gu, gv = _grid(DEPTH_RES)
    va = (Dg.flatten(1) > 0)[0]
    r = float(torch.sqrt((u[0] - gu) ** 2 + (v[0] - gv) ** 2)[va].max())
    rec("backproject GT depth and project into itself: residual < 0.1 px", r < .1, f"max residual={r:.5f} px")
    m = _pm(room, _tcam(roll=math.pi / 2), g)
    rec("roll 90 deg  =>  NSO_min ~ 1 but DCRE high", m["nso_min"][0] >= .9 and m["dcre_gc"][0] > .1,
        f"nso_min={m['nso_min'][0]:.3f} dcre={m['dcre_gc'][0]:.3f}")
    m = _pm(room, _tcam(f=IMG), g)
    rec("zoom-in x2  =>  NSO(c->g)=1, NSO(g->c) small", m["nso_ab"][0] >= .95 and .15 <= m["nso_ba"][0] <= .35,
        f"nso_ab={m['nso_ab'][0]:.3f} nso_ba={m['nso_ba'][0]:.3f}")
    ys = [0, 10, 20, 30, 45, 60, 80, 95, 110, 130]
    nso = [_pm(room, _tcam(yaw=math.pi / 2 + y * D2R), g)["nso_min"][0] for y in ys]
    rec("yaw sweep: NSO monotonically decreasing, ~0 beyond the FOV",
        all(a >= b - 1e-3 for a, b in zip(nso, nso[1:])) and nso[-1] < .02, " ".join(f"{y}:{n:.2f}" for y, n in zip(ys, nso)))

    names = None
    try:
        names, lrs = loss_setup()
    except FileNotFoundError:
        pass
    seeds = [s for s in TEST_SCENES if pairs_path(s).exists()][:3]
    if seeds:
        # --- NSO vs sim_dino on the exp1 cameras
        rhos = []
        for seed in seeds:
            geom, P = get_geom(seed), load_pairs(seed)
            d = torch.load(cache_dir() / f"scene_{seed:03d}.pt", weights_only=False)
            cams, gt = to_dev(d["cams"]), to_dev(d["gt"])
            n = n_cams(cams)
            mm = pair_metrics(cams, render_depth(geom["mesh"], cams), expand_cam(gt, n),
                              render_depth(geom["mesh"], gt).expand(n, -1, -1))
            sim = pd.read_csv(cache_dir() / f"scene_{seed:03d}.csv")["sim_dino"].values[:n]
            rhos.append(stats.spearmanr(mm["nso_min"], sim)[0])
        rec("NSO_min vs sim_dino (exp1 cameras): positive correlation", np.nanmean(rhos) > 0,
            "spearman per scene: " + ", ".join(f"{r:.2f}" for r in rhos))
        # --- TAU sensitivity of the loss ranking (final step)
        if names and all(opt_path(s).exists() for s in seeds):
            tab = {t: {L: [] for L in names} for t in (.01, .03, .05)}
            for seed in seeds:
                P, O, geom = load_pairs(seed), load_opt(seed), get_geom(seed)
                cam0, gt_all, meta = scene_batch(P)
                sel = torch.as_tensor(np.nonzero(meta["rank"] < N_EVAL_PER_GT)[0], device=dev)
                f0, roll = cam0["K"][sel, 0, 0], cam_roll(idx_cams(gt_all, sel))
                gts = to_dev(P["gts"])
                Dgt = render_depth(geom["mesh"], gts)
                gi = torch.as_tensor(meta["gt_idx"], device=dev)[sel]
                for L in names:
                    cams = cams_from_snaps(torch.nan_to_num(O["snaps"][L][-1].to(dev)[sel]), f0, roll)
                    D = render_depth(geom["mesh"], cams)
                    for t in tab:
                        tab[t][L].append(pair_metrics(cams, D, idx_cams(gts, gi), Dgt[gi], tau=t)["nso_min"].mean())
            mean = {t: [np.mean(tab[t][L]) for L in names] for t in tab}
            r1, r2 = stats.spearmanr(mean[.01], mean[.03])[0], stats.spearmanr(mean[.03], mean[.05])[0]
            rec("TAU in {1%,3%,5%}: Spearman of the loss ranking >= 0.95", min(r1, r2) >= .95,
                f"rho(1%,3%)={r1:.2f} rho(3%,5%)={r2:.2f} (final NSO_min means, {len(names)} losses)")
        # --- geometry-only scene == textured scene
        seed = seeds[0]
        gm, tx = get_geom(seed), make_scene(seed, textured=True)
        d = torch.load(cache_dir() / f"scene_{seed:03d}.pt", weights_only=False)
        cams = idx_cams(to_dev(d["cams"]), slice(0, 5))
        Da, Db = render_depth(gm["mesh"], cams), render_depth(geom_of_mesh(tx["mesh"]), cams)
        same = (abs(gm["unit"] - tx["unit"]) < 1e-6 and np.allclose(gm["cands"], tx["cands"], atol=1e-5)
                and torch.allclose(gm["pts"], tx["pts"], atol=1e-4) and float((Da - Db).abs().max()) < 1e-3 * float(Da.max()))
        rec("geometry-only scene = textured scene (unit, cands, points, depth)", same,
            f"scene {seed}, max depth diff={float((Da - Db).abs().max()):.2e}")
        make_scene.cache_clear()
    else:
        rec("data checks (NSO vs sim_dino, TAU sensitivity, geometry-only = textured)", None,
            "no pairs files yet: run --stage pairs (and opt), then run --stage validate again")
    cnt = exp_dir("exp8") / "scenario_counts.csv"
    if cnt.exists():
        c = pd.read_csv(cnt)
        print(c.groupby("scenario").agg(scenes_used=("used", "sum"), mean_cams=("n", "mean")).to_string())
    pd.DataFrame(res).to_csv(exp_dir("exp8") / "validate.csv", index=False)
    if any(r["status"] == "FAIL" for r in res):
        raise SystemExit("validation failed: do not trust any result before this is fixed")


# ======================================================================================
# CLI
# ======================================================================================
STAGES = dict(validate=stage_validate, pairs=stage_pairs, opt=stage_opt, metric=stage_metric, analyze=stage_analyze,
              gifs=stage_gifs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    ap.add_argument("--out", default=None, help="results directory (default: ./results or $FOCUS_RESULTS)")
    args = ap.parse_args()
    if args.out:
        set_results_dir(args.out)
    todo = ["validate", "pairs", "opt", "metric", "analyze", "gifs"] if args.stage == "all" else [args.stage]
    for s in todo:
        print(f"===== exp8 stage: {s}")
        STAGES[s]()


if __name__ == "__main__":
    main()