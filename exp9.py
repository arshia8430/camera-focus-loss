"""Experiment 9: camera optimisation on user-chosen 3DGS scenes (PLY) and user-chosen (GT, source) camera pairs.

Input   a manifest (JSON list) with one entry per scene
            [{"name": "livingroom", "ply": ".../scene.ply", "pairs": ".../pairs.json"}, ...]
        optional per-scene keys: "unit" (scene units per PLY unit, default 0.45 = scene_geometry.UNIT, i.e. the PLY
        is assumed to be in metres like InteriorGS), "max_pairs".
        pairs.json is the file written by the interactive pair selector: a list of
            {"gt": {"c2w": 4x4, "fov_y": rad}, "src": {"c2w": 4x4, "fov_y": rad}, ...}
        (c2w in the OpenCV convention of the PLY frame, i.e. exactly what gsplat renders with).

Method  every source camera is optimised towards its GT camera, independently, with Adam + cosine schedule (same
        optimiser, T_SCALE and learning-rate semantics as optim.optimize) under five losses:
        best Hard, best Soft, best SoftGrid (from the exp8 tuning table if present), P-MSE and SE3-geo.
        Free parameters (--n-params 9, default):
            x, y, z                  camera centre (translation increment, scaled by T_SCALE)
            rot x, rot y, rot z      rotation increment (axis-angle in the camera frame)
            f                        log focal length (fx = fy)
            c_x, c_y                 principal point (pixels, scaled by PP_SCALE)
        --n-params 7 freezes the principal point (identical to optim.optimize / exp5).

Output  results/exp9/<scene>/<scene>_pairNN_srcJ_gtK.gif
            GT + one column per loss: render, the 9 camera parameters written out (value and difference to GT),
            DINO / NSO / DCRE (evaluated every --metric-every steps, default 30; the GIF shows the last value),
            and a live bar chart for every parameter: --bars grad (default) = dLoss/dParameter at the camera shown
            in the frame (the raw gradient Adam receives at that step), --bars update = the step Adam actually
            applied there (theta_next - theta). Signed symlog axis, fixed over the whole trajectory.
        results/exp9/<scene>/<scene>_metrics.png     DINOv2 similarity, NSO and DCRE of every loss over the steps
        results/exp9/exp9_metrics.csv                every number behind the GIFs / plots (incl. all gradients)
        results/exp9/exp9_summary.csv                final-step means per scene and loss

Metrics (identical definitions to experiment 8; depth maps come from the splats instead of the proxy mesh)
        NSO  - normalised surface overlap (surface-area weighted, min of both directions; higher = better)
        DCRE - dense correspondence re-projection error (fraction of the image diagonal; lower = better)
        DINO - cosine similarity of DINOv2 embeddings of the two renders

Usage   python exp9.py --manifest manifest.json --out results
        python exp9.py --ply scene.ply --pairs pairs.json --name livingroom
        python exp9.py --stage analyze          # only redo the plots / summary from exp9_metrics.csv
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData
from pytorch3d.transforms import axis_angle_to_matrix
from scipy.spatial.transform import Rotation

from config import CFG, IMG, LOGF_T, ROT_T, T_SCALE, TRANS_FRAC, cache_dir, dev, exp_dir, seed_all, set_results_dir
from losses import LOSSES
from optim import best_lr_table, chosen_losses
from utils import cat_cams, embed, idx_cams, n_cams, pose_errors

# ======================================================================================
# Constants
# ======================================================================================
EXP9_VERSION = "v1"
T_STEPS9 = 300                 # optimisation steps (as in exp8)
SNAP_EVERY = 5                 # a GIF frame / metric evaluation every 5 steps
UNIT_DEFAULT = 0.45            # scene units per PLY unit (= scene_geometry.UNIT): keeps zf / sigma / rho and the
                               # learning rates meaningful (they were tuned in this normalised scale)
ZNEAR = 0.01                   # in scene units, as in sc.py
RENDER_BS = 6                  # cameras per gsplat call (large splat scenes: the SH gather needs ~100 MB per camera; --render-bs)
PP_SCALE = 0.1 * IMG           # principal-point parameter: 1.0 = 10 % of the image width
DEFAULT_LOSSES = {"Hard(zf=1)": 0.05, "Soft(zf=1,s=4)": 0.05, "SoftGrid(zf=1,s=4,r=48)": 0.05,
                  "P-MSE": 0.05, "SE3-geo": 0.05}      # used only when no exp8 tuning table is found
BAR_NAMES = ["x", "y", "z", "rx", "ry", "rz", "f", "cx", "cy"]
PAR_NAMES = ["x", "y", "z", "rot x", "rot y", "rot z", "FOV", "c_x", "c_y"]
PAR_UNITS = ["", "", "", "deg", "deg", "deg", "deg", "px", "px"]
COLORS = ["#08519c", "#4292c6", "#9ecae1", "#404040", "#a6a6a6", "#d95f02", "#1b9e77"]


# ======================================================================================
# 3DGS PLY loading (standard INRIA PLY and SuperSplat / PlayCanvas "compressed.ply")
# ======================================================================================
def _t(a):
    return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


def _finish(means, quats, scales, opac, colors):
    q = torch.nn.functional.normalize(_t(quats), dim=-1)
    return dict(means=_t(means), quats=q, scales=_t(scales), opac=_t(opac), colors=_t(colors),
                sh=int(round(math.sqrt(colors.shape[1]) - 1)))


def _load_standard(ply):
    v = ply["vertex"].data
    names = v.dtype.names
    if "f_dc_0" not in names:
        raise ValueError(f"not a 3DGS PLY (no f_dc_0). Fields: {list(names)[:20]}")
    sh0 = np.stack([v[f"f_dc_{i}"] for i in range(3)], -1)
    rest_names = sorted([n for n in names if n.startswith("f_rest_")], key=lambda n: int(n.split("_")[-1]))
    if rest_names:
        rest = np.stack([v[n] for n in rest_names], -1).reshape(-1, 3, len(rest_names) // 3).transpose(0, 2, 1)
        colors = np.concatenate([sh0[:, None, :], rest], 1)
    else:
        colors = sh0[:, None, :]
    return _finish(np.stack([v["x"], v["y"], v["z"]], -1), np.stack([v[f"rot_{i}"] for i in range(4)], -1),
                   np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], -1)),
                   1 / (1 + np.exp(-np.asarray(v["opacity"], dtype=np.float64))), colors)


def _unpack_111011(u):
    u = u.astype(np.uint32)
    return np.stack([((u >> 21) & 0x7ff) / 2047.0, ((u >> 11) & 0x3ff) / 1023.0, (u & 0x7ff) / 2047.0], -1)


def _unpack_rot(r):
    """(w, x, y, z) from the 2-10-10-10 word: top 2 bits = index of the largest component, the other three follow."""
    r = r.astype(np.uint32)
    part = lambda s: (((r >> s) & 0x3ff) / 1023.0 - 0.5) * math.sqrt(2.0)
    others = np.stack([part(20), part(10), part(0)], -1)
    m = np.sqrt(np.clip(1.0 - (others ** 2).sum(-1), 0.0, None))
    which = r >> 30
    q = np.zeros((len(r), 4))
    for k in range(4):
        sel = which == k
        q[sel, k] = m[sel]
        for j, i in enumerate([i for i in range(4) if i != k]):
            q[sel, i] = others[sel, j]
    return q


def _unpack_sh(b):
    n = (b.astype(np.float64) + 0.5) / 256.0
    n = np.where(b == 0, 0.0, np.where(b == 255, 1.0, n))
    return (n - 0.5) * 8.0


def _load_compressed(ply):
    ch, vd = ply["chunk"].data, ply["vertex"].data
    n = len(vd)
    cid = np.arange(n) // 256
    C = lambda name: np.asarray(ch[name], dtype=np.float64)[cid]
    lerp = lambda lo, hi, t: lo * (1 - t) + hi * t
    mn, mx = (np.stack([C(f"{p}_{a}") for a in "xyz"], -1) for p in ("min", "max"))
    means = lerp(mn, mx, _unpack_111011(vd["packed_position"]))
    smn, smx = (np.stack([C(f"{p}_scale_{a}") for a in "xyz"], -1) for p in ("min", "max"))
    scales = np.exp(lerp(smn, smx, _unpack_111011(vd["packed_scale"])))
    col = vd["packed_color"].astype(np.uint32)
    unit = lambda s: ((col >> s) & 255) / 255.0
    rgbn = np.stack([unit(24), unit(16), unit(8)], -1)
    if all(k in ch.dtype.names for k in ("min_r", "max_r", "min_g", "max_g", "min_b", "max_b")):
        cmn, cmx = (np.stack([C(f"{p}_{c}") for c in "rgb"], -1) for p in ("min", "max"))
        rgb = lerp(cmn, cmx, rgbn)
    else:
        rgb = rgbn
    f_dc = (rgb - 0.5) / 0.28209479177387814
    opac = unit(0)                                               # stored after the sigmoid
    colors = f_dc[:, None, :]
    if "sh" in {e.name for e in ply.elements}:
        sd = ply["sh"].data
        rest_names = sorted([k for k in sd.dtype.names if k.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
        per = len(rest_names) // 3
        if per > 0 and len(sd) >= n:
            sh = _unpack_sh(np.stack([sd[k][:n] for k in rest_names], -1)).reshape(n, 3, per).transpose(0, 2, 1)
            colors = np.concatenate([colors, sh], 1)
    return _finish(means, _unpack_rot(vd["packed_rotation"]), scales, opac, colors)


def load_gaussians(path):
    ply = PlyData.read(str(path))
    if "chunk" in {e.name for e in ply.elements} and "packed_position" in ply["vertex"].data.dtype.names:
        return _load_compressed(ply)
    return _load_standard(ply)


# ======================================================================================
# Rendering (gsplat). Cameras live in the normalised frame (t * unit); the splats stay in their own frame.
# ======================================================================================
@torch.no_grad()
def render(G, cam, unit, res=IMG, depth=False, bs=None):
    """RGB (B,3,res,res) in [0,1] (grey background) and, if `depth`, z-depth (B,res,res) in scene units (0 = no hit)."""
    from gsplat import rasterization
    s = res / IMG
    bs = bs or RENDER_BS
    rgbs, deps = [], []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        Rw = c["R"].transpose(1, 2)
        w2c = torch.eye(4, device=dev).repeat(len(Rw), 1, 1)
        w2c[:, :3, :3] = Rw
        w2c[:, :3, 3] = -(Rw @ (c["t"] / unit)[:, :, None])[:, :, 0]
        K = c["K"].clone()
        K[:, :2, :] *= s
        out, alpha, _ = rasterization(G["means"], G["quats"], G["scales"], G["opac"], G["colors"], w2c, K, res, res,
                                      sh_degree=G["sh"], near_plane=ZNEAR / unit,
                                      render_mode="RGB+ED" if depth else "RGB")
        rgbs.append((out[..., :3] + (1.0 - alpha) * 0.5).clamp(0, 1).permute(0, 3, 1, 2))
        if depth:
            deps.append(out[..., 3] * unit * (alpha[..., 0] > 0.5).float())
    return torch.cat(rgbs), (torch.cat(deps) if depth else None)


# ======================================================================================
# Pairs -> camera dicts {"K", "R" (cam->world), "t" (centre)} in the normalised frame
# ======================================================================================
def _ortho(R):
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _K(f, cx, cy):
    z, o = torch.zeros_like(f), torch.ones_like(f)
    return torch.stack([torch.stack([f, z, cx], -1), torch.stack([z, f, cy], -1), torch.stack([z, z, o], -1)], -2)


def cams_from_poses(poses, unit):
    """poses: list of {"c2w": 4x4, "fov_y": rad}. Square IMG x IMG pixels, fx = fy, principal point in the centre."""
    R = np.stack([_ortho(np.asarray(p["c2w"], np.float64)[:3, :3]) for p in poses])
    t = np.stack([np.asarray(p["c2w"], np.float64)[:3, 3] for p in poses]) * unit
    f = np.array([0.5 * IMG / math.tan(0.5 * float(p["fov_y"])) for p in poses])
    f = _t(f)
    half = torch.full_like(f, IMG / 2)
    return dict(K=_K(f, half, half), R=_t(R), t=_t(t))


# ======================================================================================
# Optimisation with the gradient of every parameter recorded
# ======================================================================================
def optimize9(fn, cam0, gt, lr, n_params=9, steps=T_STEPS9, snap_every=SNAP_EVERY):
    """Adam + cosine schedule, every camera independent (the loss is summed over the batch).

    Returns snapshots every `snap_every` steps (including step 0 and the last step):
        K (nF,B,3,3), R (nF,B,3,3), t (nF,B,3)   camera at that step
        g (nF,B,P)    dLoss/dparameter at that camera, order [x,y,z, rx,ry,rz, f, cx,cy][:P] (the Adam variables)
        u (nF,B,P)    the Adam step applied at that iteration (theta_{it+1} - theta_it; zeros at the last snapshot)
        loss (nF,B)   loss value
    """
    B = n_cams(cam0)
    f0, cx0, cy0 = cam0["K"][:, 0, 0], cam0["K"][:, 0, 2], cam0["K"][:, 1, 2]
    z = lambda *s: torch.zeros(*s, device=dev, requires_grad=True)
    dt, w, lf = z(B, 3), z(B, 3), z(B)
    dc = z(B, 2) if n_params == 9 else None
    params = [dt, w, lf] + ([dc] if dc is not None else [])
    opt = torch.optim.Adam(params, lr=lr, eps=1e-12)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    S = {k: [] for k in ("K", "R", "t", "g", "u", "loss")}
    flat = lambda: torch.cat([p.detach().reshape(B, -1) for p in params], 1).clone()
    for it in range(steps + 1):
        cx = cx0 + (PP_SCALE * dc[:, 0] if dc is not None else 0.0)
        cy = cy0 + (PP_SCALE * dc[:, 1] if dc is not None else 0.0)
        c = dict(K=_K(f0 * torch.exp(lf), cx, cy), R=cam0["R"] @ axis_angle_to_matrix(w), t=cam0["t"] + T_SCALE * dt)
        lv = fn(c, gt, None)
        opt.zero_grad(set_to_none=True)
        lv.sum().backward()
        if it % snap_every == 0:
            for k in ("K", "R", "t"):
                S[k].append(c[k].detach().clone())
            S["g"].append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(B, -1)
                                     for p in params], 1).detach().clone())
            S["loss"].append(lv.detach().clone())
        before = flat() if it % snap_every == 0 else None
        if it == steps:
            if before is not None:
                S["u"].append(torch.zeros_like(S["g"][-1]))
            break
        opt.step()
        sched.step()
        if before is not None:
            S["u"].append(flat() - before)
    S = {k: torch.stack(v) for k, v in S.items()}
    fin = (torch.isfinite(S["K"]).flatten(2).all(-1) & torch.isfinite(S["R"]).flatten(2).all(-1)
           & torch.isfinite(S["t"]).all(-1))                                     # (nF,B): NaN cameras -> start camera
    for k in ("K", "R"):
        S[k] = torch.where(fin[..., None, None], S[k], S[k][:1].expand_as(S[k]))
    S["t"] = torch.where(fin[..., None], S["t"], S["t"][:1].expand_as(S["t"]))
    for k in ("g", "u"):
        S[k] = torch.nan_to_num(S[k], nan=0.0, posinf=0.0, neginf=0.0)
    S["loss"] = torch.nan_to_num(S["loss"], nan=0.0, posinf=0.0, neginf=0.0)
    return S


def cam_numbers(cam, unit, n_params):
    """(n, P) table of the camera parameters in readable units: centre (PLY units), Euler xyz (deg), FOV (deg), c_x, c_y."""
    K = cam["K"].detach().cpu().numpy()
    eul = Rotation.from_matrix(cam["R"].detach().cpu().numpy()).as_euler("xyz", degrees=True)
    fov = np.degrees(2 * np.arctan(IMG / (2 * K[:, 0, 0])))
    cols = [*(cam["t"].detach().cpu().numpy() / unit).T, *eul.T, fov]
    if n_params == 9:
        cols += [K[:, 0, 2], K[:, 1, 2]]
    return np.stack(cols, 1)


# ======================================================================================
# GIF frames
# ======================================================================================
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_bars(d, x0, y0, w, h, g, gmax, names, fsmall):
    """Signed bar chart of the gradient; axis = sign(g) * log10(1 + |g| / eps), eps = 1e-3 * gmax (fixed per loss/pair)."""
    n = len(g)
    bw = w / n
    mid = y0 + h / 2
    d.rectangle([x0, y0, x0 + w, y0 + h], outline=(200, 200, 200))
    d.line([x0, mid, x0 + w, mid], fill=(120, 120, 120))
    eps = max(gmax * 1e-3, 1e-30)
    vmax = math.log10(1 + gmax / eps)
    for i, v in enumerate(g):
        s = math.copysign(math.log10(1 + abs(v) / eps) / vmax, v) if gmax > 0 else 0.0
        hh = s * (h / 2 - 3)
        xa, xb = x0 + i * bw + 2, x0 + (i + 1) * bw - 2
        d.rectangle([xa, min(mid, mid - hh), xb, max(mid, mid - hh)], fill=(200, 60, 40) if v >= 0 else (40, 90, 200))
        d.text((xa, y0 + h + 1), names[i], fill="black", font=fsmall)


def wrap_diff(a, b, is_angle):
    d = a - b
    return (d + 180.0) % 360.0 - 180.0 if is_angle else d


def compose_gif(path, head, names, labels, imgs, vals, gt_img, gt_vals, met, ok, G, steps, n_params, scale=1.0,
                bar_kind="grad", metric_every=30):
    """imgs (L,nF,H,W,3) uint8; vals (L,nF,P); gt_vals (P,); met dict of (L,nF) arrays; ok (L,nF) bool; G (L,nF,P)."""
    L, nF = imgs.shape[:2]
    P = n_params
    font, fsmall = _font(12), _font(10)
    ROW, HDR = 14, 24
    y_img = HDR
    y_lab = y_img + IMG + 3
    y_met = y_lab + 16
    y_par = y_met + 32
    y_bar = y_par + P * ROW + 8
    BAR_H = 100
    H = y_bar + BAR_H + 34
    W = IMG * (1 + L)
    gmax = np.abs(G).max(axis=(1, 2)) if G.size else np.zeros(L)
    is_ang = [3 <= i <= 5 for i in range(P)]
    frames = []
    for k in range(nF):
        cv = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(cv)
        d.text((6, 4), f"{head} | step {min(k * SNAP_EVERY, steps):3d}/{steps}", fill="black", font=font)
        # --- GT column
        cv.paste(Image.fromarray(gt_img), (0, y_img))
        d.text((4, y_lab), "GT camera", fill="black", font=font)
        for p in range(P):
            u = PAR_UNITS[p]
            d.text((4, y_par + p * ROW), f"{PAR_NAMES[p]:<6}{gt_vals[p]:9.2f} {u}", fill="black", font=fsmall)
        d.text((4, y_bar + 4), "bars = dLoss/dparam" if bar_kind == "grad" else "bars = Adam step applied", fill=(90, 90, 90), font=fsmall)
        d.text((4, y_bar + 18), "red: +  blue: -", fill=(90, 90, 90), font=fsmall)
        d.text((4, y_bar + 32), "symlog, fixed axis", fill=(90, 90, 90), font=fsmall)
        d.text((4, y_bar + 46), "per loss", fill=(90, 90, 90), font=fsmall)
        d.text((4, y_bar + 60), f"DINO/NSO/DCRE every {metric_every} steps", fill=(90, 90, 90), font=fsmall)
        for li in range(L):
            x0 = (li + 1) * IMG
            cv.paste(Image.fromarray(imgs[li, k]), (x0, y_img))
            d.rectangle([x0, y_img, x0 + IMG - 1, y_img + IMG - 1], outline=(0, 170, 0) if ok[li, k] else (200, 0, 0), width=3)
            d.text((x0 + 4, y_lab), labels[li][:34], fill="black", font=fsmall)
            d.text((x0 + 4, y_met), f"DINO {met['dino'][li, k]:.3f}  NSO {met['nso'][li, k]:.3f}", fill="black", font=font)
            d.text((x0 + 4, y_met + 15), f"DCRE {met['dcre'][li, k]:.3f}  rot {met['rot'][li, k]:.1f}deg", fill="black", font=font)
            for p in range(P):
                dv = wrap_diff(vals[li, k, p], gt_vals[p], is_ang[p])
                d.text((x0 + 4, y_par + p * ROW), f"{PAR_NAMES[p]:<6}{vals[li, k, p]:9.2f}  d{dv:+8.2f}", fill="black", font=fsmall)
            draw_bars(d, x0 + 4, y_bar, IMG - 8, BAR_H, G[li, k], gmax[li], BAR_NAMES[:P], fsmall)
            d.text((x0 + 4, y_bar + BAR_H + 14), f"max|g| now {np.abs(G[li, k]).max():.1e}  (axis {gmax[li]:.1e})",
                   fill=(90, 90, 90), font=fsmall)
        frames.append(cv)
    frames += [frames[-1]] * 12                                                    # hold the last frame
    if scale != 1.0:
        sz = (int(W * scale), int(H * scale))
        frames = [f.resize(sz, Image.LANCZOS) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=70, loop=0)


# ======================================================================================
# Loss selection
# ======================================================================================
def select_losses(args):
    if args.losses:
        names = [s for s in args.losses.split(";") if s]
        lrs = {n: float(args.lr or 0.05) for n in names}
    else:
        p = Path(args.tuning) if args.tuning else cache_dir() / "exp8_tuning.csv"
        if p.exists():
            best = best_lr_table(pd.read_csv(p))
            names = chosen_losses(best)[:3] + ["P-MSE", "SE3-geo"]
            lrs = {n: float(best.loc[n, "lr"]) for n in names}
            print(f"losses / learning rates from {p}")
        else:
            names, lrs = list(DEFAULT_LOSSES), dict(DEFAULT_LOSSES)
            print(f"WARNING: {p} not found -> default hyper-parameters and lr=0.05 for every loss "
                  f"(run `python exp8.py --stage tune` for tuned values, or pass --losses / --lr)")
        if args.lr:
            lrs = {n: float(args.lr) for n in names}
    for n in names:
        if n not in LOSSES:
            raise KeyError(f"unknown loss {n!r}; available e.g. {list(LOSSES)[:6]} ...")
    return names, lrs


def load_manifest(args):
    if args.manifest:
        items = json.load(open(args.manifest))
    else:
        assert args.ply and args.pairs, "give --manifest or --ply and --pairs"
        items = [dict(name=args.name or Path(args.ply).stem, ply=args.ply, pairs=args.pairs)]
    base = Path(args.manifest).parent if args.manifest else Path(".")
    for it in items:
        for k in ("ply", "pairs"):
            if not Path(it[k]).is_absolute() and not Path(it[k]).exists():
                it[k] = str(base / it[k])
    return items


# ======================================================================================
# Stage run
# ======================================================================================
def run(args):
    from exp8 import DEPTH_RES, label, pair_metrics            # same NSO / DCRE code as experiment 8
    seed_all(CFG["seed"])
    out = exp_dir("exp9")
    names, lrs = select_losses(args)
    labels = [label(n, lrs[n], ascii_=True) for n in names]
    P = args.n_params
    json.dump(dict(version=EXP9_VERSION, losses=names, lr=lrs, steps=args.steps, n_params=P, T_SCALE=T_SCALE,
                   PP_SCALE=PP_SCALE, unit=args.unit, snap_every=SNAP_EVERY,
                   thresholds=dict(rot_deg=ROT_T, trans_frac=TRANS_FRAC, logf=LOGF_T)),
              open(out / "meta.json", "w"), indent=1)
    rows = []
    for sc in load_manifest(args):
        name, unit = sc["name"], float(sc.get("unit", args.unit))
        sdir = out / name
        sdir.mkdir(exist_ok=True)
        pairs = json.load(open(sc["pairs"]))
        if sc.get("max_pairs") or args.max_pairs:
            pairs = pairs[:int(sc.get("max_pairs") or args.max_pairs)]
        t0 = time.time()
        G = load_gaussians(sc["ply"])
        cam0 = cams_from_poses([p["src"] for p in pairs], unit)
        gt = cams_from_poses([p["gt"] for p in pairs], unit)
        B = n_cams(cam0)
        _, Dgt = render(G, gt, unit, res=DEPTH_RES, depth=True)
        dm = torch.where(Dgt > 0, Dgt, torch.full_like(Dgt, float("nan"))).flatten(1).nanmedian(1).values
        dm = torch.where(torch.isfinite(dm), dm, torch.ones_like(dm))
        thr = TRANS_FRAC * dm
        print(f"[{name}] {len(G['means'])} gaussians (SH {G['sh']}) | {B} pairs | unit {unit} | median GT depth "
              f"{float(dm.median()):.2f} scene units = {float(dm.median()) / unit:.2f} PLY units")
        snaps = {}
        for L in names:
            snaps[L] = optimize9(LOSSES[L][0], cam0, gt, lrs[L], P, args.steps, SNAP_EVERY)
            print(f"[{name}] optimised {L}")
        nF = snaps[names[0]]["t"].shape[0]
        steps_axis = np.minimum(np.arange(nF) * SNAP_EVERY, args.steps)
        for b in range(B):
            gt1 = idx_cams(gt, [b])
            cams = cat_cams([{k: snaps[L][k][:, b] for k in ("K", "R", "t")} for L in names])
            n = n_cams(cams)
            gtn = {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in gt1.items()}
            Ln = len(names)
            sel = [k for k in range(nF) if (k * SNAP_EVERY) % args.metric_every == 0 or k == nF - 1]
            eidx = torch.as_tensor([li * nF + k for li in range(Ln) for k in sel], device=dev)    # frames with metrics
            ce, ne = idx_cams(cams, eidx), len(eidx)
            gte = {k: v.expand(ne, *v.shape[1:]).contiguous() for k, v in gt1.items()}
            rgb, _ = render(G, cams, unit)                                   # every frame (needed for the GIF)
            gt_rgb, _ = render(G, gt1, unit)
            _, Dc = render(G, ce, unit, res=DEPTH_RES, depth=True)
            m = pair_metrics(ce, Dc, gte, Dgt[b:b + 1].expand(ne, -1, -1))   # NSO / DCRE: only every metric_every steps
            with torch.no_grad():                                            # DINO: only every metric_every steps
                dino = (embed(rgb[eidx], "dino") * embed(gt_rgb, "dino")).sum(-1).cpu().numpy()
            e = pose_errors(cams, gtn)                                       # pose errors are cheap: every frame
            sh = (Ln, nF)
            ok = ((e["rot_deg"] < ROT_T) & (e["trans"] < thr[b]) & (e["logf"] < LOGF_T)).cpu().numpy().reshape(sh)

            def spread(v):                                                   # evaluated frames -> (L,nF), NaN elsewhere
                o = np.full(sh, np.nan)
                o[:, sel] = np.asarray(v).reshape(Ln, len(sel))
                return o

            def hold(a):                                                     # GIF: keep showing the last evaluated value
                a = a.copy()
                for k in range(1, nF):
                    a[:, k] = np.where(np.isnan(a[:, k]), a[:, k - 1], a[:, k])
                return a

            raw = dict(dino=spread(dino), nso=spread(m["nsoA_min"]), dcre=spread(m["dcre_sym"]))
            met = {k: hold(v) for k, v in raw.items()}
            met.update(rot=e["rot_deg"].cpu().numpy().reshape(sh), tr=e["trans"].cpu().numpy().reshape(sh),
                       lf=e["logf"].cpu().numpy().reshape(sh))
            vals = cam_numbers(cams, unit, P).reshape(Ln, nF, P)
            gt_vals = cam_numbers(gt1, unit, P)[0]
            g_arr = np.stack([snaps[L]["g"][:, b].cpu().numpy() for L in names])             # (L,nF,P) dLoss/dparam
            u_arr = np.stack([snaps[L]["u"][:, b].cpu().numpy() for L in names])             # (L,nF,P) applied Adam step
            bars = g_arr if args.bars == "grad" else u_arr
            loss_arr = np.stack([snaps[L]["loss"][:, b].cpu().numpy() for L in names])
            imgs = (rgb.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8).reshape(Ln, nF, IMG, IMG, 3)
            gt_u8 = (gt_rgb[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            gi, si = pairs[b].get("gt_idx", b), pairs[b].get("src_idx", b)
            head = f"{name} | pair {b}: src#{si} -> GT#{gi}"
            gif = sdir / f"{name}_pair{b:02d}_src{si}_gt{gi}.gif"
            compose_gif(gif, head, names, labels, imgs, vals, gt_u8, gt_vals, met, ok, bars, args.steps, P,
                        args.gif_scale, args.bars, args.metric_every)
            for li, L in enumerate(names):
                for k in range(nF):
                    r = dict(scene=name, pair=b, gt_idx=gi, src_idx=si, loss=L, step=int(steps_axis[k]),
                             dino=raw["dino"][li, k], nso=raw["nso"][li, k], dcre=raw["dcre"][li, k],     # NaN = not evaluated
                             rot_deg=met["rot"][li, k], trans=met["tr"][li, k], logf=met["lf"][li, k],
                             ok=bool(ok[li, k]), loss_value=loss_arr[li, k])
                    r.update({f"g_{BAR_NAMES[p]}": g_arr[li, k, p] for p in range(P)})
                    r.update({f"u_{BAR_NAMES[p]}": u_arr[li, k, p] for p in range(P)})
                    r.update({f"v_{BAR_NAMES[p]}": vals[li, k, p] for p in range(P)})
                    rows.append(r)
            del rgb, Dc, imgs
            torch.cuda.empty_cache()
            print(f"[{name}] gif {b + 1}/{B}: {gif.name}", end="\r")
        pd.DataFrame(rows).to_csv(out / "exp9_metrics.csv", index=False)               # saved after every scene
        print(f"\n[{name}] done in {time.time() - t0:.0f}s")
        del G, snaps
        torch.cuda.empty_cache()


# ======================================================================================
# Stage analyze: per-scene curves + summary table
# ======================================================================================
def analyze(args):
    out = exp_dir("exp9")
    df = pd.read_csv(out / "exp9_metrics.csv")
    meta = json.load(open(out / "meta.json"))
    names = meta["losses"]
    cols = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
    panels = [("dino", "DINOv2 similarity (higher = better)"), ("nso", "NSO (higher = better)"),
              ("dcre", "DCRE (lower = better)")]
    for scene, d in df.groupby("scene"):
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
        for a, (c, ttl) in zip(ax, panels):
            for L in names:
                dl = d[(d.loss == L)].dropna(subset=[c])
                piv = dl.pivot_table(index="step", columns="pair", values=c)
                a.plot(piv.index, piv.values, color=cols[L], alpha=.15, lw=.8)
                a.plot(piv.index, piv.mean(1), color=cols[L], lw=2.2, label=L)
            a.set_title(ttl, fontsize=10)
            a.set_xlabel("optimisation step")
            a.grid(alpha=.3)
        ax[0].legend(fontsize=7, loc="lower right")
        fig.suptitle(f"{scene}: {d.pair.nunique()} pairs (thin = single pair, thick = mean over pairs)")
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(out / scene / f"{scene}_metrics.png", dpi=140)
        plt.close(fig)
    last = df[df.step == df.step.max()]
    summ = last.groupby(["scene", "loss"])[["dino", "nso", "dcre", "rot_deg", "trans", "logf", "ok"]].mean().reset_index()
    summ.to_csv(out / "exp9_summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(summ.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["run", "analyze", "all"], default="all")
    ap.add_argument("--out", default=None, help="results directory (default ./results or $FOCUS_RESULTS)")
    ap.add_argument("--manifest", default=None, help="JSON list of {name, ply, pairs[, unit, max_pairs]}")
    ap.add_argument("--ply", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--unit", type=float, default=UNIT_DEFAULT, help="scene units per PLY unit (0.45 = metres, InteriorGS)")
    ap.add_argument("--n-params", type=int, choices=[7, 9], default=9, dest="n_params")
    ap.add_argument("--steps", type=int, default=T_STEPS9)
    ap.add_argument("--losses", default=None, help="';'-separated loss names (default: tuned Hard;Soft;SoftGrid + P-MSE;SE3-geo)")
    ap.add_argument("--lr", type=float, default=None, help="one learning rate for all losses (overrides the tuning table)")
    ap.add_argument("--tuning", default=None, help="path of exp8_tuning.csv")
    ap.add_argument("--max-pairs", type=int, default=None, dest="max_pairs")
    ap.add_argument("--gif-scale", type=float, default=1.0, dest="gif_scale")
    ap.add_argument("--metric-every", type=int, default=30, dest="metric_every",
                    help="DINO / NSO / DCRE are evaluated every N steps (multiple of 5; the last step is always evaluated)")
    ap.add_argument("--render-bs", type=int, default=RENDER_BS, dest="render_bs",
                    help="cameras per gsplat call; lower it (e.g. 2-4) if CUDA runs out of memory")
    ap.add_argument("--bars", choices=["grad", "update"], default="grad",
                    help="bar charts in the GIF: raw gradient dLoss/dparam (default) or the Adam step actually applied")
    args = ap.parse_args()
    assert args.metric_every % SNAP_EVERY == 0, f"--metric-every must be a multiple of {SNAP_EVERY}"
    globals()["RENDER_BS"] = args.render_bs
    if args.out:
        set_results_dir(args.out)
    if args.stage in ("run", "all"):
        run(args)
    if args.stage in ("analyze", "all"):
        analyze(args)


if __name__ == "__main__":
    main()