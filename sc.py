"""InteriorGS drop-in replacement of the procedural synth_scene.py used by exp8.py.

  * images  : RGB rendered from the real 3D Gaussian Splatting scene with gsplat,
  * geometry: proxy triangle mesh (scene_geometry.py: walls with openings, floor, ceiling, labelled objects) rendered
              with PyTorch3D -> depth maps for NSO / DCRE / validity tests.
Public API identical to the old module: make_scene, render_batch, sample_gt, cam_valid, sample_random_cams,
build_scenario_cams, build_scene_data (+ ZNEAR, NORM_RAD, to_p3d, _depth_ok, _pre_ok).

One seed = one (scene, room) pair taken from <DATA_DIR>/index.json (written by build_index.py); a seed beyond the index
raises (scenes are never re-used through a modulo).
"""
from __future__ import annotations

import functools
import json
import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import trimesh
from plyfile import PlyData
from scipy.spatial import cKDTree
from gsplat import rasterization
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection

import scene_geometry as sg
from config import CFG, IMG, dev
from utils import cat_cams, idx_cams, look_at_R, make_K, n_cams, to_tensor

DATA_DIR: str = str(CFG.get("interiorgs_dir", "data"))
UNIT: float = sg.UNIT
NORM_RAD: float = float(CFG.get("bmvs_rad", 2.0))
assert abs(NORM_RAD - sg.NORM_RAD) < 1e-9, "bmvs_rad of config.py differs from scene_geometry.NORM_RAD: rebuild index.json"
ZNEAR: float = 0.01

CLEARANCE: float = 0.35
EYE_CLEAR: float = 0.20                     # minimum distance of ANY valid camera from a surface [m]
MAX_SHIFT: float = 2.5
MIN_NEAR: float = 0.25                      # [m]
MIN_MED: float = 0.65                       # [m]

_T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)


# ======================================================================================
# Scene loading
# ======================================================================================
@functools.lru_cache(maxsize=1)
def _pairs():
    p = os.path.join(DATA_DIR, "index.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found: run `python build_index.py --data {DATA_DIR}` first")
    return [tuple(x) for x in json.load(open(p))]


@functools.lru_cache(maxsize=1)
def _gaussians(root: str):
    v = PlyData.read(os.path.join(root, "scene.ply"))["vertex"]
    names = v.data.dtype.names
    col = lambda p, n: np.stack([np.asarray(v[f"{p}{i}"]) for i in range(n)], 1)
    dc = _T(col("f_dc_", 3))
    rest = [f"f_rest_{i}" for i in range(len(names)) if f"f_rest_{i}" in names]
    if rest:
        r = _T(np.stack([np.asarray(v[n]) for n in rest], 1))
        r = r.reshape(-1, 3, r.shape[1] // 3).transpose(1, 2)          # (N, K-1, 3): channel-major like the INRIA ply
        colors = torch.cat([dc[:, None], r], 1)
    else:
        colors = dc[:, None]
    return dict(means=_T(np.stack([np.asarray(v[k]) for k in "xyz"], 1)), quats=_T(col("rot_", 4)),
                scales=torch.exp(_T(col("scale_", 3))), opac=torch.sigmoid(_T(np.asarray(v["opacity"]))),
                colors=colors, sh=int(round(math.sqrt(colors.shape[1]) - 1)))


@functools.lru_cache(maxsize=2)
def _make_scene(seed: int) -> Dict:
    pairs = _pairs()
    if seed >= len(pairs):
        raise RuntimeError(f"seed {seed} >= number of usable (scene, room) pairs = {len(pairs)}; download more scenes "
                           f"and rerun build_index.py")
    scene_id, room = pairs[seed]
    root = os.path.join(DATA_DIR, scene_id)
    g = sg.prepare(root, int(room))
    mesh = Meshes([torch.from_numpy(g["V"]).to(dev)], [torch.from_numpy(g["F"]).long().to(dev)])
    mesh._ctx = dict(root=root, c_y=_T(g["c_y"]), unit=UNIT)             # used by render_batch (lazy 3DGS loading)
    return dict(mesh=mesh, tm=trimesh.Trimesh(g["V"], g["F"], process=False), center=torch.zeros(3, device=dev),
                rad=float(NORM_RAD), pts=_T(g["pts"]), unit=float(UNIT), cands=g["cands"], focus=g["focus"],
                focus_box=g["focus_box"], aabbs=g["aabbs"], floor_y=g["floor_y"],
                geo=dict(walk=g["walk"], H=g["H"], c_y=g["c_y"], unit=UNIT),
                spec=dict(seed=int(seed), scene=scene_id, room=int(room), focus_label=g["focus_label"]),
                tree=cKDTree(g["tree_pts"]))


def make_scene(seed: int, textured: bool = True) -> Dict:
    """`textured` is kept for API compatibility (images always come from the 3DGS)."""
    return _make_scene(int(seed))


make_scene.cache_clear = _make_scene.cache_clear


# ======================================================================================
# Renderers
# ======================================================================================
_rasterizer = MeshRasterizer(raster_settings=RasterizationSettings(image_size=IMG, blur_radius=0.0, faces_per_pixel=1))


def to_p3d(cam: Dict[str, torch.Tensor]):
    """Convert camera dict {K, R (cam->world), t (eye)} to PyTorch3D perspective cameras."""
    Rwc = cam["R"].transpose(1, 2)
    tvec = -(Rwc @ cam["t"][:, :, None])[:, :, 0]
    size = torch.tensor([[IMG, IMG]], dtype=torch.float32, device=dev).expand(n_cams(cam), 2)
    cams = cameras_from_opencv_projection(Rwc, tvec, cam["K"], size)
    cams.znear = torch.full((n_cams(cam),), ZNEAR, dtype=torch.float32, device=dev)
    return cams


@torch.no_grad()
def render_batch(mesh: Meshes, cam: Dict[str, torch.Tensor], bs: int = int(CFG.get("render_bs", 8))):
    """RGB (B,3,H,W) in [0,1] rendered from the 3DGS + coverage mask (B,H,W) float.
    Cameras live in the normalised y-up frame of the proxy mesh and are mapped back to the original frame here."""
    ctx = getattr(mesh, "_ctx", None)
    if ctx is None:
        raise ValueError("render_batch needs the mesh returned by make_scene (an extended / copied mesh has no 3DGS link)")
    g, RCt = _gaussians(ctx["root"]), _T(sg.RC)
    rgb_all, m_all = [], []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        R_o = RCt.T @ c["R"]                                              # cam -> world, original frame
        t_o = (c["t"] / ctx["unit"] + ctx["c_y"]) @ RCt                   # eye in metres, original frame
        Rw = R_o.transpose(1, 2)
        w2c = torch.eye(4, device=dev).repeat(len(Rw), 1, 1)
        w2c[:, :3, :3] = Rw
        w2c[:, :3, 3] = -(Rw @ t_o[:, :, None])[:, :, 0]
        img, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opac"], g["colors"], w2c, c["K"], IMG, IMG,
                                      sh_degree=g["sh"], near_plane=ZNEAR / ctx["unit"])
        rgb_all.append((img + (1.0 - alpha) * 0.5).clamp(0.0, 1.0).permute(0, 3, 1, 2))   # grey background as before
        m_all.append((alpha[..., 0] > 0.5).float())
    return torch.cat(rgb_all), torch.cat(m_all)


def _safe_bs(mesh: Meshes, bs: int, budget: float = 3e9, overhead: int = 4) -> int:
    per = mesh.verts_packed().numel() * 4 + mesh.faces_packed().numel() * 8
    return int(max(1, min(bs, budget // max(1, overhead * per))))


@torch.no_grad()
def _depth_ok(mesh: Meshes, cam: Dict[str, torch.Tensor], unit: float, bs: int = 32) -> torch.Tensor:
    """Sufficient hits, not too many near-plane hits, reasonable median depth (proxy-mesh depth)."""
    geom = Meshes([mesh.verts_packed()], [mesh.faces_packed()])
    bs = _safe_bs(geom, bs)
    res = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        z = _rasterizer(geom.extend(n_cams(c)), cameras=to_p3d(c)).zbuf[..., 0]
        hit = z > 0
        zi = torch.where(hit, z, torch.full_like(z, 1e9))
        near = (zi < MIN_NEAR * unit).float().mean((1, 2))
        med = zi.flatten(1).median(1).values
        res.append((hit.float().mean((1, 2)) >= 0.85) & (near <= 0.05) & (med >= MIN_MED * unit))
    return torch.cat(res, dim=0)


def _pre_ok(cam: Dict[str, torch.Tensor], sc: Dict) -> torch.Tensor:
    return _depth_ok(sc["mesh"], cam, sc["unit"])


# ======================================================================================
# Camera sampling & deterministic scenario generators (unchanged logic)
# ======================================================================================
def _dir_from_angles(yaw: float, pitch: float) -> np.ndarray:
    cp = math.cos(pitch)
    return np.array([cp * math.cos(yaw), math.sin(pitch), cp * math.sin(yaw)], dtype=np.float64)


def _angles_from_vec(v: np.ndarray) -> Tuple[float, float]:
    n = max(float(np.linalg.norm(v)), 1e-8)
    u = v / n
    return math.atan2(float(u[2]), float(u[0])), math.asin(float(np.clip(u[1], -1.0, 1.0)))


def _focus_visible(eye: np.ndarray, sc: Dict) -> bool:
    """Line of sight eye -> focus object: the first hit must lie inside (a slightly enlarged) box of the focus object."""
    f = sc["focus"].astype(np.float64)
    d = f - eye
    L = float(np.linalg.norm(d))
    loc, _, _ = sc["tm"].ray.intersects_location(eye[None].astype(np.float64), (d / L)[None], multiple_hits=False)
    if len(loc) == 0:
        return True
    lo, hi = sc["focus_box"][0] - 0.05 * sc["unit"], sc["focus_box"][1] + 0.05 * sc["unit"]
    h = loc[0]
    return bool(np.linalg.norm(h - eye) >= L - 1e-6 or ((h >= lo) & (h <= hi)).all())


def sample_gt(rng: np.random.Generator, sc: Dict) -> Dict[str, torch.Tensor]:
    """Valid interior GT camera looking at the focus object, with a clear line of sight to it (raises instead of silently
    falling back to an unvalidated camera)."""
    cands, focus = sc["cands"], sc["focus"]
    for _ in range(800):
        eye = cands[int(rng.integers(len(cands)))]
        if not _focus_visible(eye, sc):
            continue
        tgt = focus + rng.normal(0.0, 0.12 * sc["unit"], size=3)
        yaw, pitch = _angles_from_vec(tgt - eye)
        pitch = float(np.clip(pitch + rng.normal(0.0, math.radians(4.0)), -0.45, 0.45))
        tgt = eye + _dir_from_angles(yaw, pitch)
        fov = math.radians(float(rng.uniform(58.0, 76.0)))
        roll = float(rng.normal(0.0, math.radians(2.0)))
        f = 0.5 * IMG / math.tan(0.5 * fov)
        cam = dict(K=make_K(to_tensor([f])), R=look_at_R(to_tensor(eye)[None], to_tensor(tgt)[None], to_tensor([roll])),
                   t=to_tensor(eye)[None])
        if bool(cam_valid(cam, sc)[0]):
            return cam
    raise RuntimeError(f"no valid GT camera for scene {sc['spec']}")


@torch.no_grad()
def cam_valid(cam: Dict[str, torch.Tensor], sc: Dict, clear: float = EYE_CLEAR) -> torch.Tensor:
    """(B,) bool: depth statistics OK AND eye >= `clear` metres from every surface AND not inside a labelled object AND
    above a room polygon (not outside the building / in the ceiling void)."""
    ok = _pre_ok(cam, sc)
    eye = cam["t"].detach().cpu().numpy().astype(np.float64)
    far = sc["tree"].query(eye)[0] >= clear * sc["unit"]
    ab = sc["aabbs"]
    inside = (((eye[:, None] > ab[None, :, 0]) & (eye[:, None] < ab[None, :, 1])).all(-1).any(1)
              if len(ab) else np.zeros(len(eye), bool))
    walk = sg.inside_walkable(sc["geo"], eye)
    return ok & torch.as_tensor(far & ~inside & walk, device=ok.device)


def sample_random_cams(rng: np.random.Generator, n: int, gt: Dict[str, torch.Tensor], sc: Dict):
    """Sample `n` perturbed cameras with perturbation scale s ~ U(0,1)."""
    f0 = float(gt["K"][0, 0, 0])
    s = rng.uniform(0.0, 1.0, size=n)
    cands, unit = sc["cands"], float(sc["unit"])
    eye0 = gt["t"][0].cpu().numpy()
    fwd = gt["R"][0, :, 2].cpu().numpy()
    yaw0, pitch0 = _angles_from_vec(fwd)
    dxz = np.linalg.norm(cands[:, [0, 2]] - eye0[[0, 2]], axis=1)
    eyes, tgts, rolls, fs = [], [], [], []
    for i in range(n):
        pool = np.nonzero(dxz <= max(float(s[i]) * MAX_SHIFT, 0.25) * unit)[0]
        j = int(rng.choice(pool)) if len(pool) > 0 else int(np.argmin(dxz))
        eye = cands[j]
        yaw = yaw0 + float(rng.uniform(-0.8 * math.pi, 0.8 * math.pi)) * float(s[i])
        pitch = float(np.clip(pitch0 + rng.normal(0.0, math.radians(12.0)) * float(s[i]), -0.65, 0.65))
        eyes.append(eye)
        tgts.append(eye + _dir_from_angles(yaw, pitch))
        rolls.append(float(rng.uniform(-0.6 * math.pi, 0.6 * math.pi)) * float(s[i]))
        fs.append(f0 * math.exp(float(rng.uniform(-0.8, 0.8)) * float(s[i]) * math.log(2.0)))
    eye_t = to_tensor(np.asarray(eyes, dtype=np.float32))
    tgt_t = to_tensor(np.asarray(tgts, dtype=np.float32))
    cam = dict(K=make_K(to_tensor(np.asarray(fs, dtype=np.float32))),
               R=look_at_R(eye_t, tgt_t, to_tensor(np.asarray(rolls, dtype=np.float32))), t=eye_t)
    return cam, s


def _gt_roll(gt: Dict[str, torch.Tensor]) -> float:
    eye, fwd = gt["t"][:1], gt["R"][:1, :, 2]
    R0 = look_at_R(eye, eye + fwd, torch.zeros(1, device=eye.device))
    M = R0.transpose(1, 2) @ gt["R"][:1]
    return float(torch.atan2(M[0, 1, 0], M[0, 0, 0]))


def build_scenario_cams(scenario: str, gt: Dict[str, torch.Tensor], sc: Dict, n_cams_: int = 10,
                        seed: int = 0) -> Dict[str, np.ndarray]:
    """`n_cams_` PROPOSAL cameras of scenario S0..S5 around the GT camera (validity and the scenario criteria are checked
    on rendered depth maps in exp8.py). Returns eye (N,3), yaw, pitch, f, lf, roll, zref (scene units)."""
    rng = np.random.default_rng(int(seed))
    unit, cands = float(sc["unit"]), sc["cands"]
    eye0 = gt["t"][0].cpu().numpy().astype(np.float64)
    R0 = gt["R"][0].cpu().numpy().astype(np.float64)
    fwd0, right0 = R0[:, 2], R0[:, 0]
    fwd_h = np.array([fwd0[0], 0.0, fwd0[2]])
    fwd_h /= max(np.linalg.norm(fwd_h), 1e-8)
    f0 = float(gt["K"][0, 0, 0])
    fov0 = 2.0 * math.atan(0.5 * IMG / f0)
    yaw0, pitch0 = _angles_from_vec(fwd0)
    focus = sc["focus"].astype(np.float64)
    zref = max(float(np.linalg.norm(focus - eye0)), 0.8 * unit)
    roll_gt = _gt_roll(gt)

    def snap(p):
        return cands[int(np.argmin(np.linalg.norm(cands - p.astype(np.float32), axis=1)))].astype(np.float64)

    eyes = np.zeros((n_cams_, 3)); yaws = np.zeros(n_cams_); pitches = np.zeros(n_cams_)
    lfs = np.zeros(n_cams_); rolls = np.zeros(n_cams_)
    for i in range(n_cams_):
        al = float(np.clip((i + rng.uniform(0.0, 1.0)) / n_cams_, 0.0, 1.0))
        sgn = -1.0 if rng.random() < 0.5 else 1.0
        rn = math.radians(1.0 if scenario == "S0" else 3.0)
        if scenario == "S0":
            eyes[i] = eye0 + rng.normal(0.0, 0.025 * unit, 3)
            yaws[i] = yaw0 + rng.uniform(-2, 2) * math.pi / 180
            pitches[i] = pitch0 + rng.uniform(-2, 2) * math.pi / 180
            lfs[i] = rng.uniform(-0.02, 0.02)
        elif scenario == "S1":
            p_fix = eye0 + zref * fwd0
            eyes[i] = snap(eye0 + sgn * (0.20 + 0.50 * al) * zref * right0 + rng.normal(0, 0.04 * unit, 3))
            yaws[i], pitches[i] = _angles_from_vec(p_fix - eyes[i])
            lfs[i] = rng.uniform(-0.04, 0.04)
        elif scenario == "S2":
            ang = rng.uniform(0, 2 * math.pi)
            tgt = focus + rng.uniform(0.5, 1.5) * 0.25 * unit * np.array([math.cos(ang), 0.0, math.sin(ang)])
            eyes[i] = snap(tgt - rng.uniform(0.7, 1.4) * 0.55 * unit * fwd_h)
            y, p = _angles_from_vec(focus - eyes[i])
            yaws[i] = y + rng.uniform(-4, 4) * math.pi / 180
            pitches[i] = p + rng.uniform(-4, 4) * math.pi / 180
            lfs[i] = 0.0
        elif scenario == "S3":
            back = zref * rng.uniform(1.25, 1.90)
            eyes[i] = snap(focus - back * fwd_h + rng.uniform(-0.3, 0.3) * unit * right0)
            yaws[i], pitches[i] = _angles_from_vec(focus - eyes[i])
            lfs[i] = rng.uniform(-0.04, 0.04)
        elif scenario == "S4a":
            eyes[i], yaws[i], pitches[i] = eye0, yaw0, pitch0
            lfs[i] = sgn * (0.25 + 0.25 * al)
        elif scenario == "S4b":
            m = (2 * al - 1) * 0.35 * zref
            eyes[i], yaws[i], pitches[i] = eye0 + m * fwd0, yaw0, pitch0
            lfs[i] = math.log(max(1.0 - m / zref, 0.35))
        elif scenario == "S4c":
            m = (2 * al - 1) * 0.30 * zref
            eyes[i] = eye0 + m * fwd0 + sgn * rng.uniform(0.10, 0.25) * zref * right0
            yaws[i], pitches[i] = yaw0 + sgn * rng.uniform(2, 6) * math.pi / 180, pitch0
            lfs[i] = math.log(max(1.0 - m / zref, 0.40))
        elif scenario == "S5":
            eyes[i] = eye0
            yaws[i] = yaw0 + sgn * rng.uniform(0.25, 0.85) * fov0
            pitches[i] = pitch0 + rng.uniform(-8, 8) * math.pi / 180
            lfs[i] = 0.0
        else:
            raise ValueError(f"Unknown scenario '{scenario}'")
        pitches[i] = float(np.clip(pitches[i], -0.65, 0.65))
        rolls[i] = roll_gt + rng.normal(0.0, rn)
    return dict(eye=eyes.astype(np.float32), yaw=yaws.astype(np.float32), pitch=pitches.astype(np.float32),
                f=(f0 * np.exp(lfs)).astype(np.float32), lf=lfs.astype(np.float32), roll=rolls.astype(np.float32),
                zref=np.full(n_cams_, zref, np.float32))


def build_scene_data(seed: int, n_cams_: int = 16) -> Dict:
    """Scene + GT camera/image + `n_cams_` perturbed cameras/images."""
    sc = make_scene(seed)
    rng = np.random.default_rng(5000 + int(seed))
    gt = sample_gt(rng, sc)
    img_gt, _ = render_batch(sc["mesh"], gt)
    cams_list, s_list, imgs_list = [], [], []
    have, tries = 0, 0
    while have < n_cams_ and tries < 100:
        tries += 1
        m = max(8, 2 * (n_cams_ - have))
        c, s = sample_random_cams(rng, m, gt, sc)
        ok = cam_valid(c, sc).nonzero()[:, 0]
        if len(ok) == 0:
            continue
        ok_np = ok.cpu().numpy()[: n_cams_ - have]
        c_keep = idx_cams(c, torch.as_tensor(ok_np, device=dev))
        im_keep, _ = render_batch(sc["mesh"], c_keep)
        cams_list.append(c_keep); s_list.append(s[ok_np]); imgs_list.append(im_keep)
        have += len(ok_np)
    return dict(seed=seed, sc=sc, gt=gt, cams=cat_cams(cams_list), s=np.concatenate(s_list, 0), img_gt=img_gt,
                imgs=torch.cat(imgs_list, 0))
