"""Synthetic indoor scene generator and PyTorch3D renderer for Experiment 8.

Every scene seed gives a *different* room (layout, sizes, furniture placement, clutter, textures); scenes are never
re-used through a modulo.  Geometry is axis-aligned boxes / cylinders.  Every face is subdivided into ~0.5-1 m cells and
each cell carries its own full [0,1] UV square, so (a) horizontal faces (floor, ceiling, table tops) are textured
correctly and (b) the texture scale is the same for big and small surfaces.

Besides rendering, the module provides
  * `sample_gt`            : valid GT cameras (clearance, depth statistics, not inside geometry),
  * `cam_valid`            : the same validity test for any camera batch (used to filter scenario cameras),
  * `build_scenario_cams`  : *proposal* generators for the scenarios S0..S5 (acceptance is decided in exp8.py by
                             measured NSO / occlusion / distance criteria, not assumed).
"""
from __future__ import annotations

import functools
import math
import zlib
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.renderer import (BlendParams, DirectionalLights, HardPhongShader, Materials, MeshRasterizer,
                                MeshRenderer, RasterizationSettings, TexturesUV)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection
from scipy.spatial import cKDTree

from config import CFG, IMG, dev
from utils import cat_cams, idx_cams, look_at_R, make_K, n_cams, to_tensor

NORM_RAD: float = float(CFG.get("bmvs_rad", 2.0))
TEX_SIZE: int = 2048
ZNEAR: float = 0.01

EYE_H: Tuple[float, float] = (1.30, 1.65)   # camera height above the floor [m]
CLEARANCE: float = 0.35                     # clearance of candidate eye positions from surfaces / furniture [m]
EYE_CLEAR: float = 0.20                     # minimum distance of ANY valid camera from a surface [m]
MAX_SHIFT: float = 2.5
MIN_NEAR: float = 0.25                      # [m]
MIN_MED: float = 0.65                       # [m]


# ======================================================================================
# Geometry. Faces are subdivided in cells; each cell has its own UV square (correct on every face, tiled texture)
# ======================================================================================
def _face_cells(center, size, ax, sg, tile):
    """One box face (axis `ax`, side `sg`) split into cells of about `tile` metres. Returns V (n,3), F (m,3), UV (n,2)
    with triangle winding such that the geometric normal points outwards (+sg along `ax`)."""
    o = [a for a in range(3) if a != ax]
    nu, nv = max(1, int(round(size[o[0]] / tile))), max(1, int(round(size[o[1]] / tile)))
    n = np.zeros(3); n[ax] = sg
    eu = np.zeros(3); eu[o[0]] = 1.0
    ev = np.zeros(3); ev[o[1]] = 1.0
    flip = float(np.dot(np.cross(eu, ev), n)) < 0.0
    origin = np.array(center, dtype=np.float64)
    origin[ax] += sg * 0.5 * size[ax]
    origin[o[0]] -= 0.5 * size[o[0]]
    origin[o[1]] -= 0.5 * size[o[1]]
    m = 0.01                                   # keep UVs slightly inside the atlas cell (no bleeding from neighbours)
    V, Fc, UV = [], [], []
    for i in range(nu):
        for j in range(nv):
            u0, u1 = i / nu * size[o[0]], (i + 1) / nu * size[o[0]]
            v0, v1 = j / nv * size[o[1]], (j + 1) / nv * size[o[1]]
            b = len(V)
            V += [origin + eu * u0 + ev * v0, origin + eu * u1 + ev * v0,
                  origin + eu * u1 + ev * v1, origin + eu * u0 + ev * v1]
            UV += [[m, m], [1 - m, m], [1 - m, 1 - m], [m, 1 - m]]
            Fc += [[b, b + 1, b + 2], [b, b + 2, b + 3]] if not flip else [[b, b + 2, b + 1], [b, b + 3, b + 2]]
    return np.array(V), np.array(Fc), np.array(UV)


def _box_mesh(center, size, device, tile: float = 0.8):
    Vs, Fs, UVs, off = [], [], [], 0
    for ax in range(3):
        for sg in (-1, 1):
            V, Fc, UV = _face_cells(center, size, ax, sg, tile)
            Vs.append(V); Fs.append(Fc + off); UVs.append(UV); off += len(V)
    return (torch.from_numpy(np.concatenate(Vs)).float().to(device),
            torch.from_numpy(np.concatenate(Fs)).long().to(device),
            torch.from_numpy(np.concatenate(UVs)).float().to(device))


def _cylinder_mesh(base_center, radius, height, segs, device):
    """Closed polygonal cylinder along +Y. Outward winding on the side AND on both caps; the texture seam has its
    own duplicated vertices (no smearing)."""
    cx, by, cz = base_center
    ty = by + height
    ang = np.linspace(0.0, 2.0 * math.pi, segs + 1)
    ring = segs + 1
    bot = np.stack([cx + radius * np.cos(ang), np.full(ring, by), cz + radius * np.sin(ang)], 1)
    top = np.stack([cx + radius * np.cos(ang), np.full(ring, ty), cz + radius * np.sin(ang)], 1)
    u = (ang / (2 * math.pi)).astype(np.float32) * 0.98 + 0.01
    uv_b = np.stack([u, np.full(ring, 0.01, np.float32)], 1)
    uv_t = np.stack([u, np.full(ring, 0.99, np.float32)], 1)
    V = [bot, top]; UV = [uv_b, uv_t]; Fc = []
    for i in range(segs):
        b0, b1, t0, t1 = i, i + 1, ring + i, ring + i + 1
        Fc += [[b0, t1, b1], [b0, t0, t1]]
    off = 2 * ring
    for y, sgn in ((by, -1), (ty, +1)):                       # caps: own centre + own ring
        c = np.array([[cx, y, cz]])
        rim = np.stack([cx + radius * np.cos(ang[:-1]), np.full(segs, y), cz + radius * np.sin(ang[:-1])], 1)
        V += [c, rim]
        UV += [np.array([[0.5, 0.5]], np.float32),
               (0.5 + 0.49 * np.stack([np.cos(ang[:-1]), np.sin(ang[:-1])], 1)).astype(np.float32)]
        for i in range(segs):
            a, b = off + 1 + i, off + 1 + (i + 1) % segs
            Fc += [[off, b, a]] if sgn > 0 else [[off, a, b]]  # top: normal +Y, bottom: normal -Y
        off += 1 + segs
    return (torch.from_numpy(np.concatenate(V)).float().to(device),
            torch.from_numpy(np.array(Fc)).long().to(device),
            torch.from_numpy(np.concatenate(UV)).float().to(device))


# ======================================================================================
# Procedural textures & atlas packing (rich visual cues for DINO)
# ======================================================================================
def _make_tile(style: str, base_rgb: Tuple[int, int, int], accent_rgb: Tuple[int, int, int], size: int = 256) -> Image.Image:
    """Create a structured 2D pattern tile so rendered views have crisp multi-scale texture."""
    rng = np.random.default_rng(zlib.crc32(repr((style, tuple(base_rgb), tuple(accent_rgb), size)).encode()))  # deterministic across processes
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    b = np.array(base_rgb, dtype=np.float32)
    a = np.array(accent_rgb, dtype=np.float32)

    if style == "checker":
        gx = np.floor(xx * 8.0).astype(int)
        gy = np.floor(yy * 8.0).astype(int)
        mask = ((gx + gy) % 2 == 0)[..., None]
        img = np.where(mask, b, a)
    elif style == "stripes":
        wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 10.0 + 0.25 * np.sin(2.0 * math.pi * yy * 2.0)))
        img = b[None, None] * (1.0 - wave[..., None]) + a[None, None] * wave[..., None]
    elif style == "grid_panel":
        img = np.broadcast_to(b[None, None], (size, size, 3)).copy()
        border = (xx < 0.06) | (xx > 0.94) | (yy < 0.06) | (yy > 0.94)
        mid_grid = (np.abs((xx * 4.0) - np.round(xx * 4.0)) < 0.025) | (np.abs((yy * 4.0) - np.round(yy * 4.0)) < 0.025)
        img[border | mid_grid] = a
    elif style == "dots":
        img = np.broadcast_to(b[None, None], (size, size, 3)).copy()
        cx = (np.floor(xx * 6.0) + 0.5) / 6.0
        cy = (np.floor(yy * 6.0) + 0.5) / 6.0
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img[dist < 0.055] = a
    else:  # "wood_grain"
        grain = 0.5 + 0.5 * np.sin(2.0 * math.pi * (yy * 14.0 + 0.08 * np.sin(2.0 * math.pi * xx * 3.0)))
        img = b[None, None] * (0.75 + 0.25 * grain[..., None]) + a[None, None] * (0.25 * (1.0 - grain[..., None]))

    noise = rng.normal(0.0, 4.0, size=(size, size, 1)).astype(np.float32)
    out = np.clip(img + noise, 0, 255).astype(np.uint8)
    pil = Image.fromarray(out, mode="RGB")
    if style == "grid_panel":
        draw = ImageDraw.Draw(pil)
        draw.rectangle([24, 24, size - 25, size - 25], outline=tuple(int(x) for x in accent_rgb), width=5)
        draw.ellipse([size // 3, size // 3, 2 * size // 3, 2 * size // 3], outline=tuple(int(x) for x in accent_rgb), width=4)
    return pil


def _pack_tiles(tiles: List[Image.Image], atlas_size: int = TEX_SIZE, pad: int = 4) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Pack texture tiles onto a single square atlas and return (atlas_u8, [(x, y, w, h), ...])."""
    n = len(tiles)
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))
    cell_w = max(8, (atlas_size - 2 * pad * cols) // cols)
    cell_h = max(8, (atlas_size - 2 * pad * rows) // rows)
    side = max(16, min(cell_w, cell_h))

    atlas = np.full((atlas_size, atlas_size, 3), 128, dtype=np.uint8)
    rects: List[Tuple[int, int, int, int]] = []
    for idx, t in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        resized = t.resize((side, side), Image.Resampling.BILINEAR)
        arr = np.asarray(resized.convert("RGB"), dtype=np.uint8)
        x0 = c * (side + 2 * pad) + pad
        y0 = r * (side + 2 * pad) + pad
        x1 = min(atlas_size, x0 + side)
        y1 = min(atlas_size, y0 + side)
        w_eff, h_eff = x1 - x0, y1 - y0
        atlas[y0:y1, x0:x1] = arr[:h_eff, :w_eff]
        rects.append((x0, y0, w_eff, h_eff))
    return atlas, rects



# ======================================================================================
# Scene specification: every seed -> its own layout
# ======================================================================================
_STYLES = ["checker", "stripes", "grid_panel", "dots"]


def _rand_pair(rng, light=False):
    lo, hi = (185, 240) if light else (70, 225)
    base = tuple(int(x) for x in rng.integers(lo, hi, 3))
    k = float(rng.uniform(0.45, 0.70))
    return base, tuple(int(np.clip(x * k, 0, 255)) for x in base)


def _overlap(a, b, m=0.45):
    """2D rectangles (x0, x1, z0, z1) closer than margin m."""
    return not (a[1] + m < b[0] or b[1] + m < a[0] or a[3] + m < b[2] or b[3] + m < a[2])


def _scene_spec(seed: int) -> Dict:
    rng = np.random.default_rng(1000 + int(seed))

    def tex(light=False):
        st = _STYLES[int(rng.integers(len(_STYLES)))]
        b, a = _rand_pair(rng, light)
        return (st, b, a)

    pal = dict(floor=tex(), wall=tex(light=True),
               table=("wood_grain", (int(rng.integers(120, 165)), int(rng.integers(80, 110)), int(rng.integers(45, 70))),
                      (80, 50, 28)),
               accent1=tex(), accent2=tex())
    rw, rd, rh = float(rng.uniform(5.0, 7.0)), float(rng.uniform(5.0, 7.0)), float(rng.uniform(2.7, 3.2))
    tw, td = float(rng.uniform(1.50, 1.85)), float(rng.uniform(0.85, 1.05))
    tx, tz = float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-1.2, -0.6))
    occ_w, occ_d, occ_h = float(rng.uniform(0.30, 0.50)), float(rng.uniform(0.25, 0.40)), float(rng.uniform(0.85, 1.50))
    occ_x, occ_z = tx + float(rng.uniform(-0.6, 0.2)), tz + 0.5 * td + float(rng.uniform(0.4, 0.8))
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    divx = float(np.clip(tx + sgn * (0.5 * tw + rng.uniform(0.6, 1.1)), -rw / 2 + 0.6, rw / 2 - 0.6))
    divz = float(rng.uniform(-1.6, -0.7))
    cred_x, cred_z = -sgn * (rw / 2 - 0.45), float(rng.uniform(-0.8, 1.2))
    rects = [(tx - tw / 2, tx + tw / 2, tz - td / 2, tz + td / 2),
             (occ_x - occ_w / 2, occ_x + occ_w / 2, occ_z - occ_d / 2, occ_z + occ_d / 2),
             (divx - 0.07, divx + 0.07, divz - 0.675, divz + 0.675),
             (cred_x - 0.275, cred_x + 0.275, cred_z - 0.65, cred_z + 0.65)]
    crates = []
    for _ in range(80):
        if len(crates) >= 3:
            break
        s, h = float(rng.uniform(0.30, 0.60)), float(rng.uniform(0.30, 0.70))
        x, z = float(rng.uniform(-rw / 2 + 0.5, rw / 2 - 0.5)), float(rng.uniform(-rd / 2 + 0.5, rd / 2 - 0.5))
        r = (x - s / 2, x + s / 2, z - s / 2, z + s / 2)
        if not any(_overlap(r, q) for q in rects):
            rects.append(r)
            crates.append((x, z, s, h))
    return dict(seed=int(seed), pal=pal, room_w=rw, room_d=rd, room_h=rh, table_x=tx, table_z=tz, table_w=tw, table_d=td,
                table_top_y=0.75, occ_x=occ_x, occ_z=occ_z, occ_w=occ_w, occ_d=occ_d, occ_h=occ_h, divider_x=divx,
                divider_z=divz, div_side=sgn, cred_x=cred_x, cred_z=cred_z, crates=crates)


def _assemble_synthetic_mesh(spec: Dict, textured: bool, device: torch.device):
    """Return the mesh, object bounds in metres, and one instance ID per face."""
    pal = spec["pal"]
    tiles = [_make_tile(*pal[k], 256) for k in ("floor", "wall", "table", "accent1", "accent2")]
    atlas_np, rects = _pack_tiles(tiles, TEX_SIZE) if textured else (None, None)
    parts, aabbs = [], []

    def add_part(V, Fc, UV, tid, instance):
        if textured:
            x0, y0, w, h = rects[tid]
            u, v = UV[:, 0].clamp(0.0, 1.0), UV[:, 1].clamp(0.0, 1.0)
            UV = torch.stack([(x0 + u * w) / float(TEX_SIZE), 1.0 - (y0 + (1.0 - v) * h) / float(TEX_SIZE)], -1)
        parts.append((V, Fc, UV, instance))

    def box(center, size, tid, tile=0.5, instance=None):
        if instance is None:
            instance = len(parts) + 1
        add_part(*_box_mesh(center, size, device, tile), tid, instance)
        c, s = np.array(center, float), np.array(size, float)
        aabbs.append(np.stack([c - 0.5 * s, c + 0.5 * s]))

    def cyl(base, r, h, segs, tid):
        add_part(*_cylinder_mesh(base, r, h, segs, device), tid, len(parts) + 1)
        c, s = np.array([base[0], base[1] + 0.5 * h, base[2]], float), np.array([2 * r, h, 2 * r], float)
        aabbs.append(np.stack([c - 0.5 * s, c + 0.5 * s]))

    rw, rd, rh, th = spec["room_w"], spec["room_d"], spec["room_h"], 0.12
    box((0, -0.5 * th, 0), (rw + 2 * th, th, rd + 2 * th), 0, 1.0, instance=0)       # floor
    box((0, rh + 0.5 * th, 0), (rw + 2 * th, th, rd + 2 * th), 1, 1.0, instance=0)   # ceiling
    box((0, 0.5 * rh, -0.5 * rd - 0.5 * th), (rw, rh, th), 1, 1.0, instance=0)       # walls
    box((0, 0.5 * rh, +0.5 * rd + 0.5 * th), (rw, rh, th), 1, 1.0, instance=0)
    box((-0.5 * rw - 0.5 * th, 0.5 * rh, 0), (th, rh, rd), 1, 1.0, instance=0)
    box((+0.5 * rw + 0.5 * th, 0.5 * rh, 0), (th, rh, rd), 1, 1.0, instance=0)
    tx, tz, tw, td, ty = spec["table_x"], spec["table_z"], spec["table_w"], spec["table_d"], spec["table_top_y"]
    dx, dz = spec["divider_x"], spec["divider_z"]
    box((dx, 0.5 * rh, dz), (0.14, rh, 1.35), 1, 1.0, instance=0)                    # partition
    box((tx, 1.55, -0.5 * rd + 0.03), (1.50, 0.90, 0.06), 4)                          # wall frame, touching the wall
    side = 1.0 if tx > dx else -1.0
    box((dx + side * (0.07 + 0.025), 1.45, dz + 0.15), (0.05, 0.70, 0.70), 3)         # panel touching the partition
    slab = 0.06
    table_instance = len(parts) + 1
    box((tx, ty - 0.5 * slab, tz), (tw, slab, td), 2, instance=table_instance)
    lh, lx, lz = ty - slab, 0.5 * tw - 0.10, 0.5 * td - 0.10
    for sx in (-lx, lx):
        for sz in (-lz, lz):
            box((tx + sx, 0.5 * lh, tz + sz), (0.07, lh, 0.07), 2, instance=table_instance)
    box((tx - 0.35, ty + 0.11, tz - 0.08), (0.26, 0.22, 0.24), 3)
    box((tx + 0.35, ty + 0.08, tz + 0.05), (0.34, 0.16, 0.22), 4)
    cyl((tx + 0.05, ty, tz - 0.14), 0.11, 0.28, 20, 3)
    cyl((tx + 0.52, ty, tz - 0.16), 0.08, 0.19, 16, 4)
    box((spec["occ_x"], 0.5 * spec["occ_h"], spec["occ_z"]), (spec["occ_w"], spec["occ_h"], spec["occ_d"]), 3)  # occluder
    cx, cz = spec["cred_x"], spec["cred_z"]
    box((cx, 0.45, cz), (0.55, 0.90, 1.30), 2)                                        # credenza
    box((cx, 1.02, cz - 0.3), (0.24, 0.24, 0.24), 4)
    cyl((cx, 0.90, cz + 0.4), 0.13, 0.32, 18, 3)
    for k, (x, z, s, h) in enumerate(spec["crates"]):                                 # floor clutter
        box((x, 0.5 * h, z), (s, h, s), 3 if k % 2 == 0 else 4)

    Vs, Fs, UVs, ids, off = [], [], [], [], 0
    for V, Fc, UV, instance in parts:
        Vs.append(V); Fs.append(Fc + off); UVs.append(UV); off += V.shape[0]
        ids.append(torch.full((len(Fc),), instance, device=device, dtype=torch.long))
    V_all, F_all = torch.cat(Vs), torch.cat(Fs)
    if not textured:
        return Meshes([V_all], [F_all]), np.stack(aabbs), torch.cat(ids)
    atlas = torch.from_numpy(atlas_np).to(device).float().div_(255.0)[None]
    return (Meshes([V_all], [F_all], textures=TexturesUV(maps=atlas, faces_uvs=[F_all], verts_uvs=[torch.cat(UVs)])),
            np.stack(aabbs), torch.cat(ids))


def _build_free_candidates(Pn: torch.Tensor, Nn: torch.Tensor, k: float, rng: np.random.Generator) -> np.ndarray:
    """Standing positions: floor points (upward normals at the lowest level), eye height EYE_H above the floor, with
    clearance from every surface (3D) AND from every object that reaches eye level (2D) -- so no camera hovers
    above a table or inside furniture."""
    y = Pn[:, 1]
    up = Nn[:, 1] > 0.85
    if int(up.sum()) < 50:
        raise RuntimeError("scene has no floor")
    floor_y = float(torch.quantile(y[up], 0.02))
    fp = Pn[up & ((y - floor_y).abs() < 0.05 * k)].cpu().numpy()
    P = Pn.cpu().numpy()
    obst = P[P[:, 1] > floor_y + 0.10 * k]
    tree3 = cKDTree(obst)
    low = obst[obst[:, 1] < floor_y + EYE_H[1] * k]
    tree2 = cKDTree(low[:, [0, 2]]) if len(low) else None
    for clear in (CLEARANCE, 0.25, 0.15):
        eyes = fp.copy()
        eyes[:, 1] = floor_y + rng.uniform(*EYE_H, size=len(fp)) * k
        ok = tree3.query(eyes)[0] >= clear * k
        if tree2 is not None:
            ok &= tree2.query(eyes[:, [0, 2]])[0] >= clear * k
        if int(ok.sum()) >= 40:
            c = eyes[ok]
            if len(c) > 4000:
                c = c[rng.choice(len(c), 4000, replace=False)]
            return c.astype(np.float32)
    raise RuntimeError("no free camera positions")


@functools.lru_cache(maxsize=2)
def make_scene(seed: int, textured: bool = True) -> Dict:
    """Build and normalise scene `seed` (bounding radius NORM_RAD).
    Keys: mesh, center, rad, pts, unit (scene units per metre), cands, focus, spec, aabbs, tree, floor_y."""
    spec = _scene_spec(seed)
    mesh, aabbs_w, face_instances = _assemble_synthetic_mesh(spec, textured=textured, device=dev)
    torch.manual_seed(int(seed))
    P, Nn = sample_points_from_meshes(mesh, 200_000, return_normals=True)
    P, Nn = P[0], Nn[0]
    lo, hi = torch.quantile(P, 0.02, dim=0), torch.quantile(P, 0.98, dim=0)
    center = 0.5 * (lo + hi)
    rad = float(torch.quantile((P - center).norm(dim=1), 0.99))
    if not math.isfinite(rad) or rad <= 1e-6:
        raise RuntimeError(f"synthetic scene {seed} has degenerate radius {rad}")
    scale = NORM_RAD / rad
    V_norm = (mesh.verts_packed() - center) * scale
    mesh_norm = Meshes([V_norm], [mesh.faces_packed()], mesh.textures) if (textured and mesh.textures is not None) \
        else Meshes([V_norm], [mesh.faces_packed()])
    Pn = (P - center) * scale
    cands = _build_free_candidates(Pn, Nn, scale, np.random.default_rng(int(seed)))
    c_np = center.cpu().numpy()
    aabbs = ((aabbs_w - c_np[None, None]) * scale).astype(np.float32)
    focus_w = np.array([spec["table_x"], spec["table_top_y"] + 0.12, spec["table_z"]], np.float32)
    focus = ((focus_w - c_np) * scale).astype(np.float32)
    floor_y = float(torch.quantile(Pn[:, 1][Nn[:, 1] > 0.85], 0.02))
    return dict(mesh=mesh_norm, center=torch.zeros(3, device=dev), rad=float(NORM_RAD), pts=Pn[:2048].contiguous(),
                unit=float(scale), cands=cands, focus=focus, spec=spec, aabbs=aabbs, floor_y=floor_y,
                tree=cKDTree(Pn.cpu().numpy()), face_instances=face_instances)


# ======================================================================================
# Renderer & validity checks (compatible with scene.py)
# ======================================================================================
_raster_cfg = RasterizationSettings(image_size=IMG, blur_radius=0.0, faces_per_pixel=1)
_lights = DirectionalLights(
    device=dev,
    direction=[[-0.35, -0.90, -0.25]],
    ambient_color=[[0.60, 0.60, 0.60]],
    diffuse_color=[[0.45, 0.45, 0.45]],
    specular_color=[[0.0, 0.0, 0.0]],
)
_mat = Materials(device=dev, specular_color=[[0.0, 0.0, 0.0]], shininess=1.0)
_renderer = MeshRenderer(
    rasterizer=MeshRasterizer(raster_settings=_raster_cfg),
    shader=HardPhongShader(
        device=dev,
        lights=_lights,
        materials=_mat,
        blend_params=BlendParams(background_color=(0.5, 0.5, 0.5)),
    ),
)


def to_p3d(cam: Dict[str, torch.Tensor]):
    """Convert camera dict {K, R (cam->world), t (eye)} to PyTorch3D perspective cameras."""
    Rwc = cam["R"].transpose(1, 2)
    tvec = -(Rwc @ cam["t"][:, :, None])[:, :, 0]
    size = torch.tensor([[IMG, IMG]], dtype=torch.float32, device=dev).expand(n_cams(cam), 2)
    cams = cameras_from_opencv_projection(Rwc, tvec, cam["K"], size)
    cams.znear = torch.full((n_cams(cam),), ZNEAR, dtype=torch.float32, device=dev)
    return cams


def _safe_bs(mesh: Meshes, bs: int, textured: bool = True, budget: float = 3e9, overhead: int = 4) -> int:
    """Compute safe batch size for `mesh.extend(bs)`."""
    per = mesh.verts_packed().numel() * 4 + mesh.faces_packed().numel() * 8
    if textured and mesh.textures is not None:
        per += mesh.textures.maps_padded()[0].numel() * 4
    return int(max(1, min(bs, budget // max(1, overhead * per))))


@torch.no_grad()
def render_batch(mesh: Meshes, cam: Dict[str, torch.Tensor], bs: int = CFG.get("render_bs", 32) if isinstance(CFG, dict) else 32):
    """Render RGB images (B,3,H,W) in [0,1] and hit masks (B,H,W) float."""
    bs = _safe_bs(mesh, bs, textured=(mesh.textures is not None))
    out = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        out.append(_renderer(mesh.extend(n_cams(c)), cameras=to_p3d(c)))
    o = torch.cat(out, dim=0)
    return o[..., :3].permute(0, 3, 1, 2).clamp(0.0, 1.0), (o[..., 3] > 0.5).float()


@torch.no_grad()
def render_instances(sc, cam, bs=CFG["render_bs"]):
    """Render stable instance IDs. Occluded objects are hidden by the nearest triangle."""
    mesh = sc["mesh"]
    geometry = Meshes([mesh.verts_packed()], [mesh.faces_packed()])
    labels = sc["face_instances"]
    bs = _safe_bs(geometry, bs, textured=False)
    maps = []
    for start in range(0, n_cams(cam), bs):
        batch = idx_cams(cam, slice(start, start + bs))
        fragments = _renderer.rasterizer(geometry.extend(n_cams(batch)), cameras=to_p3d(batch))
        face = fragments.pix_to_face[..., 0]
        local_face = face.clamp_min(0) % len(labels)
        maps.append(torch.where(face >= 0, labels[local_face], 0))
    return torch.cat(maps)


@torch.no_grad()
def _depth_ok(mesh: Meshes, cam: Dict[str, torch.Tensor], unit: float, bs: int = 32) -> torch.Tensor:
    """Check whether camera views have sufficient hits, not too many near-plane hits, and reasonable depth."""
    geom = Meshes([mesh.verts_packed()], [mesh.faces_packed()])
    bs = _safe_bs(geom, bs, textured=False)
    res = []
    for i in range(0, n_cams(cam), bs):
        c = idx_cams(cam, slice(i, i + bs))
        z = _renderer.rasterizer(geom.extend(n_cams(c)), cameras=to_p3d(c)).zbuf[..., 0]
        hit = z > 0
        zi = torch.where(hit, z, torch.full_like(z, 1e9))
        near = (zi < MIN_NEAR * unit).float().mean((1, 2))
        med = zi.flatten(1).median(1).values
        res.append((hit.float().mean((1, 2)) >= 0.85) & (near <= 0.05) & (med >= MIN_MED * unit))
    return torch.cat(res, dim=0)


def _pre_ok(cam: Dict[str, torch.Tensor], sc: Dict) -> torch.Tensor:
    return _depth_ok(sc["mesh"], cam, sc["unit"])

# ======================================================================================
# Camera sampling & deterministic scenario generators
# ======================================================================================
def _dir_from_angles(yaw: float, pitch: float) -> np.ndarray:
    cp = math.cos(pitch)
    return np.array([cp * math.cos(yaw), math.sin(pitch), cp * math.sin(yaw)], dtype=np.float64)


def _angles_from_vec(v: np.ndarray) -> Tuple[float, float]:
    n = max(float(np.linalg.norm(v)), 1e-8)
    u = v / n
    yaw = math.atan2(float(u[2]), float(u[0]))
    pitch = math.asin(float(np.clip(u[1], -1.0, 1.0)))
    return yaw, pitch


def sample_gt(rng: np.random.Generator, sc: Dict) -> Dict[str, torch.Tensor]:
    """Sample a VALID interior GT camera looking toward the scene's focal region (raises instead of silently falling
    back to an unvalidated camera)."""
    cands, focus = sc["cands"], sc["focus"]
    for _ in range(500):
        eye = cands[int(rng.integers(len(cands)))]
        tgt = focus + rng.normal(0.0, 0.12 * sc["unit"], size=3)
        yaw, pitch = _angles_from_vec(tgt - eye)
        pitch = float(np.clip(pitch + rng.normal(0.0, math.radians(4.0)), -0.45, 0.45))
        tgt = eye + _dir_from_angles(yaw, pitch)
        fov = math.radians(float(rng.uniform(58.0, 76.0)))
        roll = float(rng.normal(0.0, math.radians(2.0)))
        f = 0.5 * IMG / math.tan(0.5 * fov)
        cam = dict(K=make_K(to_tensor([f])),
                   R=look_at_R(to_tensor(eye)[None], to_tensor(tgt)[None], to_tensor([roll])),
                   t=to_tensor(eye)[None])
        if bool(cam_valid(cam, sc)[0]):
            return cam
    raise RuntimeError(f"no valid GT camera for scene {sc['spec']['seed']}")


@torch.no_grad()
def cam_valid(cam: Dict[str, torch.Tensor], sc: Dict, clear: float = EYE_CLEAR) -> torch.Tensor:
    """(B,) bool: depth statistics OK (as for GT cameras) AND eye >= `clear` metres from every surface AND eye not
    inside any object."""
    ok = _pre_ok(cam, sc)
    eye = cam["t"].detach().cpu().numpy().astype(np.float64)
    far = sc["tree"].query(eye)[0] >= clear * sc["unit"]
    lo, hi = sc["aabbs"][:, 0], sc["aabbs"][:, 1]
    inside = ((eye[:, None, :] > lo[None]) & (eye[:, None, :] < hi[None])).all(-1)
    # the room shell boxes contain only the wall thickness, so any hit means the eye left the room / entered a solid
    return ok & torch.as_tensor(far & ~inside.any(1), device=ok.device)


def sample_random_cams(rng: np.random.Generator, n: int, gt: Dict[str, torch.Tensor], sc: Dict, scales=None):
    """Sample `n` perturbed cameras with perturbation scale s ~ U(0,1)."""
    f0 = float(gt["K"][0, 0, 0])
    s = rng.uniform(0.0, 1.0, size=n) if scales is None else np.asarray(scales)
    cands = sc["cands"]
    unit = float(sc["unit"])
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
    cam = dict(
        K=make_K(to_tensor(np.asarray(fs, dtype=np.float32))),
        R=look_at_R(eye_t, tgt_t, to_tensor(np.asarray(rolls, dtype=np.float32))),
        t=eye_t,
    )
    return cam, s


def _gt_roll(gt: Dict[str, torch.Tensor]) -> float:
    eye, fwd = gt["t"][:1], gt["R"][:1, :, 2]
    R0 = look_at_R(eye, eye + fwd, torch.zeros(1, device=eye.device))
    M = R0.transpose(1, 2) @ gt["R"][:1]
    return float(torch.atan2(M[0, 1, 0], M[0, 0, 0]))


def build_scenario_cams(scenario: str, gt: Dict[str, torch.Tensor], sc: Dict, n_cams_: int = 10,
                        seed: int = 0) -> Dict[str, np.ndarray]:
    """Generate `n_cams_` PROPOSAL cameras of scenario S0..S5 around the single GT camera `gt` (difficulty spread over
    the proposals; random sign / magnitude). Nothing is assumed to hold here: validity (cam_valid) and the scenario
    criteria (NSO, occlusion, distance ratio, ... see exp8.SCEN_RULES) are checked on the rendered depth maps.

    Returns arrays eye (N,3), yaw, pitch, f, lf (log focal ratio), roll, zref (N,) [scene units]."""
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
        al = float(np.clip((i + rng.uniform(0.0, 1.0)) / n_cams_, 0.0, 1.0))       # difficulty in [0,1]
        sg = -1.0 if rng.random() < 0.5 else 1.0
        rn = math.radians(1.0 if scenario == "S0" else 3.0)
        if scenario == "S0":                      # control: tiny perturbation
            eyes[i] = eye0 + rng.normal(0.0, 0.025 * unit, 3)
            yaws[i] = yaw0 + rng.uniform(-2, 2) * math.pi / 180
            pitches[i] = pitch0 + rng.uniform(-2, 2) * math.pi / 180
            lfs[i] = rng.uniform(-0.02, 0.02)
        elif scenario == "S1":                    # strafe + turn, fixation point kept in view (same surface)
            p_fix = eye0 + zref * fwd0
            eyes[i] = snap(eye0 + sg * (0.20 + 0.50 * al) * zref * right0 + rng.normal(0, 0.04 * unit, 3))
            yaws[i], pitches[i] = _angles_from_vec(p_fix - eyes[i])
            lfs[i] = rng.uniform(-0.04, 0.04)
        elif scenario == "S2":                    # camera close to the focus region, strong viewpoint change
            ang = rng.uniform(0, 2 * math.pi)
            tgt = focus + rng.uniform(0.5, 1.5) * 0.25 * unit * np.array([math.cos(ang), 0.0, math.sin(ang)])
            eyes[i] = snap(tgt - rng.uniform(0.7, 1.4) * 0.55 * unit * fwd_h)
            y, p = _angles_from_vec(focus - eyes[i])
            yaws[i] = y + rng.uniform(-4, 4) * math.pi / 180
            pitches[i] = p + rng.uniform(-4, 4) * math.pi / 180
            lfs[i] = 0.0
        elif scenario == "S3":                    # farther camera, large shared surface
            back = zref * rng.uniform(1.25, 1.90)
            eyes[i] = snap(focus - back * fwd_h + rng.uniform(-0.3, 0.3) * unit * right0)
            yaws[i], pitches[i] = _angles_from_vec(focus - eyes[i])
            lfs[i] = rng.uniform(-0.04, 0.04)
        elif scenario == "S4a":                   # focal length only (eye and orientation identical to GT)
            eyes[i], yaws[i], pitches[i] = eye0, yaw0, pitch0
            lfs[i] = sg * (0.25 + 0.25 * al)
        elif scenario == "S4b":                   # dolly-zoom, both directions: f' = f (1 - m/Z) keeps depth Z framed
            m = (2 * al - 1) * 0.35 * zref
            eyes[i], yaws[i], pitches[i] = eye0 + m * fwd0, yaw0, pitch0
            lfs[i] = math.log(max(1.0 - m / zref, 0.35))
        elif scenario == "S4c":                   # dolly-zoom + lateral strafe + small yaw
            m = (2 * al - 1) * 0.30 * zref
            eyes[i] = eye0 + m * fwd0 + sg * rng.uniform(0.10, 0.25) * zref * right0
            yaws[i], pitches[i] = yaw0 + sg * rng.uniform(2, 6) * math.pi / 180, pitch0
            lfs[i] = math.log(max(1.0 - m / zref, 0.40))
        elif scenario == "S5":                    # large yaw about the GT eye, expressed as a fraction of the FOV
            eyes[i] = eye0
            yaws[i] = yaw0 + sg * rng.uniform(0.25, 0.85) * fov0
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
    """Build synthetic scene + GT camera/image + `n_cams_` perturbed cameras/images."""
    sc = make_scene(seed, textured=True)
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
        c_sub = idx_cams(c, ok)
        c_keep = idx_cams(c_sub, torch.as_tensor(ok_np, device=dev))
        im_keep, _ = render_batch(sc["mesh"], c_keep)
        cams_list.append(c_keep)
        s_list.append(s[ok_np])
        imgs_list.append(im_keep)
        have += len(ok_np)

    return dict(
        seed=seed,
        sc=sc,
        gt=gt,
        cams=cat_cams(cams_list),
        s=np.concatenate(s_list, axis=0),
        img_gt=img_gt,
        imgs=torch.cat(imgs_list, dim=0),
    )
