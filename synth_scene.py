"""Synthetic indoor scene generator and PyTorch3D renderer for Experiment 8.

Drop-in replacement for `scene.py` providing:
  - Rich multi-scale geometric indoor scenes (walls, floor, ceiling, partition/shelf,
    tables, chairs, tabletop & shelf objects, wall frames) built with PyTorch3D.
  - Procedural UV-mapped texture atlas so RGB renders have rich visual structure for
    DINO feature similarity while depth/geometry remains clean for NSO and DCRE.
  - Both valid random sampling (`sample_gt`, `sample_random_cams`, `build_scene_data`)
    and deterministic/engineered scenario camera generators (`build_scenario_cams`)
    for S0, S1, S2, S3, S4a, S4b, S4c, and S5.
"""

from __future__ import annotations

import functools
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.renderer import (
    BlendParams,
    DirectionalLights,
    HardPhongShader,
    Materials,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    TexturesUV,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection
from scipy.spatial import cKDTree

from config import CFG, IMG, dev
from utils import cat_cams, idx_cams, look_at_R, make_K, n_cams, to_tensor

# ======================================================================================
# Configuration constants (matching scene.py interface)
# ======================================================================================
NUM_SCENES: int = int(CFG.get("synth_num_scenes", 6)) if isinstance(CFG, dict) else 6
NORM_RAD: float = float(CFG.get("bmvs_rad", 2.0)) if isinstance(CFG, dict) else 2.0
TEX_SIZE: int = 2048
ZNEAR: float = 0.01

EYE_H: Tuple[float, float] = (1.30, 1.65)   # camera height above local floor in metres
CLEARANCE: float = 0.35                     # minimum clearance from nearby surfaces [m]
MAX_SHIFT: float = 2.5                      # max horizontal shift for random cams [m]
MIN_NEAR: float = 0.25                      # min acceptable depth fraction threshold [m]
MIN_MED: float = 0.65                       # min acceptable median depth [m]


# ======================================================================================
# Low-level procedural geometry helpers (outward-facing triangle winding)
# ======================================================================================
def _box_mesh(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Axis-aligned box centered at `center` with extents `size=(sx, sy, sz)`.
    Returns V (8,3), F (12,3) with outward normals, and per-vertex planar UVs (8,2)."""
    cx, cy, cz = center
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    V = torch.tensor(
        [
            [cx - hx, cy - hy, cz - hz],  # 0: (-,-,-)
            [cx + hx, cy - hy, cz - hz],  # 1: (+,-,-)
            [cx + hx, cy + hy, cz - hz],  # 2: (+,+,-)
            [cx - hx, cy + hy, cz - hz],  # 3: (-,+,-)
            [cx - hx, cy - hy, cz + hz],  # 4: (-,-,+)
            [cx + hx, cy - hy, cz + hz],  # 5: (+,-,+)
            [cx + hx, cy + hy, cz + hz],  # 6: (+,+,+)
            [cx - hx, cy + hy, cz + hz],  # 7: (-,+,+)
        ],
        dtype=torch.float32,
        device=device,
    )
    # Outward-facing triangles for each of the 6 faces
    F = torch.tensor(
        [
            # -Z face (normal 0,0,-1): vertices 0,3,2,1 seen from -Z -> 0,2,1 and 0,3,2
            [0, 2, 1],
            [0, 3, 2],
            # +Z face (normal 0,0,+1): vertices 4,5,6,7 seen from +Z -> 4,6,5 and 4,7,6
            [4, 6, 5],
            [4, 7, 6],
            # -Y face (normal 0,-1,0): vertices 0,1,5,4 seen from -Y -> 0,5,1 and 0,4,5
            [0, 5, 1],
            [0, 4, 5],
            # +Y face (normal 0,+1,0): vertices 3,7,6,2 seen from +Y -> 3,6,7 and 3,2,6
            [3, 6, 7],
            [3, 2, 6],
            # -X face (normal -1,0,0): vertices 0,4,7,3 seen from -X -> 0,7,4 and 0,3,7
            [0, 7, 4],
            [0, 3, 7],
            # +X face (normal +1,0,0): vertices 1,2,6,5 seen from +X -> 1,6,2 and 1,5,6
            [1, 6, 2],
            [1, 5, 6],
        ],
        dtype=torch.int64,
        device=device,
    )
    UV = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    return V, F, UV


def _cylinder_approx_mesh(
    base_center: Tuple[float, float, float],
    radius: float,
    height: float,
    segs: int = 18,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed polygonal cylinder standing along +Y from `y = base_center[1]` to `y + height`."""
    cx, by, cz = base_center
    ty = by + height
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    bot_v = np.stack([cx + radius * cos_a, np.full(segs, by), cz + radius * sin_a], axis=1)
    top_v = np.stack([cx + radius * cos_a, np.full(segs, ty), cz + radius * sin_a], axis=1)
    centers_v = np.array([[cx, by, cz], [cx, ty, cz]], dtype=np.float32)

    V_np = np.vstack([bot_v, top_v, centers_v]).astype(np.float32)
    V = torch.from_numpy(V_np).to(device)

    faces: List[List[int]] = []
    bot_c, top_c = 2 * segs, 2 * segs + 1
    for i in range(segs):
        j = (i + 1) % segs
        b0, b1 = i, j
        t0, t1 = segs + i, segs + j
        # Side quad -> two outward triangles
        faces.append([b0, t1, b1])
        faces.append([b0, t0, t1])
        # Bottom cap (normal -Y)
        faces.append([bot_c, b1, b0])
        # Top cap (normal +Y)
        faces.append([top_c, t0, t1])

    F = torch.tensor(faces, dtype=torch.int64, device=device)

    u_ring = (angles / (2.0 * math.pi)).astype(np.float32)
    uv_bot = np.stack([u_ring, np.zeros(segs, np.float32)], axis=1)
    uv_top = np.stack([u_ring, np.ones(segs, np.float32)], axis=1)
    uv_c = np.array([[0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
    UV = torch.from_numpy(np.vstack([uv_bot, uv_top, uv_c])).to(device)
    return V, F, UV


# ======================================================================================
# Procedural textures & atlas packing (rich visual cues for DINO)
# ======================================================================================
def _make_tile(style: str, base_rgb: Tuple[int, int, int], accent_rgb: Tuple[int, int, int], size: int = 256) -> Image.Image:
    """Create a structured 2D pattern tile so rendered views have crisp multi-scale texture."""
    rng = np.random.default_rng(abs(hash((style, base_rgb, accent_rgb, size))) % (2**31))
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
# Scene templates & rich multi-scale indoor construction
# ======================================================================================
def _scene_spec(seed: int) -> Dict:
    """Deterministic blueprint for scene variant `seed % NUM_SCENES`."""
    idx = int(seed) % max(1, NUM_SCENES)
    rng = np.random.default_rng(1000 + idx)

    palettes = [
        dict(floor=("checker", (175, 165, 150), (110, 102, 92)),
             wall=("grid_panel", (225, 222, 214), (130, 145, 168)),
             table=("wood_grain", (155, 105, 62), (92, 58, 30)),
             accent1=("dots", (195, 72, 65), (245, 225, 160)),
             accent2=("stripes", (58, 118, 168), (220, 235, 245))),
        dict(floor=("stripes", (145, 148, 152), (95, 100, 108)),
             wall=("checker", (215, 210, 198), (150, 130, 110)),
             table=("wood_grain", (130, 88, 56), (72, 46, 26)),
             accent1=("grid_panel", (72, 155, 115), (235, 245, 230)),
             accent2=("dots", (210, 130, 52), (45, 45, 50))),
        dict(floor=("grid_panel", (160, 155, 148), (105, 98, 90)),
             wall=("stripes", (220, 218, 212), (120, 135, 150)),
             table=("wood_grain", (145, 98, 58), (82, 52, 28)),
             accent1=("stripes", (165, 78, 120), (248, 232, 240)),
             accent2=("checker", (65, 110, 155), (235, 220, 180))),
    ]
    pal = palettes[idx % len(palettes)]

    room_w = float(rng.uniform(5.2, 6.4))
    room_d = float(rng.uniform(5.2, 6.4))
    room_h = float(rng.uniform(2.8, 3.2))

    # Primary table & focal objects placed in front of typical interior vantage points
    table_z = float(rng.uniform(-1.35, -0.95))
    table_x = float(rng.uniform(-0.25, 0.25))
    table_w = float(rng.uniform(1.50, 1.85))
    table_d = float(rng.uniform(0.85, 1.05))
    table_top_y = 0.75

    # Foreground occluder block/post (creates realistic S2 occlusion when camera is near)
    occ_x = table_x - 0.35
    occ_z = table_z + 0.58
    occ_h = float(rng.uniform(0.85, 1.15))

    # Background feature wall / divider + shelf/cabinet
    back_wall_z = -0.5 * room_d + 0.08
    divider_x = float(rng.uniform(0.95, 1.35))
    divider_z = float(rng.uniform(-1.55, -1.05))

    return dict(
        idx=idx,
        pal=pal,
        room_w=room_w,
        room_d=room_d,
        room_h=room_h,
        table_x=table_x,
        table_z=table_z,
        table_w=table_w,
        table_d=table_d,
        table_top_y=table_top_y,
        occ_x=occ_x,
        occ_z=occ_z,
        occ_h=occ_h,
        back_wall_z=back_wall_z,
        divider_x=divider_x,
        divider_z=divider_z,
    )


def _assemble_synthetic_mesh(spec: Dict, textured: bool, device: torch.device) -> Meshes:
    """Assemble multi-part indoor scene mesh with optional UV-packed procedural textures."""
    pal = spec["pal"]
    tiles = [
        _make_tile(*pal["floor"], 256),    # 0: floor
        _make_tile(*pal["wall"], 256),     # 1: walls & divider
        _make_tile(*pal["table"], 256),    # 2: tables & furniture
        _make_tile(*pal["accent1"], 256),  # 3: foreground / hero objects
        _make_tile(*pal["accent2"], 256),  # 4: secondary objects & wall art
    ]
    atlas_np, rects = _pack_tiles(tiles, TEX_SIZE) if textured else (None, None)

    parts: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

    def add_part(V: torch.Tensor, F: torch.Tensor, UV: torch.Tensor, tid: int) -> None:
        if textured:
            x0, y0, w, h = rects[tid]
            u = UV[:, 0].clamp(0.0, 1.0)
            v = UV[:, 1].clamp(0.0, 1.0)
            U = (x0 + u * w) / float(TEX_SIZE)
            # PIL top-left origin -> PyTorch3D UV v-axis convention
            Vv = 1.0 - (y0 + (1.0 - v) * h) / float(TEX_SIZE)
            UV_mapped = torch.stack([U, Vv], dim=-1)
        else:
            UV_mapped = UV
        parts.append((V, F, UV_mapped, tid))

    rw, rd, rh = spec["room_w"], spec["room_d"], spec["room_h"]
    thick = 0.12

    # 1. Room enclosure: floor (y in [-thick, 0]), ceiling, 4 walls
    add_part(*_box_mesh((0.0, -0.5 * thick, 0.0), (rw + 2 * thick, thick, rd + 2 * thick), device), 0)
    add_part(*_box_mesh((0.0, rh + 0.5 * thick, 0.0), (rw + 2 * thick, thick, rd + 2 * thick), device), 1)
    add_part(*_box_mesh((0.0, 0.5 * rh, -0.5 * rd - 0.5 * thick), (rw, rh, thick), device), 1)
    add_part(*_box_mesh((0.0, 0.5 * rh, +0.5 * rd + 0.5 * thick), (rw, rh, thick), device), 1)
    add_part(*_box_mesh((-0.5 * rw - 0.5 * thick, 0.5 * rh, 0.0), (thick, rh, rd), device), 1)
    add_part(*_box_mesh((+0.5 * rw + 0.5 * thick, 0.5 * rh, 0.0), (thick, rh, rd), device), 1)

    # 2. Architectural partition & wall-mounted display frame (creates rich 3D depth cues)
    add_part(*_box_mesh((spec["divider_x"], 0.5 * rh, spec["divider_z"]), (0.14, rh, 1.35), device), 1)
    add_part(*_box_mesh((spec["table_x"], 1.55, spec["back_wall_z"] + 0.05), (1.50, 0.90, 0.06), device), 4)
    add_part(*_box_mesh((spec["divider_x"] - 0.10, 1.45, spec["divider_z"] + 0.15), (0.05, 0.70, 0.70), device), 3)

    # 3. Main table: top slab + 4 legs + side apron
    ty = spec["table_top_y"]
    slab_h = 0.06
    tx, tz, tw, td = spec["table_x"], spec["table_z"], spec["table_w"], spec["table_d"]
    add_part(*_box_mesh((tx, ty - 0.5 * slab_h, tz), (tw, slab_h, td), device), 2)
    leg_h = ty - slab_h
    lx = 0.5 * tw - 0.10
    lz = 0.5 * td - 0.10
    for sx in (-lx, lx):
        for sz in (-lz, lz):
            add_part(*_box_mesh((tx + sx, 0.5 * leg_h, tz + sz), (0.07, leg_h, 0.07), device), 2)

    # 4. Objects on top of table (multi-scale geometry: boxes + cylinders)
    add_part(*_box_mesh((tx - 0.35, ty + 0.11, tz - 0.08), (0.26, 0.22, 0.24), device), 3)
    add_part(*_box_mesh((tx + 0.35, ty + 0.08, tz + 0.05), (0.34, 0.16, 0.22), device), 4)
    add_part(*_cylinder_approx_mesh((tx + 0.05, ty, tz - 0.14), radius=0.11, height=0.28, segs=20, device=device), 3)
    add_part(*_cylinder_approx_mesh((tx + 0.52, ty, tz - 0.16), radius=0.08, height=0.19, segs=16, device=device), 4)

    # 5. Foreground occluder pillar/cabinet (for S2 near/occlusion & S1 parallax)
    add_part(*_box_mesh((spec["occ_x"], 0.5 * spec["occ_h"], spec["occ_z"]), (0.38, spec["occ_h"], 0.28), device), 3)

    # 6. Side credenza / shelf unit (for S3 wide/far view & S5 large yaw)
    add_part(*_box_mesh((-1.45, 0.45, -0.35), (0.55, 0.90, 1.30), device), 2)
    add_part(*_box_mesh((-1.45, 1.02, -0.35), (0.24, 0.24, 0.24), device), 4)
    add_part(*_cylinder_approx_mesh((-1.45, 0.90, 0.05), radius=0.13, height=0.32, segs=18, device=device), 3)

    Vs, Fs, UVs, offset = [], [], [], 0
    for V, F, UV, _ in parts:
        Vs.append(V)
        Fs.append(F + offset)
        UVs.append(UV)
        offset += V.shape[0]

    V_all = torch.cat(Vs, dim=0)
    F_all = torch.cat(Fs, dim=0)
    if not textured:
        return Meshes([V_all], [F_all])

    UV_all = torch.cat(UVs, dim=0)
    atlas_tensor = torch.from_numpy(atlas_np).to(device).float().div_(255.0)[None]
    textures = TexturesUV(maps=atlas_tensor, faces_uvs=[F_all], verts_uvs=[UV_all])
    return Meshes([V_all], [F_all], textures=textures)


def _build_free_candidates(Pn: torch.Tensor, Nn: torch.Tensor, k: float, rng: np.random.Generator) -> np.ndarray:
    """Sample valid eye-height positions inside the room with clearance from surfaces."""
    y = Pn[:, 1]
    horiz = Nn[:, 1].abs() > 0.85
    if int(horiz.sum()) < 50:
        # Fallback grid if normals are scarce
        xs = np.linspace(-1.4, 1.4, 15) * k
        zs = np.linspace(-0.2, 1.6, 15) * k
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        yy = np.full_like(xx, 1.45 * k)
        return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1).astype(np.float32)

    floor_y = float(torch.quantile(y[horiz], 0.05))
    on_floor = horiz & ((y - floor_y).abs() < 0.12 * k)
    fp = Pn[on_floor].cpu().numpy()
    if len(fp) == 0:
        fp = Pn.cpu().numpy()

    obst = Pn[y > floor_y + 0.10 * k].cpu().numpy()
    tree = cKDTree(obst if len(obst) > 0 else Pn.cpu().numpy())

    cands_list: List[np.ndarray] = []
    for clear in (CLEARANCE, 0.25, 0.15):
        eyes = fp.copy()
        eyes[:, 1] = floor_y + rng.uniform(*EYE_H, size=len(fp)) * k
        dist, _ = tree.query(eyes)
        ok = dist >= clear * k
        if int(ok.sum()) >= 40:
            cands_list.append(eyes[ok])
            break
    if not cands_list:
        cands_list.append(fp)

    cands = np.concatenate(cands_list, axis=0)
    if len(cands) > 4000:
        cands = cands[rng.choice(len(cands), 4000, replace=False)]
    return cands.astype(np.float32)


# ======================================================================================
# Public scene API (compatible with scene.py)
# ======================================================================================
@functools.lru_cache(maxsize=2)
def make_scene(seed: int, textured: bool = True) -> Dict:
    """Build and normalize synthetic scene `seed`.
    Returns dict with keys: mesh, center, rad, pts, unit, cands, spec."""
    spec = _scene_spec(seed)
    mesh = _assemble_synthetic_mesh(spec, textured=textured, device=dev)

    torch.manual_seed(int(seed))
    P, Nn = sample_points_from_meshes(mesh, 200_000, return_normals=True)
    P, Nn = P[0], Nn[0]

    lo = torch.quantile(P, 0.02, dim=0)
    hi = torch.quantile(P, 0.98, dim=0)
    center = 0.5 * (lo + hi)
    rad = float(torch.quantile((P - center).norm(dim=1), 0.99))
    if not math.isfinite(rad) or rad <= 1e-6:
        raise RuntimeError(f"synthetic scene {seed} has degenerate radius {rad}")

    scale = NORM_RAD / rad
    V_norm = (mesh.verts_packed() - center) * scale
    F_norm = mesh.faces_packed()
    if textured and mesh.textures is not None:
        mesh_norm = Meshes([V_norm], [F_norm], mesh.textures)
    else:
        mesh_norm = Meshes([V_norm], [F_norm])

    Pn = (P - center) * scale
    rng = np.random.default_rng(int(seed))
    cands = _build_free_candidates(Pn, Nn, scale, rng)

    # Focus point in normalized scene coordinates (near table center / hero objects)
    focus_w = torch.tensor(
        [spec["table_x"], spec["table_top_y"] + 0.12, spec["table_z"]],
        dtype=torch.float32,
        device=dev,
    )
    focus_norm = ((focus_w - center) * scale).cpu().numpy().astype(np.float32)

    return dict(
        mesh=mesh_norm,
        center=torch.zeros(3, dtype=torch.float32, device=dev),
        rad=float(NORM_RAD),
        pts=Pn[:2048].contiguous(),
        unit=float(scale),
        cands=cands,
        focus=focus_norm,
        spec=spec,
    )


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
    """Sample a valid interior GT camera looking toward the scene's focal region."""
    cands = sc["cands"]
    focus = sc.get("focus", np.zeros(3, dtype=np.float32))
    for _ in range(100):
        eye = cands[int(rng.integers(len(cands)))]
        jitter = rng.normal(0.0, 0.12 * sc["unit"], size=3)
        tgt = focus + jitter
        yaw, pitch = _angles_from_vec(tgt - eye)
        pitch = float(np.clip(pitch + rng.normal(0.0, math.radians(4.0)), -0.45, 0.45))
        tgt = eye + _dir_from_angles(yaw, pitch)
        fov = math.radians(float(rng.uniform(58.0, 76.0)))
        roll = float(rng.normal(0.0, math.radians(2.0)))
        f = 0.5 * IMG / math.tan(0.5 * fov)
        cam = dict(
            K=make_K(to_tensor([f])),
            R=look_at_R(to_tensor(eye)[None], to_tensor(tgt)[None], to_tensor([roll])),
            t=to_tensor(eye)[None],
        )
        if bool(_pre_ok(cam, sc)[0]):
            return cam
    # Deterministic fallback camera
    eye = cands[0]
    tgt = focus
    f = 0.5 * IMG / math.tan(math.radians(32.0))
    return dict(
        K=make_K(to_tensor([f])),
        R=look_at_R(to_tensor(eye)[None], to_tensor(tgt)[None], to_tensor([0.0])),
        t=to_tensor(eye)[None],
    )


def sample_random_cams(rng: np.random.Generator, n: int, gt: Dict[str, torch.Tensor], sc: Dict):
    """Sample `n` perturbed cameras with perturbation scale s ~ U(0,1)."""
    f0 = float(gt["K"][0, 0, 0])
    s = rng.uniform(0.0, 1.0, size=n)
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


def build_scenario_cams(
    scenario: str,
    gt: Dict[str, torch.Tensor],
    sc: Dict,
    n_cams_: int = 10,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Deterministically construct `n_cams_` engineered cameras for a given scenario
    (S0, S1, S2, S3, S4a, S4b, S4c, S5) relative to `gt`.
    Returns arrays: eye (N,3), yaw (N,), pitch (N,), f (N,), lf (N,)."""
    rng = np.random.default_rng(int(seed))
    unit = float(sc["unit"])
    cands = sc["cands"]
    eye0 = gt["t"][0].cpu().numpy().astype(np.float64)
    R0 = gt["R"][0].cpu().numpy().astype(np.float64)
    fwd0 = R0[:, 2]
    right0 = R0[:, 0]
    f0 = float(gt["K"][0, 0, 0])
    yaw0, pitch0 = _angles_from_vec(fwd0)
    focus = sc.get("focus", eye0 + 1.5 * unit * fwd0).astype(np.float64)

    # Estimate reference depth Z along GT forward axis
    z_ref = max(float(np.linalg.norm(focus - eye0)), 0.8 * unit)

    eyes = np.zeros((n_cams_, 3), dtype=np.float64)
    yaws = np.zeros(n_cams_, dtype=np.float64)
    pitches = np.zeros(n_cams_, dtype=np.float64)
    lfs = np.zeros(n_cams_, dtype=np.float64)

    for i in range(n_cams_):
        alpha = (i + 0.5) / max(1, n_cams_)
        if scenario == "S0":
            # Tiny perturbation control around GT
            delta = rng.normal(0.0, 0.025 * unit, size=3)
            eyes[i] = eye0 + delta
            yaws[i] = yaw0 + rng.uniform(-2.0, 2.0) * math.pi / 180.0
            pitches[i] = np.clip(pitch0 + rng.uniform(-2.0, 2.0) * math.pi / 180.0, -0.65, 0.65)
            lfs[i] = rng.uniform(-0.02, 0.02)

        elif scenario == "S1":
            # Strafe + turn while keeping fixation point `p_fix` in view
            p_fix = eye0 + z_ref * fwd0
            sign = -1.0 if (i % 2 == 0) else 1.0
            shift_mag = (0.25 + 0.35 * alpha) * z_ref
            cand_eye = eye0 + sign * shift_mag * right0 + rng.normal(0.0, 0.04 * unit, size=3)
            # Snap to nearest free candidate if available
            idx_near = int(np.argmin(np.linalg.norm(cands - cand_eye.astype(np.float32), axis=1)))
            eyes[i] = cands[idx_near].astype(np.float64)
            y, p = _angles_from_vec(p_fix - eyes[i])
            yaws[i] = y
            pitches[i] = np.clip(p, -0.65, 0.65)
            lfs[i] = rng.uniform(-0.04, 0.04)

        elif scenario == "S2":
            # Near camera with strong view/occlusion change near foreground objects
            near_target = focus + 0.25 * unit * np.array([math.cos(2 * math.pi * alpha), 0.0, math.sin(2 * math.pi * alpha)])
            cand_eye = near_target - 0.55 * unit * fwd0
            idx_near = int(np.argmin(np.linalg.norm(cands - cand_eye.astype(np.float32), axis=1)))
            eyes[i] = cands[idx_near].astype(np.float64)
            y, p = _angles_from_vec(focus - eyes[i])
            yaws[i] = y + rng.uniform(-4.0, 4.0) * math.pi / 180.0
            pitches[i] = np.clip(p + rng.uniform(-4.0, 4.0) * math.pi / 180.0, -0.65, 0.65)
            lfs[i] = 0.0

        elif scenario == "S3":
            # Farther camera viewing a large shared surface region
            far_target = focus
            cand_eye = far_target - 1.35 * z_ref * fwd0 + ((alpha - 0.5) * 0.4 * unit) * right0
            idx_near = int(np.argmin(np.linalg.norm(cands - cand_eye.astype(np.float32), axis=1)))
            eyes[i] = cands[idx_near].astype(np.float64)
            y, p = _angles_from_vec(far_target - eyes[i])
            yaws[i] = y
            pitches[i] = np.clip(p, -0.65, 0.65)
            lfs[i] = rng.uniform(-0.04, 0.04)

        elif scenario == "S4a":
            # Focal length change only (eye and orientation fixed)
            eyes[i] = eye0
            yaws[i] = yaw0
            pitches[i] = pitch0
            sign = -1.0 if (i % 2 == 0) else 1.0
            lfs[i] = sign * (0.25 + 0.25 * alpha)

        elif scenario == "S4b":
            # Dolly-zoom: move along forward axis and scale focal length so reference depth Z stays framed
            m = (-0.35 + 0.65 * alpha) * min(0.6 * z_ref, 0.5 * unit)
            m = float(np.clip(m, -0.4 * z_ref, 0.4 * z_ref))
            eyes[i] = eye0 + m * fwd0
            yaws[i] = yaw0
            pitches[i] = pitch0
            lfs[i] = math.log(max(1.0 - m / z_ref, 0.35))

        elif scenario == "S4c":
            # Dolly-zoom + lateral strafe + small yaw change
            m = (-0.25 + 0.50 * alpha) * min(0.5 * z_ref, 0.45 * unit)
            sign = -1.0 if (i % 2 == 0) else 1.0
            eyes[i] = eye0 + m * fwd0 + sign * (0.18 * unit) * right0
            yaws[i] = yaw0 + sign * 4.0 * math.pi / 180.0
            pitches[i] = pitch0
            lfs[i] = math.log(max(1.0 - m / z_ref, 0.40))

        elif scenario == "S5":
            # Large yaw rotations around GT eye
            yaw_steps = [20.0, 35.0, 50.0, 70.0, 90.0]
            deg = yaw_steps[i % len(yaw_steps)]
            sign = -1.0 if ((i // len(yaw_steps)) % 2 == 0) else 1.0
            eyes[i] = eye0
            yaws[i] = yaw0 + sign * math.radians(deg)
            pitches[i] = np.clip(pitch0 + rng.uniform(-8.0, 8.0) * math.pi / 180.0, -0.65, 0.65)
            lfs[i] = 0.0

        else:
            raise ValueError(f"Unknown scenario '{scenario}'")

    fs = f0 * np.exp(lfs)
    return dict(
        eye=eyes.astype(np.float32),
        yaw=yaws.astype(np.float32),
        pitch=pitches.astype(np.float32),
        f=fs.astype(np.float32),
        lf=lfs.astype(np.float32),
    )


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
        ok = _pre_ok(c, sc).nonzero()[:, 0]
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