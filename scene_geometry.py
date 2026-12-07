"""Numpy-only geometry for InteriorGS scenes (no torch / pytorch3d / gsplat), so it can be tested on CPU.

Per (scene, room) it builds
  * a proxy triangle mesh : walls (doors / passages cut out, windows closed), floor + ceiling slabs of all rooms,
                            one convex hull per labelled object (labels.json bounding boxes),
  * a focus object inside the room, free standing positions ("cands"), surface points, object AABBs,
all expressed in the *normalised y-up frame* used by exp8 / synth_scene.py:
        N = ((RC @ X) - c_y) * unit          X = original frame (metres, z up),  RC = z-up -> y-up rotation
"""
from __future__ import annotations

import json
import os
import zlib
from typing import Dict, List, Optional

import numpy as np
import shapely
import trimesh
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from scipy.spatial import cKDTree

RC = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)   # (x, y, z-up) -> (x, z, -y): proper rotation, det = +1

UNIT = 0.45                      # scene units per metre (FIXED, so all scenes share the scale the losses were tuned at)
NORM_RAD = 2.0                   # radius of the local region in scene units (= bmvs_rad of config.py)
R_LOCAL = NORM_RAD / UNIT        # radius of the local region around the focus object [m]
EYE_H = (1.30, 1.65)             # eye height above the floor [m]
CLEARANCES = (0.35, 0.25, 0.15)  # clearance of standing positions from surfaces / objects [m]
MIN_CANDS = 300                  # a (scene, room) needs at least this many standing positions around its focus object
GRID_STEP = 0.10                 # [m]
CUT_TYPES = ("DOOR", "HOLE")     # openings that are cut out of the walls (WINDOW stays closed: nothing behind it)
# labels that are NOT turned into obstacles / focus objects (they are walls, openings or flat covers); check the label
# vocabulary of your scenes with `python build_index.py --inspect <scene_dir>` and edit if needed.
EXCLUDE_LAST = ("wall", "floor", "ceiling", "door", "window", "curtain", "opening", "doorway", "rug", "carpet")
EXCLUDE_PHRASE = ("door frame", "window frame", "door opening")      # an excluded label = its LAST word (so "floor lamp" stays)
EXCLUDE_LABEL = EXCLUDE_LAST + EXCLUDE_PHRASE                        # (kept for printing)
OBJ_VOL = (0.05, 12.0)           # focus objects: bounding-box volume range [m^3] (cups, fruit, plates are too small)
OBJ_MIN_MAXDIM = 0.35            # focus objects: longest box side at least this [m]
OBJ_MAX_BOTTOM = 1.2             # focus objects: box bottom at most this high [m] (no chandeliers / ceiling lights)
OBJ_MAX_H = 2.8                  # skip boxes taller than this (structural elements)


# ---------------------------------------------------------------------------------------------------------------------
# shell: walls with openings, floor, ceiling
# ---------------------------------------------------------------------------------------------------------------------
def _wall_box(w: dict) -> trimesh.Trimesh:
    p = np.asarray(w["location"], float)
    p0, p1 = p[0][:2], p[-1][:2]
    d = p1 - p0
    t, h = float(w["thickness"]), float(w["height"])
    b = trimesh.creation.box(extents=[np.linalg.norm(d) + t, t, h])      # +t closes the corner notches
    M = trimesh.transformations.rotation_matrix(np.arctan2(d[1], d[0]), [0, 0, 1])
    M[:3, 3] = [*(0.5 * (p0 + p1)), 0.5 * h]
    b.apply_transform(M)
    return b


def _hole_prism(hole: dict, margin: float = 0.02) -> Optional[trimesh.Trimesh]:
    P = np.asarray(hole["profile"], float)                    # (n, 3): x, y, z
    xy = P[:, :2]
    c = xy.mean(0)
    u = np.linalg.svd(xy - c)[2][0]
    if np.ptp(xy @ u) < 1e-6:
        return None
    s = (xy - c) @ u
    poly = Polygon(np.c_[s, P[:, 2]]).buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        return None
    t = float(hole["thickness"]) + 2 * margin + 0.02
    prism = trimesh.creation.extrude_polygon(poly, t)
    prism.apply_translation([0, 0, -t / 2])
    X, Y = np.array([u[0], u[1], 0.0]), np.array([0.0, 0.0, 1.0])
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = X, Y, np.cross(X, Y), [c[0], c[1], 0.0]
    prism.apply_transform(M)
    return prism


def build_shell(S: dict):
    H = max(float(w["height"]) for w in S["walls"])
    walls = trimesh.boolean.union([_wall_box(w) for w in S["walls"]], engine="manifold")
    cuts = [p for h in S["holes"] if h.get("type") in CUT_TYPES for p in [_hole_prism(h)] if p is not None]
    if cuts:
        walls = trimesh.boolean.difference([walls] + cuts, engine="manifold")
    polys = [Polygon(np.asarray(r["profile"], float)[:, :2]).buffer(0) for r in S["rooms"]]
    U = unary_union(polys)
    geoms = list(U.geoms) if isinstance(U, MultiPolygon) else [U]
    slabs = []
    for g in geoms:
        fl = trimesh.creation.extrude_polygon(g, 0.1); fl.apply_translation([0, 0, -0.1])
        ce = trimesh.creation.extrude_polygon(g, 0.1); ce.apply_translation([0, 0, H])
        slabs += [fl, ce]
    return trimesh.util.concatenate([walls] + slabs), U, polys, H


# ---------------------------------------------------------------------------------------------------------------------
# labels.json -> list of {label, corners (8,3)}
# ---------------------------------------------------------------------------------------------------------------------
def _points(v) -> Optional[np.ndarray]:
    """Try to read `v` as the corners of a 3D box: list of >=4 points ({x,y,z} dicts or [x,y,z] lists), or {min, max}."""
    try:
        if isinstance(v, dict):
            if "min" in v and "max" in v:
                lo, hi = np.asarray(v["min"], float), np.asarray(v["max"], float)
                return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            v = v.get("corners") or v.get("points")
        if not isinstance(v, (list, tuple)) or len(v) < 4:
            return None
        P = np.asarray([[p["x"], p["y"], p["z"]] if isinstance(p, dict) else list(p) for p in v], float)
        return P if P.ndim == 2 and P.shape[1] == 3 and np.isfinite(P).all() else None
    except Exception:
        return None


_NOT_BOX_KEYS = ("room_box",)          # boxes of rooms, not of objects


def key_summary(L, n_examples: int = 1) -> str:
    """Histogram of key sets in a raw labels.json (for diagnosing an unknown format)."""
    import collections
    if isinstance(L, dict):
        L = L.get("objects") or L.get("labels") or list(L.values())
    groups = collections.defaultdict(list)
    for o in L:
        groups[tuple(sorted(o.keys())) if isinstance(o, dict) else ("<" + type(o).__name__ + ">",)].append(o)
    lines = []
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {len(v):5d} x keys {list(k)}   e.g. {json.dumps(v[0])[:260]}")
    return "\n".join(lines)


def parse_labels(L) -> List[dict]:
    """Objects with a readable 3D box. Entries without a box (structural items, rooms, ...) are skipped; raises only
    when NO entry has a box, with a summary of what the file contains."""
    raw = L
    if isinstance(L, dict):
        L = L.get("objects") or L.get("labels") or list(L.values())
    out = []
    for o in L:
        if not isinstance(o, dict):
            continue
        P = None
        for k in ("bounding_box", "bbox", "box", "obb", "aabb", "box3d"):
            if k in o:
                P = _points(o[k])
                break
        if P is None:
            for k, v in o.items():
                if k not in _NOT_BOX_KEYS and k not in ("ins_id", "label", "category"):
                    P = _points(v)
                    if P is not None:
                        break
        if P is not None:
            out.append(dict(label=str(o.get("label", o.get("category", "object"))), corners=P))
    if not out:
        raise KeyError("labels.json: no entry with a readable 3D box. Key sets found:\n" + key_summary(raw))
    return out


def keep_object(o: dict) -> bool:
    lab = o["label"].lower().replace("_", " ").strip()
    if (lab.split() and lab.split()[-1] in EXCLUDE_LAST) or any(p in lab for p in EXCLUDE_PHRASE):
        return False
    ext = o["corners"].max(0) - o["corners"].min(0)
    return bool(ext[2] >= 0.05 and ext[2] <= OBJ_MAX_H and ext[0] > 0.03 and ext[1] > 0.03)


# ---------------------------------------------------------------------------------------------------------------------
# frame helpers
# ---------------------------------------------------------------------------------------------------------------------
def to_norm(X, c_y, unit):
    return ((np.asarray(X, float) @ RC.T) - c_y) * unit


def to_orig(N, c_y, unit):
    return (np.asarray(N, float) / unit + c_y) @ RC


def inside_walkable(g: Dict, eye_n: np.ndarray) -> np.ndarray:
    """(B,) bool: eye (normalised frame) lies above a room polygon and between floor and ceiling."""
    X = to_orig(np.atleast_2d(eye_n), g["c_y"], g["unit"])
    return shapely.contains_xy(g["walk"], X[:, 0], X[:, 1]) & (X[:, 2] > 0.3) & (X[:, 2] < g["H"] - 0.1)


# ---------------------------------------------------------------------------------------------------------------------
# free standing positions
# ---------------------------------------------------------------------------------------------------------------------
def free_candidates(pts_z: np.ndarray, room: Polygon, focus_xy: np.ndarray, r_local: float, rng) -> Optional[np.ndarray]:
    obst = pts_z[pts_z[:, 2] > 0.10]
    tree3 = cKDTree(obst)
    low = obst[obst[:, 2] < EYE_H[1]]
    tree2 = cKDTree(low[:, :2]) if len(low) else None
    x0, y0, x1, y1 = room.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, GRID_STEP), np.arange(y0, y1, GRID_STEP))
    G = np.c_[xs.ravel(), ys.ravel()]
    G = G[shapely.contains_xy(room, G[:, 0], G[:, 1]) & (np.linalg.norm(G - focus_xy, axis=1) <= r_local)]
    if len(G) == 0:
        return None
    for clear in CLEARANCES:
        eyes = np.c_[G, rng.uniform(*EYE_H, size=len(G))]
        ok = tree3.query(eyes)[0] >= clear
        if tree2 is not None:
            ok &= tree2.query(eyes[:, :2])[0] >= clear
        if int(ok.sum()) >= MIN_CANDS:
            c = eyes[ok]
            return c[rng.choice(len(c), 4000, replace=False)] if len(c) > 4000 else c
    return None


# ---------------------------------------------------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------------------------------------------------
def load_scene_files(root: str):
    S = json.load(open(os.path.join(root, "structure.json")))
    L = parse_labels(json.load(open(os.path.join(root, "labels.json"))))
    return S, L


def prepare(root: str, room_idx: int, unit: float = UNIT, r_local: float = R_LOCAL) -> Dict:
    """Deterministic in (root, room_idx). Raises RuntimeError when the room is unusable."""
    S, L = load_scene_files(root)
    shell, U, polys, H = build_shell(S)
    room = polys[room_idx]
    objs = [o for o in L if keep_object(o)]
    hulls, boxes = [], []
    for o in objs:
        try:
            hulls.append(trimesh.convex.convex_hull(o["corners"]))
            boxes.append(np.stack([o["corners"].min(0), o["corners"].max(0)]))
        except Exception:
            hulls.append(None); boxes.append(None)
    good = [i for i, h in enumerate(hulls) if h is not None]
    mesh_z = trimesh.util.concatenate([shell] + [hulls[i] for i in good])
    rng = np.random.default_rng(zlib.crc32(f"{os.path.basename(root.rstrip('/'))}/{room_idx}".encode()))
    pts_z, _ = trimesh.sample.sample_surface(mesh_z, 200_000, seed=int(rng.integers(1 << 31)))

    elig = []
    for i in good:
        c = boxes[i].mean(0)
        vol = float(np.prod(boxes[i][1] - boxes[i][0]))
        big = float((boxes[i][1] - boxes[i][0]).max())
        if (room.contains(Point(c[0], c[1])) and OBJ_VOL[0] <= vol <= OBJ_VOL[1] and big >= OBJ_MIN_MAXDIM
                and boxes[i][0][2] <= OBJ_MAX_BOTTOM):
            elig.append(i)
    rng.shuffle(elig)
    focus_i, cands_z = None, None
    for i in elig:
        c = boxes[i].mean(0)
        cz = free_candidates(pts_z, room, c[:2], r_local, rng)
        if cz is not None:
            focus_i, cands_z = i, cz
            break
    if focus_i is None:
        raise RuntimeError(f"{root} room {room_idx}: no focus object with >= {MIN_CANDS} free standing positions")

    fc = boxes[focus_i].mean(0)
    c_y = RC @ np.array([fc[0], fc[1], 1.5])                 # region centre (y-up metres)
    N = lambda X: to_norm(X, c_y, unit)
    V = N(mesh_z.vertices).astype(np.float32)
    P = N(pts_z).astype(np.float32)
    near = np.linalg.norm(P, axis=1) <= r_local * unit
    sel = P[near] if near.sum() >= 2048 else P
    pts = sel[rng.permutation(len(sel))[:2048]]
    aabbs = []
    for i in good:
        c8 = N(np.array([[x, y, z] for x in boxes[i][:, 0] for y in boxes[i][:, 1] for z in boxes[i][:, 2]]))
        aabbs.append(np.stack([c8.min(0), c8.max(0)]))
    fb = N(np.array([[x, y, z] for x in boxes[focus_i][:, 0] for y in boxes[focus_i][:, 1] for z in boxes[focus_i][:, 2]]))
    return dict(V=V, F=np.asarray(mesh_z.faces, np.int64), cands=N(cands_z).astype(np.float32),
                focus=N(fc).astype(np.float32), focus_box=np.stack([fb.min(0), fb.max(0)]).astype(np.float32),
                focus_label=objs[focus_i]["label"], pts=pts.astype(np.float32), tree_pts=P,
                aabbs=np.asarray(aabbs, np.float32).reshape(-1, 2, 3), floor_y=float(N(np.array([0.0, 0.0, 0.0]))[1]),
                c_y=c_y, unit=float(unit), walk=U, H=float(H), room_area=float(room.area), n_objects=len(good))