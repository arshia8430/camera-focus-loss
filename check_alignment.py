"""MUST be run once before any experiment: overlays the depth edges of the proxy mesh on the 3DGS render.
If red edges follow walls / furniture edges of the RGB image, frames, handedness and camera convention are right.
Mirrored image, wrong height or shifted walls => fix scene_geometry.RC (e.g. flip x) before trusting any result.
   python check_alignment.py --seed 10 --n 6 --out align.png
"""
import argparse
import numpy as np
import torch
from PIL import Image
from config import IMG
from synth_scene import make_scene, sample_gt, render_batch, _rasterizer, to_p3d
from utils import cat_cams

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=10)
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--out", default="align.png")
a = ap.parse_args()
sc = make_scene(a.seed)
print("scene", sc["spec"], "| standing positions", len(sc["cands"]), "| objects", len(sc["aabbs"]))
rng = np.random.default_rng(0)
cams = cat_cams([sample_gt(rng, sc) for _ in range(a.n)])
rgb, mask = render_batch(sc["mesh"], cams)
z = _rasterizer(sc["mesh"].extend(a.n), cameras=to_p3d(cams)).zbuf[..., 0].cpu().numpy()
rows = []
for k in range(a.n):
    img = (rgb[k].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    d = z[k]
    h = np.zeros_like(d, bool)
    dz = np.abs(np.diff(d, axis=1)) > 0.08 * np.maximum(d[:, 1:], 1e-6)
    h[:, 1:] |= dz
    dz = np.abs(np.diff(d, axis=0)) > 0.08 * np.maximum(d[1:], 1e-6)
    h[1:] |= dz
    h |= (d <= 0)
    ov = img.copy(); ov[h] = (255, 0, 0)
    rows.append(np.concatenate([img, ov], 1))
Image.fromarray(np.concatenate(rows, 0)).save(a.out)
print("coverage of the 3DGS renders (mean alpha>0.5):", float(mask.mean()), "->", a.out)
