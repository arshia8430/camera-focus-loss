"""Depth-confirmed shared surface and screen-space correspondence references."""
from __future__ import annotations

import numpy as np

from experiments.perturbations import cam_to_numpy


def depth_view_reference(candidate, target, candidate_depth, target_depth, unit=1.0, camera_size=224):
    """Return mutually visible and aligned pixel fractions using axial depth in metres.

    Both directions must agree. Each source pixel is unprojected into world space,
    projected into the other view and verified against its z-buffer. Alignment
    additionally requires a displacement within 5% of the image diagonal.
    """
    a, b = cam_to_numpy(candidate), cam_to_numpy(target)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Scene units per metre must be finite and positive")
    if candidate_depth.shape != target_depth.shape or candidate_depth.ndim != 3:
        raise ValueError("Depth maps must have equal (B,H,W) shapes")
    _, height, width = candidate_depth.shape
    y, x = np.indices((height, width))
    pixels = np.stack([(x + 0.5) * camera_size / width - 0.5,
                       (y + 0.5) * camera_size / height - 0.5, np.ones_like(x)], -1)
    pixel_xy = np.stack([x + 0.5, y + 0.5], -1)
    diagonal = np.hypot(width, height)

    def direction(src, depths, dst, other):
        result = np.full((len(depths), 5), np.nan)
        for i, depth in enumerate(depths):
            valid = np.isfinite(depth) & (depth > 0)
            if not valid.any():
                continue
            rays = pixels[valid] @ np.linalg.inv(src["K"][i]).T
            world = (rays * depth[valid, None] * unit) @ src["R"][i].T + src["t"][i]
            local = (world - dst["t"][i]) @ dst["R"][i]
            z = local[:, 2] / unit
            proj = local @ dst["K"][i].T
            uv = np.divide(proj[:, :2], proj[:, 2:], out=np.zeros_like(proj[:, :2]),
                           where=proj[:, 2:] > 1e-8)
            uv = (uv + 0.5) * [width / camera_size, height / camera_size]
            inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                      & (uv[:, 1] >= 0) & (uv[:, 1] < height))
            u = np.clip(np.floor(uv[:, 0]), 0, width - 1).astype(int)
            v = np.clip(np.floor(uv[:, 1]), 0, height - 1).astype(int)
            hit_depth = other[i, v, u]
            visible = inside & np.isfinite(hit_depth) & (hit_depth > 0)
            visible &= np.abs(z - hit_depth) <= np.maximum(0.02, 0.03 * hit_depth)
            displacement = np.linalg.norm(uv - pixel_xy[valid], axis=1) / diagonal
            error = np.where(visible, np.minimum(displacement, 1.0), 1.0)
            result[i] = (visible.mean(), (visible & (displacement <= 0.05)).mean(),
                         (visible & (displacement <= 0.02)).mean(), (visible & (displacement <= 0.10)).mean(),
                         error.mean())
        return result

    forward = direction(a, candidate_depth, b, target_depth)
    reverse = direction(b, target_depth, a, candidate_depth)
    scores = np.minimum(forward, reverse)
    return {"surface_overlap": scores[:, 0], "depth_alignment": scores[:, 1],
            "depth_alignment_2pct": scores[:, 2], "depth_alignment_10pct": scores[:, 3],
            "depth_correspondence_error": np.maximum(forward[:, 4], reverse[:, 4])}
