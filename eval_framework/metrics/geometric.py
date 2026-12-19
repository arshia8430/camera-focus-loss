"""Geometric / camera-based metrics delegating directly to `losses.py`."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from eval_framework.metrics.base import BaseMetric, MetricContext, MetricResult, MetricSpec
from eval_framework.registry import register_metric

# Maps canonical framework metric names to default `losses.LOSSES` keys.
GEOMETRIC_ALIAS_TO_LOSS_KEY = {
    "Hard": "Hard(zf=1)",
    "Soft": "Soft(zf=1,s=4)",
    "SoftGrid": "SoftGrid(zf=1,s=4,r=48)",
    "SE3-geo": "SE3-geo",
    "Dir-only": "Dir-only",
    "Ray-Plucker": "Ray-Plucker",
    "DenseRay": "DenseRay",
    "Reprojection Error": "Reproj-px",
    "P-MSE": "P-MSE",
}

_GEOMETRIC_DOCS: Dict[str, Dict[str, str]] = {
    "Hard": {
        "assumptions": "Pinhole camera with fixed principal point; compares 4 corner focus points at zf=1.",
        "limitations": "Ignores scene depth, occlusion, and appearance; depends on reference depth zf.",
    },
    "Soft": {
        "assumptions": "Adds Gaussian-weighted ray direction difference (sigma=4) to 4 corner focus points.",
        "limitations": "Camera-parameter only; large sigma approaches Dir-only and weakens translation sensitivity.",
    },
    "SoftGrid": {
        "assumptions": "Gaussian-weighted 5x5 pixel neighborhood around each image corner (rho=48, sigma=4, zf=1).",
        "limitations": "Default grid extrapolates rays beyond image borders; ignores actual scene geometry.",
    },
    "SE3-geo": {
        "assumptions": "Combines Euclidean translation norm, geodesic SO(3) angle (rad), and |log focal|.",
        "limitations": "Parameter-space metric with equal weighting across metres, radians, and log-focal.",
    },
    "Dir-only": {
        "assumptions": "Compares unit world-space directions of the 4 corner rays only.",
        "limitations": "Zero sensitivity to camera translation; cannot recover camera center alone.",
    },
    "Ray-Plucker": {
        "assumptions": "Compares Plücker ray directions and moments across a 6x6 pixel grid.",
        "limitations": "Purely geometric; moment term scales with scene coordinate origin distance.",
    },
    "DenseRay": {
        "assumptions": "Compares Plücker ray directions and moments across a 16x16 dense pixel grid.",
        "limitations": "Purely geometric; heavier memory/compute than 4-corner rays without modeling visibility.",
    },
    "Reprojection Error": {
        "assumptions": "Mean squared 2D pixel reprojection error (normalized by IMG^2) over 512 sampled 3D scene points.",
        "limitations": "Requires 3D scene points (`pts`); does not account for occlusion or out-of-frustum clamping.",
    },
    "P-MSE": {
        "assumptions": "MSE over [t, sign-aligned quaternion, fx/IMG, fy/IMG].",
        "limitations": "Pure camera-parameter baseline; mixes spatial and dimensionless quaternion units.",
    },
}


def resolve_loss_key(name: str) -> str:
    """Map a framework geometric metric name (or exact losses.LOSSES key) to `losses.LOSSES`."""
    if name in GEOMETRIC_ALIAS_TO_LOSS_KEY:
        return GEOMETRIC_ALIAS_TO_LOSS_KEY[name]
    norm = name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    for alias, key in GEOMETRIC_ALIAS_TO_LOSS_KEY.items():
        if alias.lower().replace("_", "").replace("-", "").replace(" ", "") == norm:
            return key
    if norm in {"reprojpx", "reproj", "reprojection"}:
        return "Reproj-px"
    if norm in {"rayplucker", "plucker"}:
        return "Ray-Plucker"
    return name


def camera_loss_in_metres(fn, candidate, target, ctx, unit):
    """Keep focus depth, direction weight and translations in common physical units."""
    unit = float(unit)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Scene units per metre must be finite and positive")
    candidate = {**candidate, "t": candidate["t"] / unit}
    target = {**target, "t": target["t"] / unit}
    loss_ctx = {**(ctx or {})}
    if loss_ctx.get("pts") is not None:
        # A common scene origin also makes Plücker moments comparable across scene layouts.
        points = loss_ctx["pts"] / unit
        center = points.mean(dim=-2)
        candidate["t"] = candidate["t"] - center
        target["t"] = target["t"] - center
        loss_ctx["pts"] = points - center[..., None, :]
    return fn(candidate, target, loss_ctx)


class GeometricLossMetric(BaseMetric):
    """Evaluates any camera loss registered in `losses.LOSSES` without duplicating formulas."""

    def __init__(self, display_name: str, loss_key: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.loss_key = loss_key or resolve_loss_key(display_name)
        doc = _GEOMETRIC_DOCS.get(
            display_name,
            {
                "assumptions": f"Delegates directly to losses.LOSSES['{self.loss_key}'].",
                "limitations": "Purely geometric camera-pair loss; ignores scene appearance and occlusion.",
            },
        )
        req = ("cam", "pts") if self.loss_key == "Reproj-px" else ("cam",)
        self.spec = MetricSpec(
            name=display_name,
            category="geometric",
            higher_is_better=False,
            required_inputs=req,
            supports_optimization=True,
            assumptions=doc["assumptions"],
            limitations=doc["limitations"],
        )

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_cam is None or ctx.candidate_cam is None:
            return MetricResult(None, status="unavailable", reason="Camera parameters (K, R, t) are required")
        if self.loss_key == "Reproj-px" and ctx.pts is None:
            return MetricResult(None, status="unavailable", reason="3D scene points (`pts`) unavailable for Reproj-px")

        try:
            import torch
            from config import dev
            from losses import LOSSES
        except Exception as exc:
            return MetricResult(
                None,
                status="unavailable",
                reason=f"PyTorch camera-loss backend unavailable: {type(exc).__name__}: {exc}",
            )

        if self.loss_key not in LOSSES:
            return MetricResult(None, status="unavailable", reason=f"Loss '{self.loss_key}' not registered in losses.LOSSES")

        fn, _ = LOSSES[self.loss_key]

        def to_dev_cam(cam: Dict[str, Any]) -> Dict[str, torch.Tensor]:
            return {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in cam.items()}

        loss_ctx = None
        if ctx.pts is not None:
            pts_t = torch.as_tensor(ctx.pts, dtype=torch.float32, device=dev)
            loss_ctx = {"pts": pts_t}

        with torch.no_grad():
            vals = camera_loss_in_metres(fn, to_dev_cam(ctx.candidate_cam), to_dev_cam(ctx.target_cam), loss_ctx,
                                         ctx.extra.get("unit", 1.0))
        return MetricResult(vals.detach().cpu().numpy().astype(np.float64), status="ok", reason="ok")


def _make_geom_cls(name: str, loss_key: str):
    class _BoundGeometricMetric(GeometricLossMetric):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(display_name=name, loss_key=loss_key, **kwargs)

    _BoundGeometricMetric.__name__ = f"Geometric_{loss_key.replace('-', '_')}"
    return _BoundGeometricMetric


for _name, _key in GEOMETRIC_ALIAS_TO_LOSS_KEY.items():
    aliases = ()
    if _name == "Reprojection Error":
        aliases = ("Reproj-px", "ReprojectionError", "Reproj")
    elif _name == "Ray-Plucker":
        aliases = ("Ray-Plücker", "Plucker")
    register_metric(_name, aliases=aliases)(_make_geom_cls(_name, _key))
