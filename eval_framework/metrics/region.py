"""Region / mask-based metrics reusing `instance_metrics.py` and adding Boundary F-score."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from eval_framework.metrics.base import BaseMetric, MetricContext, MetricResult, MetricSpec
from eval_framework.registry import register_metric
from instance_metrics import instance_overlap


def _binary_boundary(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Extract 1-pixel interior boundary of a 2D boolean foreground mask."""
    if not mask.any():
        return mask
    # Pad with False so objects touching the image border still have boundary pixels.
    # Unknown pixels cannot establish an inside/outside contour.
    padded = np.pad(mask | ~valid, 1, mode="constant", constant_values=False)
    eroded = binary_erosion(padded, structure=np.ones((3, 3), dtype=bool), border_value=0)[1:-1, 1:-1]
    return mask & ~eroded


def instance_boundary_fscore(candidate: np.ndarray, target: np.ndarray, tolerance_px: float = 2.0) -> float:
    """Macro-averaged contour F1 score over shared positive object IDs within `tolerance_px`.

    Follows the same void (-1) and foreground (>0) semantics as `instance_metrics.instance_overlap`.
    Returns NaN when no foreground instances exist in the union of both valid masks.
    """
    cand = np.asarray(candidate)
    tgt = np.asarray(target)
    if cand.ndim != 2 or cand.shape != tgt.shape or not cand.size:
        raise ValueError("Expected two nonempty instance maps with matching (H, W) shapes")
    if cand.dtype.kind not in "iu" or tgt.dtype.kind not in "iu":
        raise TypeError("Instance maps must contain integer labels")
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")
    if any((labels < -1).any() for labels in (cand, tgt)):
        raise ValueError("Instance IDs must be -1, 0, or positive")

    valid = (cand != -1) & (tgt != -1)
    if not valid.any():
        return float("nan")

    cand_masked = np.where(valid, cand, 0)
    tgt_masked = np.where(valid, tgt, 0)
    ids = np.unique(np.concatenate((cand_masked[valid], tgt_masked[valid])))
    fg_ids = ids[ids > 0]
    if len(fg_ids) == 0:
        return float("nan")

    f1_scores = []
    for obj_id in fg_ids:
        b_c = _binary_boundary(cand_masked == obj_id, valid)
        b_t = _binary_boundary(tgt_masked == obj_id, valid)
        n_c, n_t = int(b_c.sum()), int(b_t.sum())
        if n_c == 0 and n_t == 0:
            continue
        if n_c == 0 or n_t == 0:
            f1_scores.append(0.0)
            continue
        dist_to_t = distance_transform_edt(~b_t)
        dist_to_c = distance_transform_edt(~b_c)
        precision = float((dist_to_t[b_c] <= tolerance_px).mean())
        recall = float((dist_to_c[b_t] <= tolerance_px).mean())
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return float(np.mean(f1_scores)) if f1_scores else float("nan")


class _RegionMetricBase(BaseMetric):
    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_masks is None or ctx.candidate_masks is None:
            return MetricResult(None, status="unavailable", reason="2D instance masks not provided by this dataset")
        n = len(ctx.target_masks)
        vals = np.empty(n, dtype=np.float64)
        for i in range(n):
            vals[i] = self._score_pair(ctx.candidate_masks[i], ctx.target_masks[i])
        if np.isnan(vals).all():
            return MetricResult(vals, status="partial", reason="No foreground objects visible in evaluated masks")
        return MetricResult(vals, status="ok", reason="ok")

    def _score_pair(self, cand: np.ndarray, tgt: np.ndarray) -> float:
        raise NotImplementedError


@register_metric("IoU", aliases=["mIoU", "InstanceIoU"])
class IoUMetric(_RegionMetricBase):
    spec = MetricSpec(
        name="IoU",
        category="region",
        higher_is_better=True,
        required_inputs=("masks",),
        supports_optimization=False,
        assumptions="Macro-averaged instance IoU via `instance_metrics.instance_overlap` (0=bg, -1=void, >0=object ID).",
        limitations="Non-differentiable over discrete IDs; requires consistent instance IDs across views.",
    )

    def _score_pair(self, cand: np.ndarray, tgt: np.ndarray) -> float:
        return float(instance_overlap(cand, tgt)["instance_miou"])


@register_metric("Dice", aliases=["InstanceDice"])
class DiceMetric(_RegionMetricBase):
    spec = MetricSpec(
        name="Dice",
        category="region",
        higher_is_better=True,
        required_inputs=("masks",),
        supports_optimization=False,
        assumptions="Macro-averaged instance Dice via `instance_metrics.instance_overlap`.",
        limitations="Non-differentiable over discrete IDs; requires consistent instance IDs across views.",
    )

    def _score_pair(self, cand: np.ndarray, tgt: np.ndarray) -> float:
        return float(instance_overlap(cand, tgt)["instance_dice"])


@register_metric("Micro-IoU", aliases=["InstanceMicroIoU"])
class MicroIoUMetric(_RegionMetricBase):
    spec = MetricSpec(
        name="Micro-IoU",
        category="region",
        higher_is_better=True,
        required_inputs=("masks",),
        supports_optimization=False,
        assumptions="Pixel-count-weighted instance IoU with shared positive object IDs.",
        limitations="Large visible objects contribute more than small ones.",
    )

    def _score_pair(self, cand: np.ndarray, tgt: np.ndarray) -> float:
        return float(instance_overlap(cand, tgt)["instance_micro_iou"])


@register_metric("Boundary F-score", aliases=["BoundaryFScore", "BF", "BoundaryF1"])
class BoundaryFScoreMetric(_RegionMetricBase):
    spec = MetricSpec(
        name="Boundary F-score",
        category="region",
        higher_is_better=True,
        required_inputs=("masks",),
        supports_optimization=False,
        assumptions="Macro-averaged contour F1 across shared object IDs within boundary pixel tolerance.",
        limitations="Non-differentiable; sensitive to boundary discretization and tolerance radius.",
    )

    def __init__(self, tolerance_px: float = 2.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tolerance_px = float(tolerance_px)

    def _score_pair(self, cand: np.ndarray, tgt: np.ndarray) -> float:
        return instance_boundary_fscore(cand, tgt, tolerance_px=self.tolerance_px)
