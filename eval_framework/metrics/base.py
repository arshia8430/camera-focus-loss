"""Common metric interfaces, metadata specifications, and availability results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MetricSpec:
    """Self-describing metadata for one camera-view similarity metric."""

    name: str
    category: str  # "geometric" | "image" | "perceptual" | "region"
    higher_is_better: bool
    required_inputs: Tuple[str, ...]
    supports_optimization: bool
    assumptions: str
    limitations: str
    aliases: Tuple[str, ...] = ()


@dataclass
class MetricContext:
    """Inputs supplied to metric evaluation for a batch of (target, candidate) view pairs."""

    dataset_name: str
    scene_id: Any
    target_cam: Optional[Dict[str, Any]] = None
    candidate_cam: Optional[Dict[str, Any]] = None
    target_rgb: Optional[np.ndarray] = None  # (B, H, W, 3) uint8
    candidate_rgb: Optional[np.ndarray] = None  # (B, H, W, 3) uint8
    target_masks: Optional[np.ndarray] = None  # (B, H, W) int32
    candidate_masks: Optional[np.ndarray] = None  # (B, H, W) int32
    pts: Optional[Any] = None  # (M, 3) 3D scene points
    cache: Optional[Any] = None
    tag: str = "eval"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricResult:
    """Evaluation output with explicit status so unavailable metrics are never fabricated."""

    values: Optional[np.ndarray]
    status: str = "ok"  # "ok" | "partial" | "unavailable"
    reason: str = "ok"


class BaseMetric:
    """Abstract base class for all camera-view similarity metrics."""

    spec: MetricSpec

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        raise NotImplementedError

    def rgb_objective(self, device):
        """Return a differentiable minimization loss over (candidate, target) RGB tensors."""
        raise NotImplementedError
