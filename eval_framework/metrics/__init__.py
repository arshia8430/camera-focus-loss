"""Metric package initialization and factory helpers."""
from __future__ import annotations

from typing import List

from eval_framework.config import EvalConfig
from eval_framework.metrics.base import BaseMetric
from eval_framework.metrics.geometric import GeometricLossMetric, resolve_loss_key
from eval_framework.metrics.image import MSEMetric, MSSSIMMetric, PSNRMetric, SSIMMetric
from eval_framework.metrics.perceptual import (
    CLIPMetric,
    ClipstralMetric,
    DINOv2Metric,
    DINOv3Metric,
    LPIPSMetric,
    PerceptionEncoderMetric,
    SigLIP2Metric,
)
from eval_framework.metrics.region import BoundaryFScoreMetric, DiceMetric, IoUMetric, MicroIoUMetric
from eval_framework.registry import METRIC_REGISTRY


def build_selected_metrics(cfg: EvalConfig) -> List[BaseMetric]:
    """Instantiate all metrics selected in `cfg.metrics` in category order."""
    selected: List[BaseMetric] = []
    seen = set()
    ckpts = cfg.metrics.checkpoints

    def add_metric(metric: BaseMetric, category: str) -> None:
        if metric.spec.category != category:
            raise ValueError(f"{metric.spec.name} belongs to {metric.spec.category}, not {category}")
        if metric.spec.name not in seen:
            seen.add(metric.spec.name)
            selected.append(metric)

    for name in cfg.metrics.geometric:
        if METRIC_REGISTRY.has(name):
            add_metric(METRIC_REGISTRY.get(name)(), "geometric")
        else:
            # Allow any arbitrary `losses.LOSSES` key such as Soft(zf=2,s=8).
            add_metric(GeometricLossMetric(display_name=name, loss_key=resolve_loss_key(name)), "geometric")

    for name in cfg.metrics.image:
        add_metric(METRIC_REGISTRY.get(name)(), "image")

    ckpt_map = {
        "LPIPS": ckpts.lpips_net,
        "DINOv2": ckpts.dinov2,
        "DINOv3": ckpts.dinov3,
        "CLIP": ckpts.clip,
        "SigLIP 2": ckpts.siglip2,
        "Perception Encoder": ckpts.perception_encoder,
    }
    for name in cfg.metrics.perceptual:
        canonical = METRIC_REGISTRY.resolve_name(name)
        cls = METRIC_REGISTRY.get(canonical)
        if canonical == "Clipstral":
            add_metric(cls(checkpoint=ckpts.clipstral, revision=ckpts.clipstral_revision,
                           image_size=ckpts.clipstral_image_size), "perceptual")
        else:
            add_metric(cls(checkpoint=ckpt_map.get(canonical)), "perceptual")

    for name in cfg.metrics.region:
        canonical = METRIC_REGISTRY.resolve_name(name)
        cls = METRIC_REGISTRY.get(canonical)
        if canonical == "Boundary F-score":
            add_metric(cls(tolerance_px=cfg.metrics.boundary_tolerance_px), "region")
        else:
            add_metric(cls(), "region")

    return selected


__all__ = [
    "BaseMetric",
    "build_selected_metrics",
    "GeometricLossMetric",
    "MSEMetric",
    "PSNRMetric",
    "SSIMMetric",
    "MSSSIMMetric",
    "LPIPSMetric",
    "DINOv2Metric",
    "DINOv3Metric",
    "CLIPMetric",
    "ClipstralMetric",
    "SigLIP2Metric",
    "PerceptionEncoderMetric",
    "IoUMetric",
    "DiceMetric",
    "MicroIoUMetric",
    "BoundaryFScoreMetric",
]
