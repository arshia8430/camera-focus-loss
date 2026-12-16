"""Configuration schema, YAML/JSON loading, and reproducibility serialization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetOptions:
    """Dataset-specific selection and sampling options."""

    scenes: List[int] = field(default_factory=lambda: [10, 11, 12, 13, 14])
    n_pairs_per_scene: int = 24
    perturbation_scales: List[float] = field(default_factory=lambda: [0.15, 0.35, 0.65, 1.0])
    # Optional path / mode overrides for external datasets (e.g. InteriorGS).
    root: Optional[str] = None
    mode: str = "auto"  # "auto" | "prerendered" | "live"
    split: str = "test"


@dataclass
class CheckpointsConfig:
    """Configurable pretrained checkpoints for perceptual metrics."""

    lpips_net: str = "vgg"
    dinov2: str = "facebook/dinov2-base"
    dinov3: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    clip: str = "openai/clip-vit-base-patch32"
    siglip2: str = "google/siglip2-base-patch16-224"
    perception_encoder: str = "PE-Core-B16-224"


@dataclass
class MetricsSelection:
    """Selective execution configuration for all four metric categories."""

    geometric: List[str] = field(
        default_factory=lambda: [
            "Hard",
            "Soft",
            "SoftGrid",
            "SE3-geo",
            "Dir-only",
            "Ray-Plucker",
            "DenseRay",
            "Reprojection Error",
        ]
    )
    image: List[str] = field(default_factory=lambda: ["MSE", "PSNR", "SSIM", "MS-SSIM"])
    perceptual: List[str] = field(
        default_factory=lambda: ["LPIPS", "DINOv2", "DINOv3", "CLIP", "SigLIP 2", "Perception Encoder"]
    )
    region: List[str] = field(default_factory=lambda: ["IoU", "Dice", "Boundary F-score"])
    boundary_tolerance_px: float = 2.0
    checkpoints: CheckpointsConfig = field(default_factory=CheckpointsConfig)


@dataclass
class SensitivityConfig:
    """Controlled single-factor perturbation sweep configuration."""

    enabled: bool = True
    n_anchors_per_scene: int = 2
    trans_steps_m: List[float] = field(default_factory=lambda: [0.05, 0.15, 0.35, 0.70, 1.20])
    rot_steps_deg: List[float] = field(default_factory=lambda: [2.0, 5.0, 12.0, 25.0, 45.0])
    focal_ratios: List[float] = field(default_factory=lambda: [0.60, 0.80, 0.90, 1.10, 1.25, 1.50])


@dataclass
class SeparabilityConfig:
    """Configuration for testing whether metrics separate similar vs. different views."""

    enabled: bool = True
    positive_miou_min: float = 0.35
    negative_miou_max: float = 0.10
    # Fallback geometric criteria when instance masks are unavailable on a dataset.
    positive_rot_deg_max: float = 12.0
    positive_trans_m_max: float = 0.45
    negative_rot_deg_min: float = 35.0
    negative_trans_m_min: float = 1.20


@dataclass
class EvaluationConfig:
    """Settings for statistical, correlation, sensitivity, and separability evaluation."""

    max_samples: Optional[int] = None
    correlations: bool = True
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    separability: SeparabilityConfig = field(default_factory=SeparabilityConfig)
    top_k: int = 10
    outlier_z_thresh: float = 2.5
    reference_pose_metric: str = "SE3-geo"


@dataclass
class OptimizationConfig:
    """Camera optimization experiment settings."""

    enabled: bool = True
    metrics: List[str] = field(default_factory=lambda: ["Hard", "Soft", "SoftGrid", "P-MSE", "SE3-geo"])
    max_samples: Optional[int] = 10
    steps: int = 300
    lr: float = 0.05
    snap_every: int = 50
    allow_differentiable_image: bool = False


@dataclass
class VisualizationConfig:
    """Visual comparison cards and analytical plot settings."""

    enabled: bool = True
    num_samples: int = 5
    include_trajectory_gif: bool = True
    dpi: int = 150


@dataclass
class EvalConfig:
    """Top-level configuration for the camera similarity evaluation pipeline."""

    seed: int = 0
    image_size: int = 224
    output_dir: str = "results/eval_benchmark"
    cache_dir: Optional[str] = None
    cache_enabled: bool = True
    datasets: List[str] = field(default_factory=lambda: ["synth"])
    dataset_options: Dict[str, DatasetOptions] = field(
        default_factory=lambda: {
            "synth": DatasetOptions(),
            "hssd": DatasetOptions(scenes=[10, 11, 12], n_pairs_per_scene=16),
            "intergs": DatasetOptions(scenes=[0, 1, 2], n_pairs_per_scene=16, root=None),
        }
    )
    metrics: MetricsSelection = field(default_factory=MetricsSelection)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    def resolved_cache_dir(self) -> Path:
        return Path(self.cache_dir) if self.cache_dir else Path(self.output_dir) / "cache"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls, raw: Optional[Dict[str, Any]]):
    if raw is None:
        return cls()
    kwargs = {}
    for name, field_def in cls.__dataclass_fields__.items():
        if name not in raw:
            continue
        val = raw[name]
        ftype = field_def.type
        if name == "checkpoints" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(CheckpointsConfig, val)
        elif name == "sensitivity" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(SensitivityConfig, val)
        elif name == "separability" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(SeparabilityConfig, val)
        elif name == "dataset_options" and isinstance(val, dict):
            kwargs[name] = {k: _merge_dataclass(DatasetOptions, v) for k, v in val.items()}
        elif name == "metrics" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(MetricsSelection, val)
        elif name == "evaluation" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(EvaluationConfig, val)
        elif name == "optimization" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(OptimizationConfig, val)
        elif name == "visualization" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(VisualizationConfig, val)
        else:
            _ = ftype
            kwargs[name] = val
    return cls(**kwargs)


def load_config(path: str | Path) -> EvalConfig:
    """Load configuration from a YAML or JSON file."""
    cfg_path = Path(path)
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text) or {}
    elif cfg_path.suffix.lower() == ".json":
        raw = json.loads(text) or {}
    else:
        raise ValueError(f"Unsupported config format '{cfg_path.suffix}'; use .yaml, .yml, or .json")
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    cfg = _merge_dataclass(EvalConfig, raw)
    # Ensure every enabled dataset has an options entry.
    for ds_name in cfg.datasets:
        cfg.dataset_options.setdefault(ds_name, DatasetOptions())
    return cfg


def save_config(cfg: EvalConfig, path: str | Path) -> Path:
    """Persist resolved configuration as JSON or YAML for reproducibility."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.to_dict()
    if out.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out
