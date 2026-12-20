"""Configuration schema, YAML/JSON loading, and reproducibility serialization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetOptions:
    """Dataset-specific selection and sampling options."""

    scenes: List[int | str] = field(default_factory=lambda: [10, 11, 12, 13, 14])
    n_pairs_per_scene: int = 24
    n_anchors_per_scene: int = 1
    perturbation_scales: List[float] = field(default_factory=lambda: [0.15, 0.35, 0.65, 1.0])
    tuning_scenes: List[int | str] = field(default_factory=list)
    max_scenes: Optional[int] = None
    exclude_metrics: List[str] = field(default_factory=list)
    optimization_metrics: Optional[List[str]] = None
    optimization_max_samples: Optional[int] = None
    optimization_samples_per_scene: Optional[int] = None
    optimization_batch_size: Optional[int] = None
    optimization_enabled: Optional[bool] = None
    sensitivity_enabled: Optional[bool] = None
    tune_learning_rates: Optional[bool] = None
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
    clipstral: str = "mistralai/Mistral-Multimodal-Embed-1B"
    clipstral_revision: str = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
    clipstral_image_size: int = 224
    perception_encoder: str = "PE-Core-B16-224"


@dataclass
class MetricsSelection:
    """Selective execution configuration for all four metric categories."""

    geometric: List[str] = field(
        default_factory=lambda: [
            "Hard",
            "Soft",
            "SoftGrid",
            "P-MSE",
            "SE3-geo",
            "Dir-only",
            "Ray-Plucker",
            "DenseRay",
            "Reprojection Error",
        ]
    )
    image: List[str] = field(default_factory=lambda: ["MSE", "PSNR", "SSIM", "MS-SSIM"])
    perceptual: List[str] = field(
        default_factory=lambda: ["LPIPS", "DINOv2", "DINOv3", "CLIP", "SigLIP 2", "Clipstral", "Perception Encoder"]
    )
    region: List[str] = field(default_factory=lambda: ["IoU", "Dice", "Micro-IoU", "Boundary F-score"])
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
    reference: str = "auto"  # auto, instance_miou, depth_alignment, pose, reference_labels
    pairs_per_class_per_scene: int = 4
    proposal_rounds: int = 5
    # Sample both class extremes and candidates nearest the reference cutoffs.
    stratified: bool = True
    min_proposal_anchors: int = 2
    positive_miou_min: float = 0.35
    negative_miou_max: float = 0.10
    # Fallback geometric criteria when instance masks are unavailable on a dataset.
    positive_rot_deg_max: float = 12.0
    positive_trans_m_max: float = 0.45
    negative_rot_deg_min: float = 35.0
    negative_trans_m_min: float = 1.20
    positive_logf_max: float = 0.10
    negative_logf_min: float = 0.40
    positive_depth_alignment_min: float = 0.70
    negative_depth_alignment_max: float = 0.20


@dataclass
class EvaluationConfig:
    """Settings for statistical, correlation, sensitivity, and separability evaluation."""

    max_samples: Optional[int] = None
    correlations: bool = True
    archive_scored_views: bool = False  # Include exact RGB, mask and depth inputs in the result archive.
    human_threshold_profile: Optional[str] = None  # Optional learned view acceptability thresholds.
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    separability: SeparabilityConfig = field(default_factory=SeparabilityConfig)
    top_k: int = 10
    outlier_z_thresh: float = 2.5
    reference_pose_metric: str = "SE3-geo"


@dataclass
class PoseSuccessConfig:
    """Physical camera recovery tolerances, independent of perceptual view acceptance."""

    rotation_deg: float = 2.0
    log_focal: float = 0.02
    translation_fraction: float = 0.01
    translation_fallback_m: float = 0.02
    translation_m: Optional[float] = None  # If supplied, use this absolute threshold for every scene.


@dataclass
class OptimizationConfig:
    """Camera optimization experiment settings."""

    enabled: bool = True
    metrics: List[str] = field(default_factory=lambda: ["Hard", "Soft", "SoftGrid", "P-MSE", "SE3-geo"])
    max_samples: Optional[int] = 10
    samples_per_scene: Optional[int] = None
    batch_size: Optional[int] = None
    steps: int = 300
    lr: float = 0.05
    snap_every: int = 50
    extra_snapshot_steps: List[int] = field(default_factory=list)
    allow_differentiable_image: bool = False
    image_lr: float = 0.005
    guard_image_objective: bool = True
    image_backtracks: int = 3
    gradient_checks: bool = False
    gradient_check_eps: float = 0.001
    pose_success: PoseSuccessConfig = field(default_factory=PoseSuccessConfig)
    pose_threshold_multipliers: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    tune_learning_rates: bool = False
    tuning_rates: List[float] = field(default_factory=lambda: [0.005, 0.02, 0.05])
    image_tuning_rates: List[float] = field(default_factory=lambda: [0.001, 0.005, 0.01])
    tuning_max_samples: int = 6
    tuning_steps: int = 100
    tuning_loss_variants: Dict[str, List[str]] = field(default_factory=dict)

    def snapshot_steps(self) -> List[int]:
        return sorted({0, self.steps, *range(0, self.steps + 1, self.snap_every),
                       *(step for step in self.extra_snapshot_steps if step <= self.steps)})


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
    thresholds_source: Optional[str] = None  # Provenance only; resolved values are serialized below.
    datasets: List[str] = field(default_factory=lambda: ["synth"])
    dataset_options: Dict[str, DatasetOptions] = field(
        default_factory=lambda: {
            "synth": DatasetOptions(),
            "hssd": DatasetOptions(scenes=[10, 11, 12], n_pairs_per_scene=16),
            "intergs": DatasetOptions(scenes=[], n_pairs_per_scene=16),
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

    def validate(self) -> None:
        if not self.datasets or len(self.datasets) != len(set(self.datasets)):
            raise ValueError("datasets must contain distinct dataset names")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not isinstance(self.image_size, int) or self.image_size < 2:
            raise ValueError("image_size must be an integer of at least 2")
        opt, ev, vis = self.optimization, self.evaluation, self.visualization
        limits = {
            "evaluation.max_samples": ev.max_samples,
            "optimization.max_samples": opt.max_samples,
            "optimization.steps": opt.steps,
            "optimization.samples_per_scene": opt.samples_per_scene,
            "optimization.batch_size": opt.batch_size,
            "optimization.snap_every": opt.snap_every,
            "evaluation.top_k": ev.top_k,
            "visualization.dpi": vis.dpi,
            "separability.pairs_per_class_per_scene": ev.separability.pairs_per_class_per_scene,
            "separability.proposal_rounds": ev.separability.proposal_rounds,
            "separability.min_proposal_anchors": ev.separability.min_proposal_anchors,
            "optimization.image_backtracks": opt.image_backtracks,
            "optimization.tuning_max_samples": opt.tuning_max_samples,
            "optimization.tuning_steps": opt.tuning_steps,
        }
        for field_name, value in limits.items():
            if value is None and field_name in {"evaluation.max_samples", "optimization.max_samples",
                                                "optimization.samples_per_scene", "optimization.batch_size"}:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if any(not isinstance(step, int) or isinstance(step, bool) or step < 0 for step in opt.extra_snapshot_steps):
            raise ValueError("extra_snapshot_steps must contain nonnegative integers")
        if not math.isfinite(opt.lr) or opt.lr <= 0:
            raise ValueError("optimization.lr must be finite and positive")
        if not math.isfinite(opt.gradient_check_eps) or opt.gradient_check_eps <= 0:
            raise ValueError("gradient_check_eps must be finite and positive")
        pose = opt.pose_success
        for name, value in asdict(pose).items():
            if name == "translation_m" and value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"pose_success.{name} must be finite and positive")
        if pose.rotation_deg > 180:
            raise ValueError("pose_success.rotation_deg must be at most 180 degrees")
        if (not opt.pose_threshold_multipliers or any(not math.isfinite(x) or x <= 0 for x in opt.pose_threshold_multipliers)
                or len(set(opt.pose_threshold_multipliers)) != len(opt.pose_threshold_multipliers)):
            raise ValueError("pose_threshold_multipliers must contain distinct positive finite values")
        for rate in [opt.image_lr, *opt.tuning_rates, *opt.image_tuning_rates]:
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("Optimization learning rates must be finite and positive")
        if opt.tune_learning_rates and (not opt.tuning_rates or not opt.image_tuning_rates):
            raise ValueError("Learning-rate tuning requires nonempty rate grids")
        if any(not names or len(names) != len(set(names)) for names in opt.tuning_loss_variants.values()):
            raise ValueError("Each loss tuning family must contain distinct candidate objectives")
        if vis.num_samples < 0 or ev.sensitivity.n_anchors_per_scene < 0:
            raise ValueError("Visualization and sensitivity sample counts must be nonnegative")
        if any(not math.isfinite(x) or x <= 0 for x in ev.sensitivity.focal_ratios):
            raise ValueError("Sensitivity focal ratios must be finite and positive")
        if any(not math.isfinite(x) or x < 0 for x in ev.sensitivity.trans_steps_m + ev.sensitivity.rot_steps_deg):
            raise ValueError("Sensitivity translation and rotation magnitudes must be finite and nonnegative")
        if not isinstance(ev.outlier_z_thresh, (int, float)) or not math.isfinite(ev.outlier_z_thresh) or ev.outlier_z_thresh <= 0:
            raise ValueError("evaluation.outlier_z_thresh must be finite and positive")
        if not math.isfinite(self.metrics.boundary_tolerance_px) or self.metrics.boundary_tolerance_px < 0:
            raise ValueError("Boundary tolerance must be finite and nonnegative")
        clipstral_size = self.metrics.checkpoints.clipstral_image_size
        if not isinstance(clipstral_size, int) or clipstral_size < 28 or clipstral_size % 28:
            raise ValueError("Clipstral image size must be a positive multiple of 28 pixels")
        sep = ev.separability
        if not 0 <= sep.negative_miou_max < sep.positive_miou_min <= 1:
            raise ValueError("Separability requires 0 <= negative_miou_max < positive_miou_min <= 1")
        if not (0 <= sep.positive_rot_deg_max < sep.negative_rot_deg_min <= 180
                and 0 <= sep.positive_trans_m_max < sep.negative_trans_m_min):
            raise ValueError("Separability pose thresholds must leave room between the positive and negative classes")
        if not 0 <= sep.positive_logf_max < sep.negative_logf_min:
            raise ValueError("Separability focal thresholds must leave room between classes")
        if not 0 <= sep.negative_depth_alignment_max < sep.positive_depth_alignment_min <= 1:
            raise ValueError("Separability depth alignment thresholds must leave room between classes")
        if sep.reference not in {"auto", "instance_miou", "depth_alignment", "pose", "reference_labels"}:
            raise ValueError(f"Unknown separability reference {sep.reference!r}")
        for name, options in self.dataset_options.items():
            for value in (options.max_scenes, options.optimization_max_samples,
                          options.optimization_samples_per_scene, options.optimization_batch_size):
                if value is not None and (not isinstance(value, int) or value < 1):
                    raise ValueError(f"{name} dataset limits must be positive integers")
            if not isinstance(options.n_pairs_per_scene, int) or options.n_pairs_per_scene < 1:
                raise ValueError(f"{name}.n_pairs_per_scene must be a positive integer")
            if not isinstance(options.n_anchors_per_scene, int) or options.n_anchors_per_scene < 1:
                raise ValueError(f"{name}.n_anchors_per_scene must be a positive integer")
            if set(map(str, options.scenes)) & set(map(str, options.tuning_scenes)):
                raise ValueError(f"{name} tuning and evaluation scenes must be disjoint")
            levels = options.perturbation_scales
            if any(not math.isfinite(x) or x < 0 for x in levels) or len(levels) != len(set(levels)):
                raise ValueError(f"{name}.perturbation_scales must contain distinct finite nonnegative numbers")
            if options.mode not in {"auto", "prerendered", "live"}:
                raise ValueError(f"Unknown dataset mode {options.mode!r} for {name}")


def _merge_dataclass(cls, raw: Optional[Dict[str, Any]]):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping for {cls.__name__}")
    unknown = raw.keys() - cls.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {', '.join(sorted(unknown))}")
    kwargs = {}
    for name in cls.__dataclass_fields__:
        if name not in raw:
            continue
        val = raw[name]
        if name == "checkpoints" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(CheckpointsConfig, val)
        elif name == "pose_success" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(PoseSuccessConfig, val)
        elif name == "sensitivity" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(SensitivityConfig, val)
        elif name == "separability" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(SeparabilityConfig, val)
        elif name == "dataset_options" and isinstance(val, dict):
            defaults = EvalConfig().dataset_options
            kwargs[name] = defaults | {
                k: _merge_dataclass(DatasetOptions, asdict(defaults.get(k, DatasetOptions())) | (v or {}))
                for k, v in val.items()
            }
        elif name == "metrics" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(MetricsSelection, val)
        elif name == "evaluation" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(EvaluationConfig, val)
        elif name == "optimization" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(OptimizationConfig, val)
        elif name == "visualization" and isinstance(val, dict):
            kwargs[name] = _merge_dataclass(VisualizationConfig, val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def _read_mapping(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text) or {}
    elif path.suffix.lower() == ".json":
        raw = json.loads(text) or {}
    else:
        raise ValueError(f"Unsupported config format '{path.suffix}'; use .yaml, .yml, or .json")
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    return raw


def apply_threshold_config(cfg: EvalConfig, path: str | Path, _parents=()) -> None:
    """Overlay only threshold settings; a human-study JSON profile may also be selected directly."""
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError(f"Circular threshold config inheritance: {path}")
    raw = _read_mapping(path)
    parent = raw.pop("extends", None)
    if parent is not None:
        if not isinstance(parent, str):
            raise ValueError("Threshold config extends must be a file path")
        apply_threshold_config(cfg, path.parent / parent, (*_parents, path))
    if raw.get("version") == 1 and isinstance(raw.get("metrics"), dict):
        cfg.evaluation.human_threshold_profile = str(path)
    else:
        allowed = {"pose_success", "separability", "boundary_tolerance_px", "outlier_z_thresh",
                   "pose_threshold_multipliers", "human_threshold_profile"}
        if unknown := raw.keys() - allowed:
            raise ValueError(f"Unknown threshold settings: {', '.join(sorted(unknown))}")
        if "pose_success" in raw:
            if not isinstance(raw["pose_success"], dict):
                raise ValueError("Threshold config pose_success must be a mapping")
            cfg.optimization.pose_success = _merge_dataclass(PoseSuccessConfig, asdict(cfg.optimization.pose_success) | raw["pose_success"])
        if "separability" in raw:
            sep_thresholds = raw["separability"]
            if not isinstance(sep_thresholds, dict) or any(not key.startswith(("positive_", "negative_")) for key in sep_thresholds):
                raise ValueError("Threshold config separability must contain only positive/negative cutoff values")
            cfg.evaluation.separability = _merge_dataclass(SeparabilityConfig, asdict(cfg.evaluation.separability) | sep_thresholds)
        if "boundary_tolerance_px" in raw:
            cfg.metrics.boundary_tolerance_px = raw["boundary_tolerance_px"]
        if "outlier_z_thresh" in raw:
            cfg.evaluation.outlier_z_thresh = raw["outlier_z_thresh"]
        if "pose_threshold_multipliers" in raw:
            cfg.optimization.pose_threshold_multipliers = raw["pose_threshold_multipliers"]
        if "human_threshold_profile" in raw:
            profile = raw["human_threshold_profile"]
            if profile is not None and not isinstance(profile, str):
                raise ValueError("human_threshold_profile must be a file path or null")
            cfg.evaluation.human_threshold_profile = str((path.parent / profile).resolve()) if profile is not None else None
    cfg.thresholds_source = str(path)
    cfg.validate()


def load_config(path: str | Path) -> EvalConfig:
    """Load an experiment config and its optional threshold-only configuration."""
    cfg_path = Path(path)
    raw = _read_mapping(cfg_path)
    thresholds_file = raw.pop("thresholds_file", None)
    cfg = _merge_dataclass(EvalConfig, raw)
    if thresholds_file is not None:
        if not isinstance(thresholds_file, str):
            raise ValueError("thresholds_file must be a file path")
        apply_threshold_config(cfg, cfg_path.parent / thresholds_file)
    cfg.validate()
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
