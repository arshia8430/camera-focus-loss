"""Single-execution CLI entry point for the Comprehensive Camera Similarity Evaluation Framework."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_framework.config import DatasetOptions, load_config, apply_threshold_config
from eval_framework.pipeline import run_pipeline


def requested_work_complete(manifest):
    """Check requested coverage independently of the CLI exit-code policy."""
    datasets = list(manifest["datasets"].values())
    return bool(datasets) and not any(
        ds["status"] != "ok"
        or any(m["status"] != "ok" for m in ds.get("metric_statuses", {}).values())
        or ds.get("optimization_status") not in {"ok", "disabled"}
        or any(o["status"] != "ok" for o in ds.get("optimizer_statuses", []))
        or any(status != "ok" for status in ds.get("metric_stage_coverage", {}).values())
        or ds.get("gradient_check_status", "disabled") not in {"ok", "disabled", "inapplicable"}
        or any(ds.get(stage) not in {"ok", "disabled"}
               for stage in ("correlation_status", "sensitivity_status", "separability_status", "tuning_status")
               if stage in ds)
        for ds in datasets
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "default.yaml",
                        help="Path to YAML or JSON config")
    parser.add_argument("--out", type=Path, default=None, help="Override output_dir from config")
    parser.add_argument("--thresholds", type=Path, help="Use an alternative threshold YAML or human-alignment profile JSON")
    parser.add_argument("--human-threshold-profile", type=Path, help="Apply calibrated human-view thresholds to scored metrics")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Reuse an independent render and embedding cache directory")
    parser.add_argument("--datasets", nargs="+", default=None, help="Override datasets list from config")
    parser.add_argument("--intergs-root", type=Path, help="Override the local InteriorGS root")
    parser.add_argument("--intergs-mode", choices=["auto", "prerendered", "live"])
    parser.add_argument("--quick", action="store_true", help="Cap samples/steps for a fast verification run")
    parser.add_argument("--resume", action="store_true", help="Save and reuse completed work in the same output directory")
    parser.add_argument("--strict", action="store_true", help="Fail if requested datasets, metrics, analyses, or optimizers are incomplete")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        if args.thresholds is not None:
            apply_threshold_config(cfg, args.thresholds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.out is not None:
        cfg.output_dir = str(args.out)
    if args.human_threshold_profile is not None:
        cfg.evaluation.human_threshold_profile = str(args.human_threshold_profile)
    if args.cache_dir is not None:
        cfg.cache_dir = str(args.cache_dir)
    if args.datasets is not None:
        cfg.datasets = list(args.datasets)
    if args.intergs_root is not None:
        cfg.dataset_options.setdefault("intergs", DatasetOptions(scenes=[])).root = str(args.intergs_root)
    if args.intergs_mode is not None:
        cfg.dataset_options.setdefault("intergs", DatasetOptions(scenes=[])).mode = args.intergs_mode
    if args.quick:
        cfg.evaluation.max_samples = min(cfg.evaluation.max_samples or 12, 12)
        cfg.evaluation.sensitivity.n_anchors_per_scene = min(cfg.evaluation.sensitivity.n_anchors_per_scene, 1)
        cfg.evaluation.separability.pairs_per_class_per_scene = min(cfg.evaluation.separability.pairs_per_class_per_scene, 2)
        for options in cfg.dataset_options.values():
            options.n_anchors_per_scene = 1
            options.scenes = options.scenes[:2]
            options.max_scenes = min(options.max_scenes or 2, 2)
            options.tune_learning_rates = False
            if options.optimization_max_samples is not None:
                options.optimization_max_samples = min(options.optimization_max_samples, 3)
        cfg.optimization.tune_learning_rates = False
        cfg.optimization.max_samples = min(cfg.optimization.max_samples or 3, 3)
        cfg.optimization.steps = min(cfg.optimization.steps, 30)
        cfg.optimization.snap_every = min(cfg.optimization.snap_every, 15)
        cfg.visualization.num_samples = min(cfg.visualization.num_samples, 2)

    try:
        manifest = run_pipeline(cfg, resume=True) if args.resume else run_pipeline(cfg)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    complete = requested_work_complete(manifest)
    manifest["validation_complete"] = complete
    (Path(cfg.output_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))
    datasets = list(manifest["datasets"].values())
    usable = [ds for ds in datasets if ds["status"] in {"ok", "partial"}]
    if not usable:
        parser.exit(1, "No selected dataset produced benchmark pairs. See manifest.json.\n")
    if args.strict and not complete:
        parser.exit(1, "Some requested work was unavailable or incomplete. See manifest.json.\n")


if __name__ == "__main__":
    main()
