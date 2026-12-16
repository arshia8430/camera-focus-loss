"""Single-execution CLI entry point for the Comprehensive Camera Similarity Evaluation Framework."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_framework.config import EvalConfig, load_config
from eval_framework.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Path to YAML or JSON config")
    parser.add_argument("--out", type=Path, default=None, help="Override output_dir from config")
    parser.add_argument("--datasets", nargs="+", default=None, help="Override datasets list from config")
    parser.add_argument("--quick", action="store_true", help="Cap samples/steps for a fast verification run")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config.exists() else EvalConfig()
    if args.out is not None:
        cfg.output_dir = str(args.out)
    if args.datasets is not None:
        cfg.datasets = list(args.datasets)
        for ds in cfg.datasets:
            cfg.dataset_options.setdefault(ds, cfg.dataset_options.get("synth"))
    if args.quick:
        cfg.evaluation.max_samples = 12
        cfg.evaluation.sensitivity.n_anchors_per_scene = 1
        cfg.optimization.max_samples = 3
        cfg.optimization.steps = 30
        cfg.optimization.snap_every = 15
        cfg.visualization.num_samples = 2

    manifest = run_pipeline(cfg)
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
