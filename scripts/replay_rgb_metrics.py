"""Evaluate RGB metrics on a full benchmark ZIP extracted to disk, without scene rendering.

Example: python -m scripts.replay_rgb_metrics --run results/extracted --out results/replayed --metrics DINOv3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager
from eval_framework.config import load_config
from eval_framework.evaluation import (compute_correlation_matrix, compute_ranking_table,
                                       detect_outliers_and_disagreements, summarize_distributions,
                                       summarize_sensitivity, summarize_separability)
from eval_framework.evaluation.optimization import paired_optimizer_comparisons, summarize_checkpoints
from eval_framework.metrics import build_selected_metrics
from eval_framework.metrics.base import MetricSpec
from eval_framework.pipeline import _optimization_summary
from eval_framework.view_archive import score_archived_rgb


STAGE_FILES = ("pairs_metrics.csv", "sensitivity_raw.csv", "separability_pairs.csv", "optimization_trajectory.csv")


def replay_run(run, out, requested_metrics, datasets=None):
    """Write new score tables and numerical summaries while retaining the original run on disk."""
    run, out = Path(run), Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    cfg = load_config(run / "resolved_config.json")
    metrics = {m.spec.name: m for m in build_selected_metrics(cfg)}
    selected = []
    for name in dict.fromkeys(requested_metrics):
        if name not in metrics or metrics[name].spec.required_inputs != ("rgb",):
            raise ValueError(f"{name} must be a selected RGB-only metric in the original configuration")
        selected.append(metrics[name])
    if not selected:
        raise ValueError("Select at least one RGB metric")
    out.mkdir(parents=True)
    cache = CacheManager(out / "cache")
    coverage = []
    missing_datasets = []
    for dataset_name in datasets or cfg.datasets:
        dataset_dir = run / dataset_name
        if not (dataset_dir / "pairs_metrics.csv").is_file():
            print(f"[{dataset_name}] no scored pairs; skipping", flush=True)
            missing_datasets.append(dataset_name)
            continue
        dest = out / dataset_name
        dest.mkdir()
        excluded = cfg.dataset_options[dataset_name].exclude_metrics
        specs = {name: m.spec for name, m in metrics.items() if name not in excluded}
        local_metrics = [m for m in selected if m.spec.name in specs]
        if not local_metrics:
            missing_datasets.append(dataset_name)
            continue
        tables = {}
        for filename in STAGE_FILES:
            path = dataset_dir / filename
            if not path.is_file() or path.stat().st_size <= 1:
                continue
            print(f"[{dataset_name}] replay {filename}", flush=True)
            frame = pd.read_csv(path)
            scored, stage_coverage = score_archived_rgb(frame, dataset_dir, dataset_name, local_metrics, cache)
            tables[filename] = scored
            scored.to_csv(dest / filename, index=False)
            coverage.extend({"dataset": dataset_name, "table": filename, **row} for row in stage_coverage)
        pairs = tables["pairs_metrics.csv"]
        statuses = {name: {"status": "ok" if name in pairs and pairs[name].notna().all() else
                                  "partial" if name in pairs and pairs[name].notna().any() else "unavailable"}
                    for name in specs}
        summarize_distributions(pairs, specs, statuses, cfg.evaluation.outlier_z_thresh).to_csv(dest / "summary_distributions.csv", index=False)
        detect_outliers_and_disagreements(pairs, specs, cfg.evaluation.outlier_z_thresh).to_csv(dest / "outliers_and_disagreements.csv", index=False)
        if cfg.evaluation.correlations:
            compute_correlation_matrix(pairs, specs).to_csv(dest / "correlation_matrix.csv")
            compute_ranking_table(pairs, specs, cfg.evaluation.top_k, cfg.evaluation.reference_pose_metric).to_csv(dest / "ranking_agreement.csv", index=False)
        if "sensitivity_raw.csv" in tables:
            sens = tables["sensitivity_raw.csv"]
            sens_specs = dict(specs)
            for name in ("depth_alignment", "depth_alignment_2pct", "depth_alignment_10pct", "surface_overlap", "depth_correspondence_error"):
                if name in sens:
                    sens_specs[name] = MetricSpec(name, "reference", name != "depth_correspondence_error", (), False, "Depth reference", "Requires depth")
            summarize_sensitivity(sens, sens_specs).to_csv(dest / "sensitivity_summary.csv", index=False)
        if "separability_pairs.csv" in tables:
            summary, _ = summarize_separability(tables["separability_pairs.csv"], specs)
            summary.to_csv(dest / "separability_summary.csv", index=False)
        if "optimization_trajectory.csv" in tables:
            traj = tables["optimization_trajectory.csv"]
            summarize_checkpoints(traj, specs).to_csv(dest / "optimization_checkpoint_summary.csv", index=False)
            final_path = dataset_dir / "optimization_final.csv"
            if final_path.is_file():
                final = pd.read_csv(final_path)
                keys = ["scene", "sample_uid", "optimizer", "step"]
                names = [m.spec.name for m in local_metrics]
                final = final.drop(columns=names, errors="ignore").merge(traj[keys + names], on=keys, how="left", validate="one_to_one")
                final.to_csv(dest / "optimization_final.csv", index=False)
                _optimization_summary(final, specs, ["optimizer"]).to_csv(dest / "optimization_summary.csv", index=False)
                _optimization_summary(final, specs, ["optimizer", "difficulty"]).to_csv(dest / "optimization_by_difficulty.csv", index=False)
                paired_optimizer_comparisons(final, specs).to_csv(dest / "optimization_paired_comparisons.csv", index=False)
    frame = pd.DataFrame(coverage)
    frame.to_csv(out / "replay_coverage.csv", index=False)
    complete = bool(coverage) and not missing_datasets and all(row["eligible_pairs"] > 0 and row["eligible_pairs"] == row["finite_scores"] for row in coverage)
    (out / "replay_manifest.json").write_text(json.dumps({"source_run": str(run.resolve()), "metrics": requested_metrics,
                                                         "complete": complete, "missing_datasets": missing_datasets, "coverage": coverage}, indent=2) + "\n")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics", nargs="+", default=["DINOv3"])
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()
    if not replay_run(args.run, args.out, args.metrics, args.datasets):
        parser.exit(1, "Some archived scores were unavailable. See replay_manifest.json.\n")


if __name__ == "__main__":
    main()
