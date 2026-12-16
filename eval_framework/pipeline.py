"""End-to-end single-execution orchestrator for the camera similarity evaluation framework."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import eval_framework.datasets  # noqa: F401 - registers built-in dataset adapters
from eval_framework.cache import CacheManager
from eval_framework.config import EvalConfig, save_config
from eval_framework.evaluation import (
    compute_correlation_matrix,
    compute_ranking_table,
    detect_outliers_and_disagreements,
    summarize_distributions,
    summarize_sensitivity,
    summarize_separability,
)
from eval_framework.metrics import build_selected_metrics
from eval_framework.optimization import run_optimization_benchmark
from eval_framework.registry import DATASET_REGISTRY
from eval_framework.reporting import write_cross_dataset_report, write_dataset_report
from eval_framework.visualization import (
    generate_cross_dataset_plots,
    generate_dataset_plots,
    render_optimization_cards,
    render_pair_cards,
)
from experiments.protocols import run_paired_protocol, run_sensitivity_protocol


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run_pipeline(
    cfg: EvalConfig,
    dataset_adapters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full benchmark across configured datasets, metrics, optimization, visuals, and reports."""
    _seed_everything(cfg.seed)
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_root / "resolved_config.json")
    cache = CacheManager(cfg.resolved_cache_dir(), enabled=cfg.cache_enabled)

    metrics = build_selected_metrics(cfg)
    metric_specs = {m.spec.name: m.spec for m in metrics}

    dataset_statuses: List[Dict[str, Any]] = []
    cross_sep_frames: List[pd.DataFrame] = []
    cross_rank_frames: List[pd.DataFrame] = []
    cross_opt_frames: List[pd.DataFrame] = []
    manifest_datasets: Dict[str, Any] = {}

    for ds_key in cfg.datasets:
        ds_opts = cfg.dataset_options[ds_key]
        if dataset_adapters and ds_key in dataset_adapters:
            adapter = dataset_adapters[ds_key]
            ds_name = adapter.name
        else:
            ds_name = DATASET_REGISTRY.resolve_name(ds_key)
            adapter_cls = DATASET_REGISTRY.get(ds_name)
            adapter = adapter_cls(ds_opts, image_size=cfg.image_size)

        avail, reason = adapter.check_available()
        caps = asdict(adapter.capabilities())
        if not avail:
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": reason, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": reason, "capabilities": caps}
            continue

        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        scene_handles = [adapter.load_scene(sid) for sid in adapter.scene_ids()]
        if not scene_handles:
            msg = f"Dataset '{ds_name}' returned 0 scenes"
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": msg, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": msg, "capabilities": caps}
            continue

        # 1. Paired evaluation across all scenes
        df_pairs, statuses, scene_bundles = run_paired_protocol(scene_handles, metrics, cfg, ds_name, cache)
        df_pairs.to_csv(ds_dir / "pairs_metrics.csv", index=False)

        # 2. Distributions, outliers, correlations, rankings, sensitivity, separability
        dist_df = summarize_distributions(df_pairs, metric_specs, statuses, outlier_z_thresh=cfg.evaluation.outlier_z_thresh)
        dist_df.to_csv(ds_dir / "summary_distributions.csv", index=False)

        outliers_df = detect_outliers_and_disagreements(
            df_pairs, metric_specs, outlier_z_thresh=cfg.evaluation.outlier_z_thresh, top_n=12
        )
        outliers_df.to_csv(ds_dir / "outliers_and_disagreements.csv", index=False)

        if cfg.evaluation.correlations:
            corr_df = compute_correlation_matrix(df_pairs, metric_specs, method="spearman")
            rank_df = compute_ranking_table(df_pairs, metric_specs, top_k=cfg.evaluation.top_k)
            corr_df.to_csv(ds_dir / "correlation_matrix.csv")
            rank_df.to_csv(ds_dir / "ranking_agreement.csv", index=False)
            if not rank_df.empty:
                r_copy = rank_df.copy()
                r_copy.insert(0, "dataset", ds_name)
                cross_rank_frames.append(r_copy)
        else:
            corr_df, rank_df = pd.DataFrame(), pd.DataFrame()

        df_sens = run_sensitivity_protocol(scene_handles, metrics, cfg, ds_name, cache)
        if not df_sens.empty:
            df_sens.to_csv(ds_dir / "sensitivity_raw.csv", index=False)
            sens_df = summarize_sensitivity(df_sens, metric_specs)
            sens_df.to_csv(ds_dir / "sensitivity_summary.csv", index=False)
        else:
            sens_df = pd.DataFrame()

        if cfg.evaluation.separability.enabled:
            sep_df, roc_curves = summarize_separability(df_pairs, metric_specs)
            if not sep_df.empty:
                sep_df.to_csv(ds_dir / "separability_summary.csv", index=False)
                s_copy = sep_df.copy()
                s_copy.insert(0, "dataset", ds_name)
                cross_sep_frames.append(s_copy)
        else:
            sep_df, roc_curves = pd.DataFrame(), {}

        # 3. Optimization experiment
        opt_res = run_optimization_benchmark(scene_handles, metrics, cfg, ds_name, cache)
        if opt_res.get("status") == "ok":
            opt_res["trajectory"].to_csv(ds_dir / "optimization_trajectory.csv", index=False)
            opt_res["final"].to_csv(ds_dir / "optimization_final.csv", index=False)
            fin = opt_res["final"]
            num_cols = [c for c in ["pose_success", "rot_deg", "trans_m", "logf", "speed", "ttc"] if c in fin.columns]
            opt_summary = fin.groupby("optimizer", sort=False)[num_cols].mean().reset_index()
            opt_summary.insert(0, "dataset", ds_name)
            cross_opt_frames.append(opt_summary)

        # 4. Visual results & plots
        visual_cards: List[Dict[str, str]] = []
        plots: Dict[str, str] = {}
        if cfg.visualization.enabled:
            cards_dir = ds_dir / "visual_cards"
            if opt_res.get("status") == "ok" and opt_res.get("visual_records"):
                visual_cards.extend(
                    render_optimization_cards(
                        cards_dir,
                        ds_name,
                        opt_res["visual_records"],
                        list(metric_specs.keys()),
                        num_samples=cfg.visualization.num_samples,
                        include_gif=cfg.visualization.include_trajectory_gif,
                    )
                )
            visual_cards.extend(
                render_pair_cards(
                    cards_dir,
                    ds_name,
                    scene_bundles,
                    list(metric_specs.keys()),
                    num_samples=cfg.visualization.num_samples,
                    outliers_df=outliers_df,
                )
            )
            plots = generate_dataset_plots(
                ds_dir,
                df_pairs,
                dist_df,
                corr_df,
                rank_df,
                df_sens,
                sep_df,
                roc_curves,
                opt_res,
                metric_specs,
                dpi=cfg.visualization.dpi,
            )

        # 5. Per-dataset structured report
        report_paths = write_dataset_report(
            ds_dir,
            ds_name,
            caps,
            metric_specs,
            statuses,
            dist_df,
            outliers_df,
            rank_df,
            sens_df,
            sep_df,
            opt_res,
            plots,
            visual_cards,
        )
        dataset_statuses.append(
            {"dataset": ds_name, "status": "ok", "reason": reason, "n_pairs": len(df_pairs), "n_scenes": len(scene_handles)}
        )
        manifest_datasets[ds_name] = {
            "status": "ok",
            "capabilities": caps,
            "n_pairs": int(len(df_pairs)),
            "metric_statuses": statuses,
            "optimization_status": opt_res.get("status"),
            "optimization_reason": opt_res.get("reason"),
            "reports": report_paths,
        }

    # 6. Cross-dataset comparison report & plots
    cross_sep_df = pd.concat(cross_sep_frames, ignore_index=True) if cross_sep_frames else pd.DataFrame()
    cross_rank_df = pd.concat(cross_rank_frames, ignore_index=True) if cross_rank_frames else pd.DataFrame()
    cross_opt_df = pd.concat(cross_opt_frames, ignore_index=True) if cross_opt_frames else pd.DataFrame()
    if not cross_sep_df.empty:
        cross_sep_df.to_csv(out_root / "cross_dataset_separability.csv", index=False)
    if not cross_rank_df.empty:
        cross_rank_df.to_csv(out_root / "cross_dataset_ranking.csv", index=False)
    if not cross_opt_df.empty:
        cross_opt_df.to_csv(out_root / "cross_dataset_optimization.csv", index=False)

    cross_plots = (
        generate_cross_dataset_plots(cross_sep_df, cross_rank_df, out_root, dpi=cfg.visualization.dpi)
        if cfg.visualization.enabled
        else {}
    )
    cross_reports = write_cross_dataset_report(
        out_root, dataset_statuses, cross_sep_df, cross_rank_df, cross_opt_df, cross_plots
    )
    manifest = {
        "seed": cfg.seed,
        "output_dir": str(out_root),
        "cache_stats": cache.stats,
        "datasets": manifest_datasets,
        "cross_dataset_reports": cross_reports,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return manifest
