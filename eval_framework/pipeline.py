"""End-to-end single-execution orchestrator for the camera similarity evaluation framework."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import eval_framework.datasets  # noqa: F401 - registers built-in dataset adapters
from eval_framework.cache import CacheManager
from eval_framework.checkpoint import Checkpoints
from eval_framework.config import DatasetOptions, EvalConfig, save_config
from eval_framework.evaluation import (
    compute_correlation_matrix,
    compute_ranking_table,
    detect_outliers_and_disagreements,
    summarize_distributions,
    summarize_sensitivity,
    summarize_separability,
)
from eval_framework.evaluation.optimization import paired_optimizer_comparisons, summarize_checkpoints
from eval_framework.evaluation.human_alignment import (load_threshold_profile, apply_threshold_profile,
                                                       validate_profile_metrics, summarize_threshold_predictions)
from eval_framework.metrics import build_selected_metrics
from eval_framework.metrics.base import MetricSpec
from eval_framework.optimization import run_optimization_benchmark
from eval_framework.optimization.tuning import tune_learning_rates
from eval_framework.registry import DATASET_REGISTRY
from eval_framework.reporting import write_cross_dataset_report, write_dataset_report
from eval_framework.visualization import (
    generate_cross_dataset_plots,
    generate_dataset_plots,
    render_optimization_cards,
    render_pair_cards,
)
from experiments.protocols import run_paired_protocol, run_sensitivity_protocol, run_separability_protocol
from eval_framework.view_archive import add_camera_columns, archived_views_available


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


def _metric_coverage(stage, frame, metric_specs):
    """Record finite score coverage for every requested metric in a stage."""
    rows = []
    for name in metric_specs:
        eligible = frame
        if stage == "separability" and name == "IoU" and "separability_rule" in frame:
            eligible = frame[~frame.separability_rule.str.startswith("instance_miou")]
        if stage == "optimization" and "view_valid" in frame and metric_specs[name].category != "geometric":
            eligible = frame[frame.view_valid.astype(bool)]
        total = len(eligible)
        count = int(np.isfinite(eligible[name]).sum()) if name in eligible else 0
        status = "ok" if total and count == total else ("partial" if count else "unavailable")
        if stage == "separability" and name == "IoU" and len(frame) and not total:
            status = "inapplicable"  # The labeling reference cannot evaluate itself.
        rows.append({"stage": stage, "metric": name, "expected": total, "finite": count, "status": status})
    return rows


def _coverage_status(rows):
    applicable = [row for row in rows if row["status"] != "inapplicable"]
    if not applicable or all(row["status"] == "ok" for row in applicable):
        return "ok"
    return "partial" if any(row["finite"] for row in applicable) else "unavailable"


def _optimization_summary(frame, metric_specs, group_columns):
    columns = [c for c in ["pose_success", "initial_pose_success", "rot_deg", "trans_m", "logf", "speed", "ttc",
                           "learning_rate", "normalized_pose_error", "view_valid", "valid_pose_success"] if c in frame]
    columns += [name for name, spec in metric_specs.items() if spec.category != "geometric" and name in frame]
    columns += [name for name in ("depth_alignment", "surface_overlap", "instance_miou", "depth_correspondence_error")
                if name in frame]
    grouped = frame.groupby(group_columns, sort=False)
    summary = grouped[columns].mean()
    summary["loss_key"] = grouped["loss_key"].first()
    summary["n_samples"] = grouped.size()
    summary["n_scenes"] = grouped["scene"].nunique()
    summary["n_valid_views"] = grouped["view_valid"].sum()
    summary["n_initial_failures"] = grouped["initial_pose_success"].apply(lambda x: int((x == 0).sum()))
    summary["n_newly_recovered"] = grouped["newly_recovered"].sum()
    summary["recovery_rate_from_failure"] = summary["n_newly_recovered"] / summary["n_initial_failures"].replace(0, np.nan)
    summary["n_lost_initial_success"] = grouped["lost_initial_success"].sum()
    if group_columns == ["optimizer"] and "batch_id" in frame:
        summary["optimizer_time_s"] = frame.drop_duplicates(["optimizer", "scene", "batch_id"]).groupby("optimizer")["batch_time_s"].sum()
    return summary.reset_index()


def run_pipeline(
    cfg: EvalConfig,
    dataset_adapters: Optional[Dict[str, Any]] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute the full benchmark across configured datasets, metrics, optimization, visuals, and reports."""
    for key in cfg.datasets:
        canonical = key if dataset_adapters and key in dataset_adapters else DATASET_REGISTRY.resolve_name(key)
        if key in cfg.dataset_options:
            cfg.dataset_options[canonical] = cfg.dataset_options[key]
        else:
            cfg.dataset_options.setdefault(canonical, DatasetOptions())
    cfg.validate()
    _seed_everything(cfg.seed)
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    checkpoints = Checkpoints.for_run(cfg) if resume else None
    save_config(cfg, out_root / "resolved_config.json")
    human_profile = (load_threshold_profile(cfg.evaluation.human_threshold_profile, cfg.image_size)
                     if cfg.evaluation.human_threshold_profile else None)
    if human_profile is not None:
        (out_root / "human_threshold_profile.json").write_text(json.dumps(human_profile, indent=2) + "\n")
    cache = CacheManager(cfg.resolved_cache_dir(), enabled=cfg.cache_enabled)

    base_cfg = cfg
    all_metrics = build_selected_metrics(cfg)
    if human_profile is not None:
        validate_profile_metrics(human_profile, cfg, all_metrics)
    human_summary_frames = []

    dataset_statuses: List[Dict[str, Any]] = []
    cross_sep_frames: List[pd.DataFrame] = []
    cross_rank_frames: List[pd.DataFrame] = []
    cross_opt_frames: List[pd.DataFrame] = []
    cross_dist_frames: List[pd.DataFrame] = []
    manifest_datasets: Dict[str, Any] = {}
    seen = set()

    for ds_key in base_cfg.datasets:
        cfg = base_cfg
        if dataset_adapters and ds_key in dataset_adapters:
            adapter = dataset_adapters[ds_key]
            ds_name = adapter.name
            cfg.dataset_options[ds_name] = cfg.dataset_options[ds_key]
        else:
            ds_name = DATASET_REGISTRY.resolve_name(ds_key)
            adapter_cls = DATASET_REGISTRY.get(ds_name)
            adapter = adapter_cls(cfg.dataset_options[ds_name], image_size=cfg.image_size)
        if ds_name in seen:
            raise ValueError(f"Dataset {ds_name!r} selected more than once through aliases")
        seen.add(ds_name)
        ds_checkpoints = checkpoints.child(ds_name) if checkpoints else None
        saved_dataset = ds_checkpoints.load("dataset_complete") if ds_checkpoints else None
        if saved_dataset is not None and all((out_root / ds_name / path).is_file()
                                             for path in saved_dataset["artifacts"]):
            print(f"[{ds_name}] resumed completed dataset", flush=True)
            dataset_statuses.append(saved_dataset["status"])
            manifest_datasets[ds_name] = saved_dataset["manifest"]
            for frames, key in ((cross_sep_frames, "separability"), (cross_rank_frames, "ranking"),
                                (cross_opt_frames, "optimization"), (cross_dist_frames, "distribution"),
                                (human_summary_frames, "human")):
                if key in saved_dataset["cross"]:
                    frames.append(saved_dataset["cross"][key])
            continue
        cross_start = [len(frames) for frames in (cross_sep_frames, cross_rank_frames, cross_opt_frames,
                                                  cross_dist_frames, human_summary_frames)]

        options = cfg.dataset_options[ds_name]
        opt_overrides = {key: value for key, value in {
            "metrics": options.optimization_metrics, "enabled": options.optimization_enabled,
            "max_samples": options.optimization_max_samples,
            "samples_per_scene": options.optimization_samples_per_scene, "batch_size": options.optimization_batch_size,
            "tune_learning_rates": options.tune_learning_rates,
        }.items() if value is not None}
        sensitivity = cfg.evaluation.sensitivity
        if options.sensitivity_enabled is not None:
            sensitivity = replace(sensitivity, enabled=options.sensitivity_enabled)
        cfg = replace(cfg, optimization=replace(cfg.optimization, **opt_overrides),
                      evaluation=replace(cfg.evaluation, sensitivity=sensitivity))
        metrics = [metric for metric in all_metrics if metric.spec.name not in options.exclude_metrics]
        metric_specs = {metric.spec.name: metric.spec for metric in metrics}

        avail, reason = adapter.check_available()
        caps = asdict(adapter.capabilities())
        if not avail:
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": reason, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": reason, "capabilities": caps}
            continue

        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        timings = {}
        dataset_started = perf_counter()
        scene_handles = []
        scene_errors = {}
        tuning_ids = {str(sid) for sid in cfg.dataset_options[ds_name].tuning_scenes}
        evaluation_ids = [sid for sid in adapter.scene_ids() if str(sid) not in tuning_ids]
        if options.max_scenes is not None:
            evaluation_ids = evaluation_ids[:options.max_scenes]
        for sid in evaluation_ids:
            try:
                scene_handles.append(adapter.load_scene(sid))
            except (ValueError, OSError, RuntimeError) as exc:
                scene_errors[str(sid)] = str(exc)
        if not scene_handles:
            msg = f"Dataset '{ds_name}' returned 0 scenes"
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": msg, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": msg, "capabilities": caps, "scene_errors": scene_errors}
            continue

        # 1. Paired evaluation across all scenes
        print(f"[{ds_name}] evaluating {len(scene_handles)} scenes", flush=True)
        started = perf_counter()
        try:
            df_pairs, statuses, scene_bundles = run_paired_protocol(scene_handles, metrics, cfg, ds_name, cache,
                checkpoints=ds_checkpoints.child("pairs") if ds_checkpoints else None)
        except (RuntimeError, OSError, ValueError) as exc:
            reason = f"Paired evaluation failed: {type(exc).__name__}: {exc}"
            for handle in scene_handles:
                handle.release()
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": reason, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": reason, "capabilities": caps}
            continue
        timings["paired"] = perf_counter() - started
        scene_errors.update({str(sid): b["error"] for sid, b in scene_bundles.items() if "error" in b})
        scene_bundles = {sid: b for sid, b in scene_bundles.items() if "error" not in b}
        if df_pairs.empty:
            msg = "No usable target/candidate pairs"
            dataset_statuses.append({"dataset": ds_name, "status": "unavailable", "reason": msg, **caps})
            manifest_datasets[ds_name] = {"status": "unavailable", "reason": msg, "capabilities": caps, "scene_errors": scene_errors}
            continue
        df_pairs.to_csv(ds_dir / "pairs_metrics.csv", index=False)
        (ds_dir / "pairs_metrics.partial.csv").unlink(missing_ok=True)
        coverage_rows = _metric_coverage("pairs", df_pairs, metric_specs)
        camera_rows = []
        for bundle in scene_bundles.values():
            frame = bundle["df"][["sample_uid", "scene", "anchor"]].copy()
            add_camera_columns(frame, bundle["suite"]["target_cam"], bundle["suite"]["candidate_cam"],
                               bundle["handle"].unit)
            camera_rows.append(frame)
        pd.concat(camera_rows, ignore_index=True).to_csv(ds_dir / "paired_cameras.csv", index=False)

        # 2. Distributions, outliers, correlations, rankings, sensitivity, separability
        dist_df = summarize_distributions(df_pairs, metric_specs, statuses, outlier_z_thresh=cfg.evaluation.outlier_z_thresh)
        dist_df.to_csv(ds_dir / "summary_distributions.csv", index=False)
        if not dist_df.empty:
            cross_dist_frames.append(dist_df.assign(dataset=ds_name))

        outliers_df = detect_outliers_and_disagreements(
            df_pairs, metric_specs, outlier_z_thresh=cfg.evaluation.outlier_z_thresh, top_n=12
        )
        outliers_df.to_csv(ds_dir / "outliers_and_disagreements.csv", index=False)

        if cfg.evaluation.correlations:
            corr_df = compute_correlation_matrix(df_pairs, metric_specs, method="spearman")
            rank_df = compute_ranking_table(df_pairs, metric_specs, top_k=cfg.evaluation.top_k,
                                            reference_pose_metric=cfg.evaluation.reference_pose_metric)
            corr_df.to_csv(ds_dir / "correlation_matrix.csv")
            rank_df.to_csv(ds_dir / "ranking_agreement.csv", index=False)
            for name in metric_specs:
                comparisons = rank_df[rank_df.metric == name] if not rank_df.empty else pd.DataFrame()
                finite = int(comparisons.spearman_rho.notna().sum()) if not comparisons.empty else 0
                coverage_rows.append({"stage": "ranking", "metric": name, "expected": len(comparisons),
                                      "finite": finite, "status": "ok" if finite and finite == len(comparisons)
                                      else "partial" if finite else "unavailable"})
            if not rank_df.empty:
                r_copy = rank_df.copy()
                r_copy.insert(0, "dataset", ds_name)
                cross_rank_frames.append(r_copy)
        else:
            corr_df, rank_df = pd.DataFrame(), pd.DataFrame()

        stage_errors = {}
        print(f"[{ds_name}] sensitivity analysis", flush=True)
        started = perf_counter()
        try:
            df_sens = ds_checkpoints.load("sensitivity") if ds_checkpoints else None
            if df_sens is None or not archived_views_available(df_sens, ds_dir):
                df_sens = run_sensitivity_protocol(
                    [b["handle"] for b in scene_bundles.values()], metrics, cfg, ds_name, cache)
                if ds_checkpoints:
                    ds_checkpoints.save("sensitivity", df_sens)
            else:
                print(f"[{ds_name}] resumed sensitivity analysis", flush=True)
        except (RuntimeError, OSError, ValueError) as exc:
            stage_errors["sensitivity"] = f"{type(exc).__name__}: {exc}"
            df_sens = pd.DataFrame()
            for bundle in scene_bundles.values():
                bundle["handle"].release()
        timings["sensitivity"] = perf_counter() - started
        if not df_sens.empty:
            df_sens.to_csv(ds_dir / "sensitivity_raw.csv", index=False)
            sensitivity_specs = dict(metric_specs)
            for name in ("depth_alignment", "depth_alignment_2pct", "depth_alignment_10pct", "surface_overlap", "depth_correspondence_error"):
                if name in df_sens:
                    sensitivity_specs[name] = MetricSpec(name, "reference", name != "depth_correspondence_error", (), False,
                                                         "Depth-backed view correspondence", "Requires valid depth maps")
            sens_df = summarize_sensitivity(df_sens, sensitivity_specs)
            sens_df.to_csv(ds_dir / "sensitivity_summary.csv", index=False)
        else:
            sens_df = pd.DataFrame()
        if cfg.evaluation.sensitivity.enabled:
            coverage_rows.extend(_metric_coverage("sensitivity", df_sens, metric_specs))
            settings = cfg.evaluation.sensitivity
            counts = {("translation", axis): len({0, *settings.trans_steps_m, *(-v for v in settings.trans_steps_m)})
                      for axis in ("right", "up", "forward")}
            counts.update({("rotation", axis): len({0, *settings.rot_steps_deg, *(-v for v in settings.rot_steps_deg)})
                           for axis in ("yaw", "pitch", "roll")})
            counts[("focal", "focal_ratio")] = len({1.0, *settings.focal_ratios})
            observed = df_sens.groupby(["scene", "anchor", "factor", "axis"]).size() if not df_sens.empty else {}
            pd.DataFrame([
                {"scene": sid, "anchor": anchor, "factor": factor, "axis": axis,
                 "requested": count, "accepted": int(observed.get((sid, anchor, factor, axis), 0))}
                for sid, bundle in scene_bundles.items() if bundle["handle"].capabilities.live_render
                for anchor in range(settings.n_anchors_per_scene) for (factor, axis), count in counts.items()
            ]).to_csv(ds_dir / "sensitivity_coverage.csv", index=False)

        sep_coverage = {}
        if cfg.evaluation.separability.enabled:
            print(f"[{ds_name}] separability analysis", flush=True)
            started = perf_counter()
            try:
                saved = ds_checkpoints.load("separability") if ds_checkpoints else None
                if saved is None or not archived_views_available(saved[0], ds_dir):
                    sep_pairs, sep_coverage = run_separability_protocol(scene_bundles, metrics, cfg, ds_name, cache)
                    if ds_checkpoints:
                        ds_checkpoints.save("separability", (sep_pairs, sep_coverage))
                else:
                    sep_pairs, sep_coverage = saved
                    print(f"[{ds_name}] resumed separability analysis", flush=True)
            except (RuntimeError, OSError, ValueError) as exc:
                stage_errors["separability"] = f"{type(exc).__name__}: {exc}"
                sep_pairs = pd.DataFrame()
                for bundle in scene_bundles.values():
                    bundle["handle"].release()
            timings["separability"] = perf_counter() - started
            coverage_rows.extend(_metric_coverage("separability", sep_pairs, metric_specs))
            sep_pairs.to_csv(ds_dir / "separability_pairs.csv", index=False)
            pd.DataFrame.from_dict(sep_coverage, orient="index").rename_axis("scene").to_csv(
                ds_dir / "separability_coverage.csv")
            sep_df, roc_curves = summarize_separability(sep_pairs, metric_specs)
            sep_df.to_csv(ds_dir / "separability_summary.csv", index=False)
            rules = sep_pairs.separability_rule.unique() if "separability_rule" in sep_pairs else []
            for name in metric_specs:
                expected = sum(not (name == "IoU" and rule.startswith("instance_miou")) for rule in rules)
                finite = int(sep_df.loc[sep_df.metric == name, "roc_auc"].notna().sum()) if not sep_df.empty else 0
                coverage_rows.append({"stage": "separability_auc", "metric": name, "expected": expected,
                                      "finite": finite, "status": "inapplicable" if len(rules) and not expected else
                                      "ok" if finite and finite == expected else "partial" if finite else "unavailable"})
            if not sep_df.empty:
                s_copy = sep_df.copy()
                s_copy.insert(0, "dataset", ds_name)
                cross_sep_frames.append(s_copy)
        else:
            sep_df, roc_curves = pd.DataFrame(), {}

        # 3. Optimization experiment
        started = perf_counter()
        try:
            saved = ds_checkpoints.load("tuning_complete") if ds_checkpoints else None
            if saved is None:
                saved = tune_learning_rates(adapter, cfg, ds_name, evaluation_ids, cache,
                    checkpoints=ds_checkpoints.child("tuning") if ds_checkpoints else None)
                if ds_checkpoints:
                    ds_checkpoints.save("tuning_complete", saved)
            else:
                print(f"[{ds_name}] resumed tuning results", flush=True)
            tuned_lrs, tuning_df, tuning_status, tuning_detail = saved
        except (RuntimeError, OSError) as exc:
            stage_errors["tuning"] = f"{type(exc).__name__}: {exc}"
            tuned_lrs, tuning_df, tuning_status, tuning_detail = {}, pd.DataFrame(), "unavailable", {"reason": str(exc)}
        timings["tuning"] = perf_counter() - started
        if cfg.optimization.tune_learning_rates and cfg.optimization.enabled:
            tuning_df.to_csv(ds_dir / "optimization_tuning.csv", index=False)
            (ds_dir / "optimization_tuning.partial.csv").unlink(missing_ok=True)
        print(f"[{ds_name}] optimization benchmark", flush=True)
        started = perf_counter()
        try:
            opt_res = run_optimization_benchmark(scene_bundles, metrics, cfg, ds_name, cache, tuned_lrs,
                                                 tuning_detail.get("selected_loss_keys"),
                                                 checkpoints=ds_checkpoints.child("optimization") if ds_checkpoints else None,
                                                 partial_dir=ds_dir if ds_checkpoints else None)
        except (RuntimeError, OSError, ValueError) as exc:
            stage_errors["optimization"] = f"{type(exc).__name__}: {exc}"
            opt_res = {"status": "unavailable", "reason": stage_errors["optimization"]}
            for bundle in scene_bundles.values():
                bundle["handle"].release()
        timings["optimization"] = perf_counter() - started
        gradient_checks = opt_res.get("gradient_checks", pd.DataFrame())
        if not gradient_checks.empty:
            gradient_checks.to_csv(ds_dir / "optimization_gradient_checks.csv", index=False)
        if opt_res.get("status") in {"ok", "partial"} and not opt_res["final"].empty:
            opt_res["trajectory"].to_csv(ds_dir / "optimization_trajectory.csv", index=False)
            summarize_checkpoints(opt_res["trajectory"], metric_specs).to_csv(
                ds_dir / "optimization_checkpoint_summary.csv", index=False)
            opt_res["final"].to_csv(ds_dir / "optimization_final.csv", index=False)
            opt_res["objective_trace"].to_csv(ds_dir / "optimization_objective_trace.csv", index=False)
            fin = opt_res["final"]
            opt_summary = _optimization_summary(fin, metric_specs, ["optimizer"])
            _optimization_summary(fin, metric_specs, ["optimizer", "difficulty"]).to_csv(
                ds_dir / "optimization_by_difficulty.csv", index=False)
            opt_summary.to_csv(ds_dir / "optimization_summary.csv", index=False)
            paired_optimizer_comparisons(fin, metric_specs).to_csv(ds_dir / "optimization_paired_comparisons.csv", index=False)
            thresholds = opt_res["threshold_sensitivity"]
            thresholds.to_csv(ds_dir / "optimization_thresholds.csv", index=False)
            opt_res["summary"] = opt_summary.copy()
            opt_summary.insert(0, "dataset", ds_name)
            cross_opt_frames.append(opt_summary)
        if opt_res.get("status") in {"ok", "partial"}:
            for path in ds_dir.glob("optimization_*.partial.csv"):
                path.unlink()
        if cfg.optimization.enabled:
            coverage_rows.extend(_metric_coverage("optimization", opt_res.get("trajectory", pd.DataFrame()), metric_specs))
        coverage_df = pd.DataFrame(coverage_rows)
        coverage_df.to_csv(ds_dir / "metric_stage_coverage.csv", index=False)
        stage_coverage = {stage: _coverage_status(group.to_dict("records"))
                          for stage, group in coverage_df.groupby("stage")} if not coverage_df.empty else {}

        # Optional human-aligned decisions supplement the independent reference labels.
        if human_profile is not None:
            human_frames = []
            for stage, frame in (("pairs", df_pairs), ("sensitivity", df_sens),
                                 ("separability", sep_pairs if cfg.evaluation.separability.enabled else pd.DataFrame()),
                                 ("optimization", opt_res.get("trajectory", pd.DataFrame()))):
                if frame.empty:
                    continue
                predictions = apply_threshold_profile(frame, human_profile)
                if not predictions.empty:
                    human_frames.append(predictions.assign(stage=stage))
            if human_frames:
                human_predictions = pd.concat(human_frames, ignore_index=True)
                human_predictions.to_csv(ds_dir / "human_threshold_predictions.csv", index=False)
                summary = summarize_threshold_predictions(human_predictions)
                summary.to_csv(ds_dir / "human_threshold_summary.csv", index=False)
                human_summary_frames.append(summary.assign(dataset=ds_name))

        # 4. Visual results & plots
        started = perf_counter()
        visual_cards: List[Dict[str, str]] = []
        plots: Dict[str, str] = {}
        if cfg.visualization.enabled:
            cards_dir = ds_dir / "visual_cards"
            if opt_res.get("visual_records"):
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
            run_settings={"split": cfg.dataset_options[ds_name].split, "n_scenes": len(scene_bundles),
                          "n_pairs": len(df_pairs), "image_size": cfg.image_size, "seed": cfg.seed,
                          "steps": cfg.optimization.steps, "learning_rate": cfg.optimization.lr},
        )
        shortfalls = {str(sid): {"requested": b["requested_pairs"], "accepted": len(b["df"])}
                      for sid, b in scene_bundles.items() if len(b["df"]) < b["requested_pairs"]}
        status = "partial" if scene_errors or shortfalls else "ok"
        timings["reporting"] = perf_counter() - started
        timings["total"] = perf_counter() - dataset_started
        pd.DataFrame([{"stage": stage, "elapsed_s": value} for stage, value in timings.items()]).to_csv(
            ds_dir / "stage_timings.csv", index=False)
        reason = "Some scenes could not provide the requested pairs" if status == "partial" else reason
        dataset_statuses.append(
            {"dataset": ds_name, "status": status, "reason": reason, "n_pairs": len(df_pairs), "n_scenes": len(scene_bundles)}
        )
        manifest_datasets[ds_name] = {
            "status": status,
            "reason": reason,
            "capabilities": caps,
            "n_pairs": int(len(df_pairs)),
            "n_scenes": len(scene_bundles),
            "scene_errors": scene_errors,
            "pair_shortfalls": shortfalls,
            "scene_capabilities": {str(sid): asdict(b["handle"].capabilities) for sid, b in scene_bundles.items()},
            "scene_render_metadata": {str(sid): b["handle"].render_metadata() for sid, b in scene_bundles.items()},
            "stage_timings_s": timings,
            "metric_statuses": statuses,
            "metric_stage_coverage": stage_coverage,
            "stage_errors": stage_errors,
            "excluded_metrics": options.exclude_metrics,
            "human_threshold_profile": str(cfg.evaluation.human_threshold_profile) if human_profile is not None else None,
            "gradient_check_status": ("disabled" if not cfg.optimization.enabled or not cfg.optimization.gradient_checks else
                                      "inapplicable" if not caps.get("differentiable_rgb") or
                                      not opt_res.get("gradient_checks_requested", False) else
                                      "ok" if not gradient_checks.empty and (gradient_checks.status == "ok").all()
                                      else "partial" if not gradient_checks.empty else "unavailable"),
            "optimization_status": opt_res.get("status"),
            "optimization_snapshot_steps": cfg.optimization.snapshot_steps() if cfg.optimization.enabled else [],
            "archived_scored_views": cfg.evaluation.archive_scored_views,
            "optimization_reason": opt_res.get("reason"),
            "optimizer_statuses": opt_res.get("optimizer_statuses", []),
            "tuning_status": tuning_status,
            "tuning_detail": tuning_detail,
            "tuned_learning_rates": tuned_lrs,
            "sensitivity_status": ("partial" if df_sens.attrs.get("skipped_scenes") else "ok") if not sens_df.empty
                                    else ("unavailable" if cfg.evaluation.sensitivity.enabled else "disabled"),
            "sensitivity_skipped_scenes": df_sens.attrs.get("skipped_scenes", {}),
            "separability_status": (
                "partial" if any(min(c["positive"], c["negative"]) < c.get("requested_per_class", 1)
                                 for c in sep_coverage.values()) else "ok"
            ) if not sep_df.empty else ("unavailable" if cfg.evaluation.separability.enabled else "disabled"),
            "separability_coverage": sep_coverage,
            "separability_reason": ("No reference group contains both similar and different scored pairs"
                                    if cfg.evaluation.separability.enabled and sep_df.empty else
                                    "See separability_coverage.csv for reference class counts"),
            "correlation_status": ("ok" if not corr_df.empty and not rank_df.empty
                                   and rank_df.spearman_rho.notna().any() else
                                   ("unavailable" if cfg.evaluation.correlations else "disabled")),
            "reports": report_paths,
        }
        if ds_checkpoints and not stage_errors:
            cross = {}
            for frames, key, start in zip((cross_sep_frames, cross_rank_frames, cross_opt_frames,
                                           cross_dist_frames, human_summary_frames),
                                          ("separability", "ranking", "optimization", "distribution", "human"), cross_start):
                if len(frames) > start:
                    cross[key] = frames[-1]
            ds_checkpoints.save("dataset_complete", {"manifest": manifest_datasets[ds_name],
                                                     "status": dataset_statuses[-1], "cross": cross,
                                                     "artifacts": [p.relative_to(ds_dir).as_posix() for p in ds_dir.rglob("*") if p.is_file()]})

    if human_summary_frames:
        pd.concat(human_summary_frames, ignore_index=True).to_csv(out_root / "cross_dataset_human_alignment.csv", index=False)

    # 6. Cross-dataset comparison report & plots
    cfg = base_cfg
    cross_sep_df = pd.concat(cross_sep_frames, ignore_index=True) if cross_sep_frames else pd.DataFrame()
    cross_rank_df = pd.concat(cross_rank_frames, ignore_index=True) if cross_rank_frames else pd.DataFrame()
    cross_opt_df = pd.concat(cross_opt_frames, ignore_index=True) if cross_opt_frames else pd.DataFrame()
    cross_dist_df = pd.concat(cross_dist_frames, ignore_index=True) if cross_dist_frames else pd.DataFrame()
    if not cross_sep_df.empty:
        cross_sep_df.to_csv(out_root / "cross_dataset_separability.csv", index=False)
    if not cross_rank_df.empty:
        cross_rank_df.to_csv(out_root / "cross_dataset_ranking.csv", index=False)
    if not cross_opt_df.empty:
        cross_opt_df.to_csv(out_root / "cross_dataset_optimization.csv", index=False)
    if not cross_dist_df.empty:
        cross_dist_df.to_csv(out_root / "cross_dataset_distributions.csv", index=False)

    cross_plots = (
        generate_cross_dataset_plots(cross_sep_df, cross_rank_df, out_root, dpi=cfg.visualization.dpi, cross_opt_df=cross_opt_df)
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
