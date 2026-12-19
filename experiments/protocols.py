"""Standard experiment protocols executing evaluation, sensitivity, separability, and optimization."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager, fingerprint_array_dict, fingerprint_payload
from eval_framework.config import DatasetOptions, EvalConfig
from eval_framework.datasets.base import SceneHandle
from eval_framework.metrics.base import MetricContext, MetricResult
from instance_metrics import instance_overlap
from experiments.perturbations import (
    build_pair_suite,
    build_sensitivity_suite,
    cam_to_numpy,
    compute_pose_errors_np,
    label_separability_pairs,
)


def _render_and_cache_views(
    scene_handle: SceneHandle,
    target_cam: Dict[str, Any],
    cand_cam: Dict[str, Any],
    cache: CacheManager,
    image_size: int,
    *,
    need_rgb: bool = True,
    need_masks: bool = True,
) -> Dict[str, Optional[np.ndarray]]:
    """Render (or load cached) target & candidate RGBs and optional instance masks."""
    ns = "renders/" + fingerprint_payload({
        "version": 2, "dataset": scene_handle.dataset_name, "scene": scene_handle.scene_id,
        "renderer": scene_handle.cache_identity(), "image_size": image_size,
        "rgb": need_rgb, "masks": need_masks,
    })

    def render(cam):
        parameters = cam_to_numpy(cam)
        size = len(parameters["t"])
        repeated = size > 1 and all(np.all(v == v[:1]) for v in parameters.values())
        if repeated:
            cam = {k: v[:1] for k, v in cam.items()}
            parameters = {k: v[:1] for k, v in parameters.items()}
        key = fingerprint_array_dict(parameters)
        payload = cache.load_npz(ns, key)
        if payload is None:
            payload = {}
            if need_rgb and scene_handle.capabilities.rgb:
                payload["rgb"] = scene_handle.render_rgb(cam)
            masks = scene_handle.render_masks(cam) if need_masks else None
            if masks is not None:
                payload["masks"] = masks
            cache.save_npz(ns, key, payload)
        if repeated:
            payload = {k: np.repeat(v, size, axis=0) for k, v in payload.items()}
        return payload

    t, c = render(target_cam), render(cand_cam)
    return {f"{role}_{modality}": views.get(modality)
            for role, views in (("target", t), ("candidate", c))
            for modality in ("rgb", "masks")}


def evaluate_metric_suite(
    metrics: List[Any],
    ctx: MetricContext,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    """Evaluate all selected metrics on a MetricContext, tracking availability cleanly."""
    values: Dict[str, np.ndarray] = {}
    statuses: Dict[str, Dict[str, str]] = {}
    n = len(ctx.target_cam["t"]) if ctx.target_cam is not None else len(ctx.target_rgb)

    for metric in metrics:
        res: MetricResult = metric.evaluate(ctx)
        statuses[metric.spec.name] = {
            "category": metric.spec.category,
            "higher_is_better": str(metric.spec.higher_is_better),
            "status": res.status,
            "reason": res.reason,
        }
        if res.status == "unavailable" or res.values is None:
            values[metric.spec.name] = np.full(n, np.nan, dtype=np.float64)
        else:
            scores = np.asarray(res.values, dtype=np.float64)
            if scores.shape != (n,):
                raise ValueError(f"{metric.spec.name} returned shape {scores.shape}, expected {(n,)}")
            values[metric.spec.name] = np.where(np.isfinite(scores), scores, np.nan)
            if not np.isfinite(scores).all() and res.status == "ok":
                statuses[metric.spec.name].update(status="partial", reason="Some pairs have undefined scores")
    return values, statuses


def run_paired_protocol(
    scene_handles: List[SceneHandle],
    metrics: List[Any],
    cfg: EvalConfig,
    dataset_name: str,
    cache: CacheManager,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]], Dict[Any, Dict[str, Any]]]:
    """Evaluate all metrics across sampled pairs for all scenes of one dataset."""
    ds_opts = cfg.dataset_options.get(dataset_name, DatasetOptions())
    need_rgb = cfg.visualization.enabled or any("rgb" in metric.spec.required_inputs for metric in metrics)
    need_masks = (cfg.visualization.enabled or cfg.evaluation.separability.enabled
                  or any("masks" in metric.spec.required_inputs for metric in metrics))
    rows = []
    scene_bundles: Dict[Any, Dict[str, Any]] = {}
    scene_statuses: Dict[str, List[Dict[str, str]]] = {}

    for idx, sc in enumerate(scene_handles):
        scene_seed = int(fingerprint_payload({"dataset": dataset_name, "scene": str(sc.scene_id), "protocol": "pairs"}), 16)
        rng = np.random.default_rng(cfg.seed + scene_seed)
        pair_limit = ds_opts.n_pairs_per_scene
        if cfg.evaluation.max_samples is not None:
            base, extra = divmod(cfg.evaluation.max_samples, len(scene_handles))
            pair_limit = min(pair_limit, base + int(idx < extra))
            if pair_limit == 0:
                break
        try:
            suite = build_pair_suite(sc, rng, pair_limit, ds_opts.perturbation_scales)
        except (ValueError, OSError) as exc:
            scene_bundles[sc.scene_id] = {"error": str(exc)}
            sc.release()
            continue

        if "target_rgb" in suite and suite["target_rgb"] is not None:
            views = {
                "target_rgb": suite["target_rgb"],
                "candidate_rgb": suite["candidate_rgb"],
                "target_masks": suite.get("target_masks"),
                "candidate_masks": suite.get("candidate_masks"),
            }
        else:
            views = _render_and_cache_views(
                sc, suite["target_cam"], suite["candidate_cam"], cache, cfg.image_size,
                need_rgb=need_rgb, need_masks=need_masks,
            )

        pose_err = compute_pose_errors_np(suite["candidate_cam"], suite["target_cam"], unit=sc.unit)
        ctx = MetricContext(
            dataset_name=dataset_name,
            scene_id=sc.scene_id,
            target_cam=suite["target_cam"],
            candidate_cam=suite["candidate_cam"],
            target_rgb=views["target_rgb"],
            candidate_rgb=views["candidate_rgb"],
            target_masks=views["target_masks"],
            candidate_masks=views["candidate_masks"],
            pts=sc.points_3d(512),
            cache=cache,
            tag="pairs",
        )
        metric_vals, statuses = evaluate_metric_suite(metrics, ctx)
        for name, status in statuses.items():
            scene_statuses.setdefault(name, []).append(status)

        region_miou = metric_vals.get("IoU")
        if cfg.evaluation.separability.enabled and region_miou is None and views["target_masks"] is not None:
            region_miou = np.asarray([
                instance_overlap(candidate, target)["instance_miou"]
                for candidate, target in zip(views["candidate_masks"], views["target_masks"])
            ])
        sep_labels, sep_rule = label_separability_pairs(pose_err, region_miou, cfg.evaluation.separability)
        sep_rules = np.full(len(sep_labels), sep_rule, dtype=object)
        if "reference_labels" in suite:
            explicit = suite["reference_labels"] >= 0
            sep_labels[explicit] = suite["reference_labels"][explicit]
            sep_rules[explicit] = "reference_labels"

        n = len(pose_err["rot_deg"])
        df_scene = pd.DataFrame(
            {
                "dataset": dataset_name,
                "scene": [sc.scene_id] * n,
                "sample_idx": np.arange(n),
                "sample_uid": [f"{dataset_name}_s{sc.scene_id}_{i:03d}" for i in range(n)],
                "perturbation_scale": suite["scales"],
                "rot_deg": pose_err["rot_deg"],
                "trans_m": pose_err["trans_m"],
                "logf": pose_err["logf"],
                "separability_label": sep_labels,
                "separability_rule": sep_rules,
            }
        )
        for m_name, vals in metric_vals.items():
            df_scene[m_name] = vals
        rows.append(df_scene)
        scene_bundles[sc.scene_id] = {
            "handle": sc,
            "suite": suite,
            "views": views,
            "df": df_scene,
            "requested_pairs": pair_limit,
        }
        sc.release()

    df_all = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    overall_statuses = {}
    for name, entries in scene_statuses.items():
        flags = {entry["status"] for entry in entries}
        status = next(iter(flags)) if len(flags) == 1 else "partial"
        reasons = sorted({entry["reason"] for entry in entries if entry["reason"] != "ok"})
        overall_statuses[name] = {**entries[0], "status": status, "reason": " | ".join(reasons) or "ok"}
    return df_all, overall_statuses, scene_bundles


def run_sensitivity_protocol(
    scene_handles: List[SceneHandle],
    metrics: List[Any],
    cfg: EvalConfig,
    dataset_name: str,
    cache: CacheManager,
) -> pd.DataFrame:
    """Evaluate all metrics across isolated translation, rotation, and focal sweeps."""
    if not cfg.evaluation.sensitivity.enabled:
        return pd.DataFrame()

    rows = []
    need_rgb = any("rgb" in metric.spec.required_inputs for metric in metrics)
    need_masks = any("masks" in metric.spec.required_inputs for metric in metrics)
    skipped = {}
    for sc in scene_handles:
        if not sc.capabilities.live_render:
            skipped[str(sc.scene_id)] = "Scene has no live renderer"
            continue
        scene_seed = int(fingerprint_payload({"dataset": dataset_name, "scene": str(sc.scene_id), "protocol": "sensitivity"}), 16)
        rng = np.random.default_rng(cfg.seed + scene_seed)
        try:
            suite = build_sensitivity_suite(sc, rng, cfg.evaluation.sensitivity)
        except ValueError as exc:
            skipped[str(sc.scene_id)] = str(exc)
            sc.release()
            continue
        if suite is None:
            skipped[str(sc.scene_id)] = "No valid sensitivity samples"
            sc.release()
            continue
        views = _render_and_cache_views(
            sc, suite["target_cam"], suite["candidate_cam"], cache, cfg.image_size,
            need_rgb=need_rgb, need_masks=need_masks,
        )
        pose_err = compute_pose_errors_np(suite["candidate_cam"], suite["target_cam"], unit=sc.unit)
        ctx = MetricContext(
            dataset_name=dataset_name,
            scene_id=sc.scene_id,
            target_cam=suite["target_cam"],
            candidate_cam=suite["candidate_cam"],
            target_rgb=views["target_rgb"],
            candidate_rgb=views["candidate_rgb"],
            target_masks=views["target_masks"],
            candidate_masks=views["candidate_masks"],
            pts=sc.points_3d(512),
            cache=cache,
            tag="sensitivity",
        )
        metric_vals, _ = evaluate_metric_suite(metrics, ctx)
        df_s = pd.DataFrame(suite["records"])
        df_s["dataset"] = dataset_name
        df_s["scene"] = sc.scene_id
        df_s["rot_deg"] = pose_err["rot_deg"]
        df_s["trans_m"] = pose_err["trans_m"]
        df_s["logf"] = pose_err["logf"]
        for m_name, vals in metric_vals.items():
            df_s[m_name] = vals
        rows.append(df_s)
        sc.release()

    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    result.attrs["skipped_scenes"] = skipped
    return result
