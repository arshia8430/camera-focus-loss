"""Standard experiment protocols executing evaluation, sensitivity, separability, and optimization."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager, fingerprint_array_dict
from eval_framework.config import EvalConfig
from eval_framework.datasets.base import SceneHandle
from eval_framework.metrics.base import MetricContext, MetricResult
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
    tag: str,
    image_size: int,
) -> Dict[str, Optional[np.ndarray]]:
    """Render (or load cached) target & candidate RGBs and optional instance masks."""
    t_np = cam_to_numpy(target_cam)
    c_np = cam_to_numpy(cand_cam)
    key = fingerprint_array_dict(
        {
            "t_K": t_np["K"],
            "t_R": t_np["R"],
            "t_t": t_np["t"],
            "c_K": c_np["K"],
            "c_R": c_np["R"],
            "c_t": c_np["t"],
            "img": np.asarray([image_size], dtype=np.int32),
        }
    )
    ns = f"renders/{scene_handle.dataset_name}/scene_{scene_handle.scene_id}_{tag}"
    cached = cache.load_npz(ns, key)
    if cached is not None:
        return {
            "target_rgb": cached["target_rgb"],
            "candidate_rgb": cached["candidate_rgb"],
            "target_masks": cached["target_masks"] if "target_masks" in cached else None,
            "candidate_masks": cached["candidate_masks"] if "candidate_masks" in cached else None,
        }

    # Optimize target rendering when all target cameras in a batch are identical (e.g., pair suite).
    same_target = (
        np.allclose(t_np["K"], t_np["K"][:1])
        and np.allclose(t_np["R"], t_np["R"][:1])
        and np.allclose(t_np["t"], t_np["t"][:1])
    )
    if same_target and len(t_np["t"]) > 1:
        single_t = {k: v[:1] for k, v in target_cam.items()}
        t_rgb_one = scene_handle.render_rgb(single_t)
        target_rgb = np.repeat(t_rgb_one, len(t_np["t"]), axis=0)
        t_mask_one = scene_handle.render_masks(single_t)
        target_masks = np.repeat(t_mask_one, len(t_np["t"]), axis=0) if t_mask_one is not None else None
    else:
        target_rgb = scene_handle.render_rgb(target_cam)
        target_masks = scene_handle.render_masks(target_cam)

    cand_rgb = scene_handle.render_rgb(cand_cam)
    cand_masks = scene_handle.render_masks(cand_cam)

    payload = {"target_rgb": target_rgb, "candidate_rgb": cand_rgb}
    if target_masks is not None and cand_masks is not None:
        payload["target_masks"] = target_masks
        payload["candidate_masks"] = cand_masks
    cache.save_npz(ns, key, payload)
    return {
        "target_rgb": target_rgb,
        "candidate_rgb": cand_rgb,
        "target_masks": target_masks,
        "candidate_masks": cand_masks,
    }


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
            values[metric.spec.name] = np.asarray(res.values, dtype=np.float64)
    return values, statuses


def run_paired_protocol(
    scene_handles: List[SceneHandle],
    metrics: List[Any],
    cfg: EvalConfig,
    dataset_name: str,
    cache: CacheManager,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]], Dict[Any, Dict[str, Any]]]:
    """Evaluate all metrics across sampled pairs for all scenes of one dataset."""
    ds_opts = cfg.dataset_options[dataset_name]
    rows = []
    scene_bundles: Dict[Any, Dict[str, Any]] = {}
    overall_statuses: Dict[str, Dict[str, str]] = {}

    for idx, sc in enumerate(scene_handles):
        rng = np.random.default_rng(cfg.seed + 1000 * (idx + 1) + abs(hash(str(sc.scene_id))) % 997)
        suite = build_pair_suite(sc, rng, ds_opts.n_pairs_per_scene, ds_opts.perturbation_scales)
        if cfg.evaluation.max_samples is not None:
            so_far = sum(len(r) for r in rows)
            rem = max(0, cfg.evaluation.max_samples - so_far)
            if rem == 0:
                break
            if len(suite["scales"]) > rem:
                suite = {
                    k: (
                        {ck: cv[:rem] for ck, cv in v.items()}
                        if isinstance(v, dict)
                        else (v[:rem] if v is not None else None)
                    )
                    for k, v in suite.items()
                }

        if "target_rgb" in suite and suite["target_rgb"] is not None:
            views = {
                "target_rgb": suite["target_rgb"],
                "candidate_rgb": suite["candidate_rgb"],
                "target_masks": suite.get("target_masks"),
                "candidate_masks": suite.get("candidate_masks"),
            }
        else:
            views = _render_and_cache_views(
                sc, suite["target_cam"], suite["candidate_cam"], cache, tag="pairs", image_size=cfg.image_size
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
        overall_statuses.update(statuses)

        region_miou = metric_vals.get("IoU")
        sep_labels, sep_rule = label_separability_pairs(pose_err, region_miou, cfg.evaluation.separability)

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
                "separability_rule": [sep_rule] * n,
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
        }

    df_all = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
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
    for idx, sc in enumerate(scene_handles):
        if not sc.capabilities.live_render:
            continue
        rng = np.random.default_rng(cfg.seed + 5000 + idx)
        suite = build_sensitivity_suite(sc, rng, cfg.evaluation.sensitivity)
        if suite is None:
            continue
        views = _render_and_cache_views(
            sc, suite["target_cam"], suite["candidate_cam"], cache, tag="sensitivity", image_size=cfg.image_size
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

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
