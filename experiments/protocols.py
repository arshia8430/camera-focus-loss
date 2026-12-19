"""Standard experiment protocols executing evaluation, sensitivity, separability, and optimization."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager, fingerprint_array_dict, fingerprint_payload
from eval_framework.config import DatasetOptions, EvalConfig
from eval_framework.datasets.base import SceneHandle
from eval_framework.metrics.base import MetricContext, MetricResult
from eval_framework.evaluation.view_reference import depth_view_reference
from instance_metrics import instance_overlap
from experiments.perturbations import (
    build_pair_suite,
    build_sensitivity_suite,
    cam_to_numpy,
    compute_pose_errors_np,
    label_separability_pairs,
    sample_scaled_cameras,
    apply_rotation_sweep,
    _index_cam,
    _concat_cams,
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
    need_depth: bool = False,
) -> Dict[str, Optional[np.ndarray]]:
    """Render (or load cached) target & candidate RGBs and optional instance masks."""
    ns = "renders/" + fingerprint_payload({
        "version": 2, "dataset": scene_handle.dataset_name, "scene": scene_handle.scene_id,
        "renderer": scene_handle.cache_identity(), "image_size": image_size,
        "rgb": need_rgb, "masks": need_masks, "depth": need_depth,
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
            depth = scene_handle.render_depth(cam) if need_depth else None
            if depth is not None:
                payload["depth"] = depth
            cache.save_npz(ns, key, payload)
        if repeated:
            payload = {k: np.repeat(v, size, axis=0) for k, v in payload.items()}
        return payload

    t, c = render(target_cam), render(cand_cam)
    return {f"{role}_{modality}": views.get(modality)
            for role, views in (("target", t), ("candidate", c))
            for modality in ("rgb", "masks", "depth")}


def _view_references(sc, suite, views):
    """Reference scores computed from scene observations, independent of selected evaluators."""
    references = {}
    if views.get("target_masks") is not None and views.get("candidate_masks") is not None:
        references["instance_miou"] = np.asarray([
            instance_overlap(candidate, target)["instance_miou"]
            for candidate, target in zip(views["candidate_masks"], views["target_masks"])
        ])
    if views.get("target_depth") is not None and views.get("candidate_depth") is not None:
        references.update(depth_view_reference(suite["candidate_cam"], suite["target_cam"],
                                               views["candidate_depth"], views["target_depth"], sc.unit))
    return references


def _reference_labels(suite, pose_err, references, sep_cfg):
    labels, rule = label_separability_pairs(pose_err, references.get("instance_miou"), sep_cfg,
                                          references.get("depth_alignment"))
    rules = np.full(len(labels), rule, dtype=object)
    if sep_cfg.reference in {"auto", "reference_labels"} and "reference_labels" in suite:
        explicit = suite["reference_labels"] >= 0
        labels[explicit] = suite["reference_labels"][explicit]
        rules[explicit] = "reference_labels"
    return labels, rules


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
            suite = build_pair_suite(sc, rng, pair_limit, ds_opts.perturbation_scales, ds_opts.n_anchors_per_scene)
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
                "target_depth": suite.get("target_depth"),
                "candidate_depth": suite.get("candidate_depth"),
            }
        else:
            views = _render_and_cache_views(
                sc, suite["target_cam"], suite["candidate_cam"], cache, cfg.image_size,
                need_rgb=need_rgb, need_masks=need_masks,
                need_depth=sc.capabilities.depth and (cfg.evaluation.correlations or cfg.evaluation.separability.enabled),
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
            extra={"unit": sc.unit},
        )
        metric_vals, statuses = evaluate_metric_suite(metrics, ctx)
        for name, status in statuses.items():
            scene_statuses.setdefault(name, []).append(status)

        references = _view_references(sc, suite, views)
        sep_labels, sep_rules = _reference_labels(suite, pose_err, references, cfg.evaluation.separability)

        n = len(pose_err["rot_deg"])
        df_scene = pd.DataFrame(
            {
                "dataset": dataset_name,
                "scene": [sc.scene_id] * n,
                "sample_idx": np.arange(n),
                "sample_uid": [f"{dataset_name}_s{sc.scene_id}_{i:03d}" for i in range(n)],
                "perturbation_scale": suite["scales"],
                "anchor": suite.get("anchors", np.zeros(n, dtype=int)),
                "rot_deg": pose_err["rot_deg"],
                "trans_m": pose_err["trans_m"],
                "logf": pose_err["logf"],
                "separability_label": sep_labels,
                "separability_rule": sep_rules,
            }
        )
        for m_name, vals in metric_vals.items():
            df_scene[m_name] = vals
        for name, vals in references.items():
            df_scene[name] = vals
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


def run_separability_protocol(scene_bundles, metrics, cfg, dataset_name, cache):
    """Build a dedicated reference-balanced test set without changing the paired ranking sample."""
    sep = cfg.evaluation.separability
    if not sep.enabled:
        return pd.DataFrame(), {}
    rows, coverage = [], {}
    for sid, bundle in scene_bundles.items():
        sc = bundle["handle"]
        if not sc.capabilities.live_render:
            seed = cfg.seed + int(fingerprint_payload(
                {"dataset": dataset_name, "scene": str(sid), "protocol": "separability"}), 16)
            rng = np.random.default_rng(seed)
            limit = max(len(bundle["df"]), sep.pairs_per_class_per_scene * sep.proposal_rounds * 6)
            suite = sc.get_prerendered_pairs(rng, max_pairs=limit)
            if suite is None:
                coverage[str(sid)] = {"source": "exported_pairs", "positive": 0, "negative": 0,
                                      "requested_per_class": sep.pairs_per_class_per_scene}
                continue
            pose = compute_pose_errors_np(suite["candidate_cam"], suite["target_cam"], unit=sc.unit)
            references = _view_references(sc, suite, suite)
            labels, rules = _reference_labels(suite, pose, references, sep)
            selected = np.zeros(len(labels), dtype=bool)
            for rule in np.unique(rules):
                for label in (0, 1):
                    eligible = np.flatnonzero((rules == rule) & (labels == label))
                    selected[rng.permutation(eligible)[:sep.pairs_per_class_per_scene]] = True
            coverage[str(sid)] = {"source": "exported_pairs", "positive": int((labels[selected] == 1).sum()),
                                  "negative": int((labels[selected] == 0).sum()),
                                  "excluded": int((labels == -1).sum()), "proposed": len(labels),
                                  "requested_per_class": sep.pairs_per_class_per_scene}
            if selected.any():
                ctx = MetricContext(dataset_name, sid, target_cam=_index_cam(suite["target_cam"], selected),
                                    candidate_cam=_index_cam(suite["candidate_cam"], selected),
                                    pts=sc.points_3d(512), cache=cache, tag="separability", extra={"unit": sc.unit},
                                    **{key: suite[key][selected] if suite.get(key) is not None else None
                                       for key in ("target_rgb", "candidate_rgb", "target_masks", "candidate_masks")})
                values, _ = evaluate_metric_suite(metrics, ctx)
                rows.append(pd.DataFrame({
                    "dataset": dataset_name, "scene": sid,
                    "sample_uid": [f"{dataset_name}_s{sid}_sep_{i:03d}" for i in np.flatnonzero(selected)],
                    "perturbation_scale": suite["scales"][selected],
                    "separability_label": labels[selected], "separability_rule": rules[selected],
                    **{key: value[selected] for key, value in {**pose, **references}.items()}, **values,
                }))
            sc.release()
            continue
        scene_sep = sep
        if sep.reference == "auto":
            scene_sep = replace(sep, reference=("instance_miou" if sc.capabilities.instance_masks else
                                                "depth_alignment" if sc.capabilities.depth else "pose"))
        rng = np.random.default_rng(cfg.seed + int(fingerprint_payload(
            {"dataset": dataset_name, "scene": str(sid), "protocol": "separability"}), 16))
        quota = sep.pairs_per_class_per_scene
        counts = {0: 0, 1: 0}
        proposed, rejected, excluded = 0, 0, 0
        accepted = []
        seen = set()
        for trial in range(sep.proposal_rounds):
            if min(counts.values()) >= quota:
                break
            try:
                gt = sc.sample_gt(rng)
            except ValueError as exc:
                coverage.setdefault(str(sid), {})["last_anchor_error"] = str(exc)
                continue
            target_parts, cand_parts, scales_parts = [], [], []
            for label, levels in ((1, [0.01, 0.02, 0.04, 0.08]), (0, [0.6, 1.0, 1.3, 1.6])):
                remaining = quota - counts[label]
                if remaining <= 0:
                    continue
                scales = np.resize(levels, max(8, remaining * 3)).astype(np.float32)
                # Large rotations around a safe eye make it possible to sample different views
                # even when large translations would leave the room.
                if label == 0 and trial % 2:
                    angles = rng.choice([-1, 1], len(scales)) * rng.uniform(45, 170, len(scales))
                    cand = apply_rotation_sweep(gt, angles, "yaw")
                    scales = np.full(len(scales), np.nan, dtype=np.float32)
                elif label == 1:
                    cand = sample_scaled_cameras(gt, rng, scales, sc.unit)
                else:
                    cand = sc.sample_scaled_cams(rng, scales, gt)
                proposed += len(scales)
                valid = np.asarray(sc.cam_valid(cand), dtype=bool)
                rejected += int((~valid).sum())
                if not valid.any():
                    continue
                n = int(valid.sum())
                target_parts.append({k: v[[0] * n] for k, v in gt.items()})
                cand_parts.append(_index_cam(cand, valid))
                scales_parts.append(scales[valid])
            if not cand_parts:
                continue
            suite = {"target_cam": _concat_cams(target_parts), "candidate_cam": _concat_cams(cand_parts),
                     "scales": np.concatenate(scales_parts)}
            views = _render_and_cache_views(sc, suite["target_cam"], suite["candidate_cam"], cache, cfg.image_size,
                                            need_rgb=False, need_masks=scene_sep.reference == "instance_miou",
                                            need_depth=scene_sep.reference == "depth_alignment" and sc.capabilities.depth)
            references = _view_references(sc, suite, views)
            pose = compute_pose_errors_np(suite["candidate_cam"], suite["target_cam"], unit=sc.unit)
            labels, rules = _reference_labels(suite, pose, references, scene_sep)
            excluded += int((labels == -1).sum())
            mask = np.zeros(len(labels), dtype=bool)
            cameras_np = {role: cam_to_numpy(suite[role]) for role in ("target_cam", "candidate_cam")}
            for i, label in enumerate(labels):
                if label < 0 or counts[label] >= quota:
                    continue
                key = fingerprint_array_dict({
                    **{f"t_{k}": v[i] for k, v in cameras_np["target_cam"].items()},
                    **{f"c_{k}": v[i] for k, v in cameras_np["candidate_cam"].items()},
                })
                if key in seen:
                    continue
                seen.add(key)
                mask[i] = True
                counts[label] += 1
            if mask.any():
                accepted.append({
                    "target_cam": _index_cam(suite["target_cam"], mask),
                    "candidate_cam": _index_cam(suite["candidate_cam"], mask),
                    "label": labels[mask], "rule": rules[mask], "scale": suite["scales"][mask],
                    "references": {key: value[mask] for key, value in references.items()},
                })
        coverage[str(sid)] = {**coverage.get(str(sid), {}), "source": "balanced_live",
                              "positive": counts[1], "negative": counts[0],
                              "requested_per_class": quota, "proposed": proposed,
                              "reference": scene_sep.reference,
                              "invalid_proposals": rejected, "intermediate_proposals": excluded}
        if accepted:
            t = _concat_cams([a["target_cam"] for a in accepted])
            c = _concat_cams([a["candidate_cam"] for a in accepted])
            views = _render_and_cache_views(sc, t, c, cache, cfg.image_size,
                                            need_rgb=any("rgb" in m.spec.required_inputs for m in metrics),
                                            need_masks=any("masks" in m.spec.required_inputs for m in metrics))
            ctx = MetricContext(dataset_name, sid, target_cam=t, candidate_cam=c,
                                target_rgb=views["target_rgb"], candidate_rgb=views["candidate_rgb"],
                                target_masks=views["target_masks"], candidate_masks=views["candidate_masks"],
                                pts=sc.points_3d(512), cache=cache, tag="separability", extra={"unit": sc.unit})
            values, _ = evaluate_metric_suite(metrics, ctx)
            pose = compute_pose_errors_np(c, t, unit=sc.unit)
            frame = pd.DataFrame({
                "dataset": dataset_name, "scene": sid,
                "sample_uid": [f"{dataset_name}_s{sid}_sep_{i:03d}" for i in range(len(pose["rot_deg"]))],
                "perturbation_scale": np.concatenate([a["scale"] for a in accepted]),
                "separability_label": np.concatenate([a["label"] for a in accepted]),
                "separability_rule": np.concatenate([a["rule"] for a in accepted]),
                **pose, **values,
                **{key: np.concatenate([a["references"].get(key, np.full(len(a["label"]), np.nan))
                                        for a in accepted])
                   for key in ("instance_miou", "surface_overlap", "depth_alignment")},
            })
            rows.append(frame)
        sc.release()
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), coverage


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
            extra={"unit": sc.unit},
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
