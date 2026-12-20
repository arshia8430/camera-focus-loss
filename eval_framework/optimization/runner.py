"""Runs camera optimization under selected losses and scores initial/trajectory/final views."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager, fingerprint_array_dict
from eval_framework.checkpoint import write_partial_csv
from eval_framework.config import EvalConfig
from eval_framework.metrics.base import MetricContext
from eval_framework.metrics.geometric import resolve_loss_key, camera_loss_in_metres
from eval_framework.metrics.image import mse_pyramid_objective
from eval_framework.metrics.perceptual import LPIPSMetric
from eval_framework.registry import METRIC_REGISTRY
from eval_framework.view_archive import archive_scored_views, score_archived_rgb, archived_views_available
from experiments.perturbations import cam_to_numpy
from experiments.protocols import _render_and_cache_views, _view_references, evaluate_metric_suite


def _select_optimization_samples(
    scene_bundles: Dict[Any, Dict[str, Any]],
    max_samples: Optional[int],
    samples_per_scene: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Select balanced representative samples across scenes for fair optimization comparison."""
    per_scene_lists = []
    eligible_scenes = sum(b["handle"].capabilities.optimization for b in scene_bundles.values())
    per_scene_budget = max_samples // eligible_scenes if max_samples is not None and eligible_scenes else None
    if samples_per_scene is not None:
        per_scene_budget = min(per_scene_budget, samples_per_scene) if per_scene_budget is not None else samples_per_scene
    for scene_id, bundle in scene_bundles.items():
        sc = bundle["handle"]
        if not sc.capabilities.optimization:
            continue
        suite = bundle["suite"]
        df_s = bundle["df"]
        difficulty = np.maximum.reduce([
            df_s["rot_deg"].to_numpy() / 2.0,
            df_s["trans_m"].to_numpy() / 0.1,
            df_s["logf"].to_numpy() / 0.02,
        ])
        ordered = np.argsort(difficulty, kind="stable")
        # Cover the easy, medium and hard strata before filling finer quantiles.
        # A two-start budget preserves both extremes; a single start uses the median.
        positions = [0, len(ordered) // 2, len(ordered) - 1]
        if per_scene_budget == 2:
            positions = [0, len(ordered) - 1, len(ordered) // 2]
        elif per_scene_budget is not None and per_scene_budget <= 1:
            positions = [len(ordered) // 2, 0, len(ordered) - 1]
        # Within each stratum, favor a different target anchor where possible.
        anchors = df_s["anchor"].to_numpy() if "anchor" in df_s else np.zeros(len(ordered), dtype=int)
        bins = np.array_split(np.arange(len(ordered)), 3)
        used_anchors = set()
        for i, position in enumerate(positions):
            candidates = next((group for group in bins if position in group), np.array([position]))
            candidates = candidates[np.argsort(np.abs(candidates - position), kind="stable")]
            alternate = [p for p in candidates if anchors[ordered[p]] not in used_anchors]
            if alternate:
                positions[i] = alternate[0]
            used_anchors.add(anchors[ordered[positions[i]]])
        for denominator in (4, 8, 16, 32, 64):
            if denominator > 2 * len(ordered):
                break
            positions.extend(i * (len(ordered) - 1) // denominator for i in range(1, denominator, 2))
        order = list(dict.fromkeys([*positions, *range(len(ordered))]))
        strata = np.empty(len(ordered), dtype=object)
        for label, indices in zip(("near", "medium", "far"), np.array_split(ordered, 3)):
            strata[indices] = label
        if len(ordered) == 2:
            strata[ordered[-1]] = "far"
        per_scene_lists.append((scene_id, sc, suite, df_s, ordered[order][:samples_per_scene], strata, difficulty))

    selected = []
    pos = 0
    while per_scene_lists:
        progressed = False
        for scene_id, sc, suite, df_s, indices, strata, difficulty in per_scene_lists:
            if pos < len(indices):
                pick = indices[pos]
                selected.append(
                    {
                        "scene_id": scene_id,
                        "handle": sc,
                        "sample_idx": int(pick),
                        "sample_uid": str(df_s.iloc[pick]["sample_uid"]),
                        "difficulty": strata[pick],
                        "selection_error": float(difficulty[pick]),
                        "anchor": int(df_s.iloc[pick].get("anchor", 0)),
                        "perturbation_scale": float(df_s.iloc[pick].get("perturbation_scale", np.nan)),
                        "target_cam": {k: v[pick : pick + 1] for k, v in suite["target_cam"].items()},
                        "initial_cam": {k: v[pick : pick + 1] for k, v in suite["candidate_cam"].items()},
                    }
                )
                progressed = True
                if max_samples is not None and len(selected) >= max_samples:
                    return selected
        if not progressed:
            break
        pos += 1
    return selected


def run_optimization_benchmark(
    scene_bundles: Dict[Any, Dict[str, Any]],
    eval_metrics: List[Any],
    cfg: EvalConfig,
    dataset_name: str,
    cache: CacheManager,
    learning_rates: Optional[Dict[str, float]] = None,
    selected_loss_keys: Optional[Dict[str, str]] = None,
    checkpoints=None,
    partial_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run existing `optim.optimize` across selected losses and evaluate all metrics on recovered views."""
    opt_cfg = cfg.optimization
    pose_thresholds = opt_cfg.pose_success
    if not opt_cfg.enabled:
        return {"status": "disabled", "reason": "optimization.enabled is false"}

    samples = _select_optimization_samples(scene_bundles, opt_cfg.max_samples, opt_cfg.samples_per_scene)
    if not samples:
        return {
            "status": "unavailable",
            "reason": f"Dataset '{dataset_name}' does not support live optimization or has 0 eligible samples",
        }

    try:
        import torch
        from config import dev
        from losses import LOSSES
        from optim import metrics_from_record, optimize
        from utils import pose_errors
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"Optimization requires the PyTorch camera backend: {type(exc).__name__}: {exc}",
        }

    # Resolve requested optimizer names against `losses.LOSSES`, logging unsupported ones explicitly.
    opt_statuses: List[Dict[str, str]] = []
    active_losses = []
    selected_metrics = {m.spec.name: m for m in eval_metrics}
    for req_name in dict.fromkeys(opt_cfg.metrics):
        canonical = METRIC_REGISTRY.resolve_name(req_name) if METRIC_REGISTRY.has(req_name) else req_name
        if canonical == "MSE-Pyramid" and opt_cfg.allow_differentiable_image:
            active_losses.append((req_name, canonical, mse_pyramid_objective, True))
            continue
        loss_key = resolve_loss_key((selected_loss_keys or {}).get(req_name, canonical))
        if loss_key in LOSSES:
            active_losses.append((req_name, loss_key, LOSSES[loss_key][0], False))
            continue
        metric_type = METRIC_REGISTRY.get(canonical) if METRIC_REGISTRY.has(canonical) else None
        spec = getattr(metric_type, "spec", None)
        rgb_supported = spec is not None and spec.supports_optimization and spec.required_inputs == ("rgb",)
        if opt_cfg.allow_differentiable_image and rgb_supported:
            metric = selected_metrics.get(canonical)
            if metric is None:
                metric = (LPIPSMetric(checkpoint=cfg.metrics.checkpoints.lpips_net) if canonical == "LPIPS"
                          else METRIC_REGISTRY.get(canonical)())
            try:
                objective = metric.rgb_objective(dev)
            except Exception as exc:
                opt_statuses.append({"optimizer": req_name, "loss_key": canonical, "status": "unavailable", "reason": str(exc)})
                continue
            active_losses.append((req_name, canonical, objective, True))
        else:
            opt_statuses.append(
                {
                    "optimizer": req_name,
                    "loss_key": loss_key,
                    "status": "unsupported_optimizer",
                    "reason": ("Enable allow_differentiable_image for supported RGB objectives."
                               if rgb_supported
                               else "This metric has no differentiable objective"),
                }
            )

    if not active_losses:
        return {
            "status": "unavailable",
            "reason": "None of the configured optimization metrics are supported differentiable losses",
            "optimizer_statuses": opt_statuses,
        }

    traj_rows = []
    final_rows = []
    objective_rows = []
    gradient_rows = []
    threshold_rows = []
    visual_records: Dict[str, Dict[str, Any]] = {}
    need_rgb = cfg.visualization.enabled or cfg.evaluation.archive_scored_views or any("rgb" in metric.spec.required_inputs for metric in eval_metrics)
    need_masks = cfg.visualization.enabled or cfg.evaluation.archive_scored_views or any("masks" in metric.spec.required_inputs for metric in eval_metrics)
    snap_steps = opt_cfg.snapshot_steps()
    # Score expensive frozen encoders after releasing scene meshes. The archive
    # preserves the exact checkpoint inputs, allowing one encoder at a time.
    deferred_metrics = [m for m in eval_metrics if cfg.evaluation.archive_scored_views and
                        m.spec.category == "perceptual" and m.spec.required_inputs == ("rgb",)]
    inline_metrics = [m for m in eval_metrics if m not in deferred_metrics]

    # Group samples by scene so scene meshes/points are reused cleanly.
    by_scene: Dict[Any, List[Dict[str, Any]]] = {}
    for s in samples:
        by_scene.setdefault(s["scene_id"], []).append(s)

    work_batches = []
    for scene_id, scene_samples in by_scene.items():
        size = opt_cfg.batch_size or len(scene_samples)
        for start in range(0, len(scene_samples), size):
            work_batches.append((scene_id, start // size, scene_samples[start:start + size], start + size >= len(scene_samples)))

    completed = {label: 0 for label, *_ in active_losses}
    completed_scenes = {label: set() for label, *_ in active_losses}
    skipped = {label: set() for label, *_ in active_losses}
    for scene_id, batch_id, sc_samples, last_batch in work_batches:
        sc = sc_samples[0]["handle"]
        pts = sc.points_3d(512)
        if pts is not None and len(pts):
            pts = torch.as_tensor(pts, dtype=torch.float32, device=dev)
        else:
            pts = None

        def batch(field):
            return {k: torch.cat([torch.as_tensor(s[field][k], dtype=torch.float32, device=dev)
                                  for s in sc_samples]) for k in ("K", "R", "t")}

        t_cam, i_cam = batch("target_cam"), batch("initial_cam")
        if pose_thresholds.translation_m is not None:
            thr_t = torch.full_like(t_cam["t"][:, 0], pose_thresholds.translation_m * sc.unit)
        elif pts is not None:
            thr_t = pose_thresholds.translation_fraction * (t_cam["t"] - pts.mean(0)).norm(dim=1).clamp_min(1e-6)
        else:
            thr_t = torch.full_like(t_cam["t"][:, 0], pose_thresholds.translation_fallback_m * sc.unit)

        def renderer_camera(c):
            reference = sc_samples[0]["initial_cam"]["t"]
            return {k: v.to(reference.device) for k, v in c.items()} if torch.is_tensor(reference) else cam_to_numpy(c)

        def camera_finite(c):
            finite = torch.isfinite(c["t"]).all(1) & torch.isfinite(c["R"]).all((1, 2))
            finite &= torch.isfinite(c["K"]).all((1, 2)) & (c["K"][:, 0, 0] > 0) & (c["K"][:, 1, 1] > 0)
            return finite.cpu().numpy()

        def view_valid(c):
            valid = camera_finite(c)
            keep = np.flatnonzero(valid)
            if len(keep):
                indices = torch.as_tensor(keep, device=dev)
                valid[keep] = sc.cam_valid(renderer_camera({k: v[indices] for k, v in c.items()}))
            return valid

        data = {
            "cams": i_cam,
            "gt": t_cam,
            "ctx": {"pts": pts} if pts is not None else {},
            "thr_t": thr_t,
        }

        def score_camera_batch(cam_batch: Dict[str, Any], opt_label: str, step: int, valid_mask: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, Optional[np.ndarray]]]:
            safe_cam = {
                k: torch.where(
                    torch.as_tensor(valid_mask, device=dev).reshape(-1, *([1] * (v.ndim - 1))),
                    v,
                    t_cam[k],
                )
                for k, v in cam_batch.items()
            }
            views = _render_and_cache_views(
                sc, renderer_camera(t_cam), renderer_camera(safe_cam), cache, cfg.image_size,
                need_rgb=need_rgb, need_masks=need_masks,
                need_depth=(bool(eval_metrics) or cfg.evaluation.archive_scored_views) and sc.capabilities.depth,
            )
            err = pose_errors(cam_batch, t_cam)
            pose_err = {"rot_deg": err["rot_deg"].detach().cpu().numpy(),
                        "trans_m": err["trans"].detach().cpu().numpy() / sc.unit,
                        "logf": err["logf"].detach().cpu().numpy()}
            ctx = MetricContext(
                dataset_name=dataset_name,
                scene_id=scene_id,
                target_cam=t_cam,
                candidate_cam=cam_batch,
                target_rgb=views["target_rgb"],
                candidate_rgb=views["candidate_rgb"],
                target_masks=views["target_masks"],
                candidate_masks=views["candidate_masks"],
                pts=pts,
                cache=cache,
                tag=f"opt_{opt_label}_step{step}",
                extra={"unit": sc.unit},
            )
            m_vals, _ = evaluate_metric_suite(inline_metrics, ctx)
            # Invalidate image/region metrics on out-of-bounds/invalid camera views rather than reporting target fallback.
            for m_obj in inline_metrics:
                if m_obj.spec.category in {"image", "perceptual", "region"}:
                    arr = m_vals[m_obj.spec.name]
                    arr[~valid_mask] = np.nan
                    m_vals[m_obj.spec.name] = arr

            n_b = len(sc_samples)
            pose_succ = (
                (pose_err["rot_deg"] < pose_thresholds.rotation_deg)
                & (pose_err["trans_m"] * sc.unit < thr_t.detach().cpu().numpy())
                & (pose_err["logf"] < pose_thresholds.log_focal)
            )
            df_step = pd.DataFrame(
                {
                    "dataset": dataset_name,
                    "scene": [scene_id] * n_b,
                    "batch_id": batch_id,
                    "sample_uid": [s["sample_uid"] for s in sc_samples],
                    "difficulty": [s["difficulty"] for s in sc_samples],
                    "selection_error": [s["selection_error"] for s in sc_samples],
                    "anchor": [s["anchor"] for s in sc_samples],
                    "perturbation_scale": [s["perturbation_scale"] for s in sc_samples],
                    "optimizer": [opt_label] * n_b,
                    "step": [step] * n_b,
                    "view_valid": valid_mask,
                    "pose_success": pose_succ.astype(float),
                    "rot_deg": pose_err["rot_deg"],
                    "trans_m": pose_err["trans_m"],
                    "logf": pose_err["logf"],
                    "rotation_threshold_deg": pose_thresholds.rotation_deg,
                    "translation_threshold_m": thr_t.detach().cpu().numpy() / sc.unit,
                    "log_focal_threshold": pose_thresholds.log_focal,
                    "scene_units_per_metre": sc.unit,
                }
            )
            for k, v in m_vals.items():
                df_step[k] = v
            references = _view_references(sc, {"target_cam": t_cam, "candidate_cam": safe_cam}, views)
            for k, v in references.items():
                v[~valid_mask] = np.nan
                df_step[k] = v
            for key, array in cam_to_numpy(cam_batch).items():
                for j, component in enumerate(array.reshape(n_b, -1).T):
                    df_step[f"camera_{key}_{j}"] = component
            archive_scored_views(cfg, dataset_name, df_step, views, candidate_valid=valid_mask)
            return df_step, views

        # Score initial views once and attach to visual records.
        init_valid = view_valid(i_cam)
        df_init, init_views = score_camera_batch(i_cam, "initial", 0, init_valid)
        traj_rows.append(df_init)
        for idx_s, s in enumerate(sc_samples):
            if not cfg.visualization.enabled:
                break
            visual_records[s["sample_uid"]] = {
                "scene_id": scene_id,
                "sample_uid": s["sample_uid"],
                "target_rgb": init_views["target_rgb"][idx_s] if init_views["target_rgb"] is not None else None,
                "target_mask": init_views["target_masks"][idx_s] if init_views["target_masks"] is not None else None,
                "initial_rgb": init_views["candidate_rgb"][idx_s] if init_valid[idx_s] and init_views["candidate_rgb"] is not None else None,
                "initial_mask": (
                    init_views["candidate_masks"][idx_s]
                    if init_valid[idx_s] and init_views["candidate_masks"] is not None
                    else None
                ),
                "initial_row": df_init.iloc[idx_s].to_dict(),
                "optimized": {},
                "snapshots_rgb": {},
            }

        target_rgb = None
        hard_target_rgb = None
        if (batch_id == 0 and opt_cfg.gradient_checks and sc.capabilities.differentiable_rgb
                and any(rgb_loss for _, _, _, rgb_loss in active_losses)):
            from eval_framework.optimization.diagnostics import check_rgb_camera_gradients

            pick = min(range(len(sc_samples)), key=lambda index: sc_samples[index]["selection_error"])
            gradient_rows.extend(check_rgb_camera_gradients(
                sc, {key: value[pick:pick + 1] for key, value in i_cam.items()},
                {key: value[pick:pick + 1] for key, value in t_cam.items()},
                sc_samples[pick]["sample_uid"], opt_cfg.gradient_check_eps,
            ))
        camera_key = (fingerprint_array_dict(cam_to_numpy(t_cam)),
                      fingerprint_array_dict(cam_to_numpy(i_cam))) if checkpoints else None
        for opt_label, loss_key, objective, rgb_loss in active_losses:
            lr = (learning_rates or {}).get(opt_label, opt_cfg.image_lr if rgb_loss else opt_cfg.lr)
            checkpoint_key = [str(scene_id), batch_id, opt_label, loss_key, lr, camera_key,
                              [sample["sample_uid"] for sample in sc_samples]]
            saved = checkpoints.load(checkpoint_key) if checkpoints else None
            if saved is not None and all(archived_views_available(frame, Path(cfg.output_dir) / dataset_name)
                                         for frame in saved["trajectory"]):
                traj_rows.extend(saved["trajectory"])
                final_rows.append(saved["final"])
                objective_rows.append(saved["trace"])
                threshold_rows.extend(saved["thresholds"])
                if saved["finite"]:
                    completed[opt_label] += 1
                    completed_scenes[opt_label].add(scene_id)
                else:
                    skipped[opt_label].add(f"Scene {scene_id}: nonfinite objective or acceptance scores")
                for uid, record in saved["visuals"].items():
                    visual_records[uid]["optimized"][opt_label] = record["optimized"]
                    visual_records[uid]["snapshots_rgb"][opt_label] = record["snapshots"]
                print(f"[{dataset_name}] resumed scene {scene_id} batch {batch_id} {opt_label}", flush=True)
                continue
            traj_start, threshold_start = len(traj_rows), len(threshold_rows)
            if loss_key == "Reproj-px" and pts is None:
                skipped[opt_label].add("3D points unavailable")
                continue
            if rgb_loss:
                if not sc.capabilities.differentiable_rgb:
                    skipped[opt_label].add("Dataset has no differentiable RGB renderer")
                    continue
                if target_rgb is None:
                    try:
                        with torch.no_grad():
                            target_rgb = sc.render_optimization_rgb(t_cam)
                    except (RuntimeError, ValueError) as exc:
                        skipped[opt_label].add(f"Target RGB rendering failed: {exc}")
                        continue

                def loss_fn(camera, target, ctx):
                    return objective(sc.render_optimization_rgb(camera), target_rgb)
                guard = None
                if opt_cfg.guard_image_objective:
                    def rgb_tensor(rgb):
                        return torch.as_tensor(np.asarray(rgb).copy(), device=dev).permute(0, 3, 1, 2).float() / 255

                    if hard_target_rgb is None:
                        raw = init_views["target_rgb"]
                        if raw is None:
                            raw = sc.render_rgb(renderer_camera(t_cam))
                        hard_target_rgb = rgb_tensor(raw)

                    def guard(camera, target_indices=None):
                        valid = camera_finite(camera)
                        scores = torch.full((len(valid),), float("inf"), device=dev)
                        if valid.any():
                            idx = torch.as_tensor(np.flatnonzero(valid), device=dev)
                            render_cam = renderer_camera({k: v[idx] for k, v in camera.items()})
                            rgb, render_valid = sc.render_rgb_with_validity(render_cam)
                            if render_valid.any():
                                keep = torch.as_tensor(np.flatnonzero(render_valid), device=dev)
                                locations = idx[keep]
                                targets = locations if target_indices is None else target_indices[locations]
                                candidate = rgb_tensor(rgb[render_valid])
                                scores[locations] = objective(candidate, hard_target_rgb[targets])
                        return scores
            else:
                guard = None

                def loss_fn(camera, target, ctx):
                    return camera_loss_in_metres(objective, camera, target, ctx, sc.unit)

            snaps: List[Dict[str, torch.Tensor]] = []
            objective_trace, acceptance_trace = [], []
            camera_trace = [] if cfg.evaluation.archive_scored_views else None
            if dev.type == "cuda":
                torch.cuda.synchronize()
            started = perf_counter()
            try:
                rec = optimize(loss_fn, data, lr=lr, steps=opt_cfg.steps, snaps=snaps, snap_steps=set(snap_steps),
                               translation_scale=sc.unit, objective_trace=objective_trace, acceptance_fn=guard,
                               acceptance_trace=acceptance_trace, backtracks=opt_cfg.image_backtracks,
                               acceptance_subset_fn=guard, camera_trace=camera_trace,
                               rotation_threshold_deg=pose_thresholds.rotation_deg, log_focal_threshold=pose_thresholds.log_focal)
            except (RuntimeError, ValueError) as exc:
                skipped[opt_label].add(f"Scene {scene_id}: {type(exc).__name__}: {exc}")
                continue
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - started
            print(f"[{dataset_name}] scene {scene_id} batch {batch_id} {opt_label}: {elapsed:.1f} s", flush=True)
            conv = metrics_from_record(rec)
            objectives = torch.stack(objective_trace).cpu().numpy()
            acceptance = (torch.stack(acceptance_trace).cpu().numpy() if acceptance_trace
                          else np.full_like(objectives, np.nan))
            finite = bool(np.isfinite(objectives).all() and (guard is None or np.isfinite(acceptance).all()))
            if finite:
                completed[opt_label] += 1
                completed_scenes[opt_label].add(scene_id)
            else:
                skipped[opt_label].add(f"Scene {scene_id}: nonfinite objective or acceptance scores")
            trace_frame = pd.DataFrame({
                "dataset": dataset_name, "scene": scene_id, "optimizer": opt_label,
                "loss_key": loss_key,
                "sample_uid": np.tile([s["sample_uid"] for s in sc_samples], opt_cfg.steps + 1),
                "step": np.repeat(np.arange(opt_cfg.steps + 1), len(sc_samples)),
                "objective_loss": objectives.ravel(),
                "acceptance_loss": acceptance.ravel(),
                "rot_deg": (rec[:, 0] * pose_thresholds.rotation_deg).cpu().numpy().ravel(),
                "trans_m": (rec[:, 1] * thr_t[None] / sc.unit).cpu().numpy().ravel(),
                "logf": (rec[:, 2] * pose_thresholds.log_focal).cpu().numpy().ravel(),
                "normalized_pose_error": rec.max(dim=1).values.cpu().numpy().ravel(),
                "pose_success": (rec.max(dim=1).values < 1).cpu().numpy().ravel(),
                "rotation_threshold_deg": pose_thresholds.rotation_deg,
                "translation_threshold_m": np.tile(thr_t.cpu().numpy() / sc.unit, opt_cfg.steps + 1),
                "log_focal_threshold": pose_thresholds.log_focal,
                "difficulty": np.tile([s["difficulty"] for s in sc_samples], opt_cfg.steps + 1),
                "initial_pose_success": np.tile(df_init["pose_success"].to_numpy(), opt_cfg.steps + 1),
            })
            if camera_trace is not None:
                for key in ("K", "R", "t"):
                    values = torch.stack([camera[key] for camera in camera_trace]).cpu().numpy()
                    for component, column in enumerate(values.reshape(len(trace_frame), -1).T):
                        trace_frame[f"camera_{key}_{component}"] = column
            objective_rows.append(trace_frame)
            for multiplier in opt_cfg.pose_threshold_multipliers:
                scaled = metrics_from_record(rec / multiplier)
                threshold_rows.append(pd.DataFrame({
                    "scene": scene_id, "optimizer": opt_label, "loss_key": loss_key,
                    "sample_uid": [sample["sample_uid"] for sample in sc_samples],
                    "threshold_multiplier": multiplier,
                    "pose_success": scaled["succ_final"].cpu().numpy(),
                    "initial_pose_success": (rec[0].max(dim=0).values < multiplier).cpu().numpy(),
                    "ttc": scaled["ttc"].cpu().numpy(), "speed": scaled["speed"].cpu().numpy(),
                }))
            for step_idx, snap_cam in zip(snap_steps, snaps, strict=True):
                if step_idx == 0:
                    df_step = df_init.copy()
                    df_step["optimizer"] = opt_label
                    views = init_views
                    valid_mask = init_valid
                else:
                    valid_mask = view_valid(snap_cam)
                    df_step, views = score_camera_batch(snap_cam, opt_label, step_idx, valid_mask)
                df_step["initial_pose_success"] = df_init["pose_success"].to_numpy()
                df_step["valid_pose_success"] = (df_step["pose_success"] == 1) & df_step["view_valid"]
                df_step["objective_loss"] = objectives[step_idx]
                df_step["acceptance_loss"] = acceptance[step_idx]
                df_step["learning_rate"] = lr
                df_step["loss_key"] = loss_key
                df_step["image_guard"] = guard is not None
                traj_rows.append(df_step)

                for idx_s, s in enumerate(sc_samples):
                    uid = s["sample_uid"]
                    if uid not in visual_records:
                        continue
                    visual_records[uid]["snapshots_rgb"].setdefault(opt_label, []).append(
                        (
                            step_idx,
                            views["candidate_rgb"][idx_s] if valid_mask[idx_s] and views["candidate_rgb"] is not None else None,
                            views["candidate_masks"][idx_s]
                            if valid_mask[idx_s] and views["candidate_masks"] is not None
                            else None,
                            df_step.iloc[idx_s].to_dict(),
                        )
                    )

            # Record final step summary with convergence speed/ttc metrics.
            df_fin = df_step.copy()
            df_fin["ttc"] = conv["ttc"].detach().cpu().numpy()
            df_fin["speed"] = conv["speed"].detach().cpu().numpy()
            df_fin["speed90"] = conv["speed90"].detach().cpu().numpy()
            df_fin["first_hit_speed"] = conv["speed_hit"].detach().cpu().numpy()
            df_fin["pose_success"] = conv["succ_final"].detach().cpu().numpy()
            df_fin["valid_pose_success"] = (df_fin["pose_success"] == 1) & df_fin["view_valid"]
            df_fin["initial_pose_success"] = df_init["pose_success"].to_numpy()
            df_fin["newly_recovered"] = (df_fin["pose_success"] == 1) & (df_fin["initial_pose_success"] == 0)
            df_fin["lost_initial_success"] = (df_fin["pose_success"] == 0) & (df_fin["initial_pose_success"] == 1)
            df_fin["batch_time_s"] = elapsed
            df_fin["batch_size"] = len(sc_samples)
            df_fin["normalized_pose_error"] = conv["comp_final"].detach().cpu().numpy()
            final_rows.append(df_fin)
            for idx_s, s in enumerate(sc_samples):
                uid = s["sample_uid"]
                if uid not in visual_records:
                    continue
                visual_records[uid]["optimized"][opt_label] = {
                    "rgb": views["candidate_rgb"][idx_s] if valid_mask[idx_s] and views["candidate_rgb"] is not None else None,
                    "mask": (
                        views["candidate_masks"][idx_s]
                        if valid_mask[idx_s] and views["candidate_masks"] is not None
                        else None
                    ),
                    "row": df_fin.iloc[idx_s].to_dict(),
                }
            if checkpoints:
                visuals = {s["sample_uid"]: {
                    "optimized": visual_records[s["sample_uid"]]["optimized"][opt_label],
                    "snapshots": visual_records[s["sample_uid"]]["snapshots_rgb"][opt_label],
                } for s in sc_samples if s["sample_uid"] in visual_records}
                checkpoints.save(checkpoint_key, {"trajectory": traj_rows[traj_start:], "final": df_fin,
                    "trace": trace_frame, "thresholds": threshold_rows[threshold_start:],
                    "finite": finite, "visuals": visuals})
                if partial_dir is not None:
                    write_partial_csv(partial_dir / "optimization_final.partial.csv", final_rows)
                    write_partial_csv(partial_dir / "optimization_trajectory.partial.csv", traj_rows)
                    write_partial_csv(partial_dir / "optimization_objective_trace.partial.csv", objective_rows)
                    write_partial_csv(partial_dir / "optimization_thresholds.partial.csv", threshold_rows)
                print(f"[{dataset_name}] checkpoint saved: scene {scene_id} batch {batch_id} {opt_label}", flush=True)
        if last_batch:
            sc.release()

    df_traj = pd.concat(traj_rows, ignore_index=True) if traj_rows else pd.DataFrame()
    df_final = pd.concat(final_rows, ignore_index=True) if final_rows else pd.DataFrame()
    if deferred_metrics and not df_traj.empty:
        print(f"[{dataset_name}] batched perceptual checkpoint evaluation", flush=True)
        if checkpoints:
            for metric in deferred_metrics:
                name = metric.spec.name
                columns = ["sample_uid", "optimizer", "step", "target_view_file", "candidate_view_file"]
                row_hashes = pd.util.hash_pandas_object(df_traj[columns], index=False).to_numpy()
                key = ["deferred", name, fingerprint_array_dict({"rows": row_hashes})]
                saved = checkpoints.load(key)
                if saved is None:
                    scored, _ = score_archived_rgb(df_traj, Path(cfg.output_dir) / dataset_name,
                                                  dataset_name, [metric], cache)
                    saved = scored[name].to_numpy()
                    checkpoints.save(key, saved)
                df_traj[name] = saved
                if partial_dir is not None:
                    write_partial_csv(partial_dir / "optimization_trajectory.partial.csv", [df_traj])
        else:
            df_traj, _ = score_archived_rgb(df_traj, Path(cfg.output_dir) / dataset_name,
                                            dataset_name, deferred_metrics, cache)
        names = [metric.spec.name for metric in deferred_metrics]
        keys = ["scene", "sample_uid", "optimizer", "step"]
        if not df_final.empty:
            df_final = df_final.merge(df_traj[keys + names], on=keys, how="left", validate="one_to_one")
        scores = df_traj.set_index(["sample_uid", "optimizer", "step"])[names]
        for uid, record in visual_records.items():
            record["initial_row"].update(scores.loc[(uid, "initial", 0)].to_dict())
            for method, view in record["optimized"].items():
                view["row"].update(scores.loc[(uid, method, view["row"]["step"])].to_dict())
            for method, snapshots in record["snapshots_rgb"].items():
                for step, _, _, row in snapshots:
                    row.update(scores.loc[(uid, method, step)].to_dict())
    for label, loss_key, _, _ in active_losses:
        status = "ok" if completed[label] == len(work_batches) else ("partial" if completed[label] else "unavailable")
        opt_statuses.append({"optimizer": label, "loss_key": loss_key, "status": status,
                             "reason": " | ".join(sorted(skipped[label])) or "ok",
                             "n_scenes": len(completed_scenes[label]), "n_batches": completed[label],
                             "expected_batches": len(work_batches)})
    status = "unavailable" if df_final.empty else ("ok" if all(s["status"] == "ok" for s in opt_statuses) else "partial")
    return {
        "status": status,
        "reason": "ok" if status == "ok" else "See per-optimizer availability",
        "optimizer_statuses": opt_statuses,
        "trajectory": df_traj,
        "final": df_final,
        "objective_trace": pd.concat(objective_rows, ignore_index=True) if objective_rows else pd.DataFrame(),
        "gradient_checks": pd.DataFrame(gradient_rows),
        "gradient_checks_requested": opt_cfg.gradient_checks and any(rgb_loss for _, _, _, rgb_loss in active_losses),
        "threshold_sensitivity": pd.concat(threshold_rows, ignore_index=True) if threshold_rows else pd.DataFrame(),
        "visual_records": visual_records,
    }
