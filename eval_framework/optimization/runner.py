"""Runs camera optimization under selected losses and scores initial/trajectory/final views."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager
from eval_framework.config import EvalConfig
from eval_framework.metrics.base import MetricContext
from eval_framework.metrics.geometric import resolve_loss_key
from eval_framework.metrics.perceptual import LPIPSMetric
from eval_framework.registry import METRIC_REGISTRY
from experiments.perturbations import cam_to_numpy
from experiments.protocols import _render_and_cache_views, evaluate_metric_suite


def _select_optimization_samples(
    scene_bundles: Dict[Any, Dict[str, Any]],
    max_samples: Optional[int],
) -> List[Dict[str, Any]]:
    """Select balanced representative samples across scenes for fair optimization comparison."""
    per_scene_lists = []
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
        # Median, then alternate across quantiles so small caps cover more than near starts.
        positions = [len(ordered) // 2, 0, len(ordered) - 1]
        for denominator in (4, 8, 16, 32, 64):
            if denominator > 2 * len(ordered):
                break
            positions.extend(i * (len(ordered) - 1) // denominator for i in range(1, denominator, 2))
        order = list(dict.fromkeys([*positions, *range(len(ordered))]))
        per_scene_lists.append((scene_id, sc, suite, df_s, ordered[order]))

    selected = []
    pos = 0
    while per_scene_lists:
        progressed = False
        for scene_id, sc, suite, df_s, indices in per_scene_lists:
            if pos < len(indices):
                pick = indices[pos]
                selected.append(
                    {
                        "scene_id": scene_id,
                        "handle": sc,
                        "sample_idx": int(pick),
                        "sample_uid": str(df_s.iloc[pick]["sample_uid"]),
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
) -> Dict[str, Any]:
    """Run existing `optim.optimize` across selected losses and evaluate all metrics on recovered views."""
    opt_cfg = cfg.optimization
    if not opt_cfg.enabled:
        return {"status": "disabled", "reason": "optimization.enabled is false"}

    samples = _select_optimization_samples(scene_bundles, opt_cfg.max_samples)
    if not samples:
        return {
            "status": "unavailable",
            "reason": f"Dataset '{dataset_name}' does not support live optimization or has 0 eligible samples",
        }

    try:
        import torch
        from config import LOGF_T, ROT_T, TRANS_FRAC, dev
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
        loss_key = resolve_loss_key(canonical)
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
    visual_records: Dict[str, Dict[str, Any]] = {}
    need_rgb = cfg.visualization.enabled or any("rgb" in metric.spec.required_inputs for metric in eval_metrics)
    need_masks = cfg.visualization.enabled or any("masks" in metric.spec.required_inputs for metric in eval_metrics)
    snap_steps = sorted({*range(0, opt_cfg.steps + 1, opt_cfg.snap_every), opt_cfg.steps})

    # Group samples by scene so scene meshes/points are reused cleanly.
    by_scene: Dict[Any, List[Dict[str, Any]]] = {}
    for s in samples:
        by_scene.setdefault(s["scene_id"], []).append(s)

    completed = {label: 0 for label, *_ in active_losses}
    skipped = {label: set() for label, *_ in active_losses}
    for scene_id, sc_samples in by_scene.items():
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
        thr_t = (TRANS_FRAC * (t_cam["t"] - pts.mean(0)).norm(dim=1).clamp_min(1e-6)
                 if pts is not None else torch.full_like(t_cam["t"][:, 0], 0.02 * sc.unit))

        def renderer_camera(c):
            reference = sc_samples[0]["initial_cam"]["t"]
            return {k: v.to(reference.device) for k, v in c.items()} if torch.is_tensor(reference) else cam_to_numpy(c)

        def view_valid(c):
            finite = torch.isfinite(c["t"]).all(1) & torch.isfinite(c["R"]).all((1, 2))
            finite &= torch.isfinite(c["K"]).all((1, 2)) & (c["K"][:, 0, 0] > 0) & (c["K"][:, 1, 1] > 0)
            valid = finite.cpu().numpy()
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
            )
            m_vals, _ = evaluate_metric_suite(eval_metrics, ctx)
            # Invalidate image/region metrics on out-of-bounds/invalid camera views rather than reporting target fallback.
            for m_obj in eval_metrics:
                if m_obj.spec.category in {"image", "perceptual", "region"}:
                    arr = m_vals[m_obj.spec.name]
                    arr[~valid_mask] = np.nan
                    m_vals[m_obj.spec.name] = arr

            n_b = len(sc_samples)
            pose_succ = (
                (pose_err["rot_deg"] < ROT_T)
                & (pose_err["trans_m"] * sc.unit < thr_t.detach().cpu().numpy())
                & (pose_err["logf"] < LOGF_T)
            )
            df_step = pd.DataFrame(
                {
                    "dataset": dataset_name,
                    "scene": [scene_id] * n_b,
                    "sample_uid": [s["sample_uid"] for s in sc_samples],
                    "optimizer": [opt_label] * n_b,
                    "step": [step] * n_b,
                    "view_valid": valid_mask,
                    "pose_success": pose_succ.astype(float),
                    "rot_deg": pose_err["rot_deg"],
                    "trans_m": pose_err["trans_m"],
                    "logf": pose_err["logf"],
                    "rotation_threshold_deg": ROT_T,
                    "translation_threshold_m": thr_t.detach().cpu().numpy() / sc.unit,
                    "log_focal_threshold": LOGF_T,
                }
            )
            for k, v in m_vals.items():
                df_step[k] = v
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
        for opt_label, loss_key, objective, rgb_loss in active_losses:
            if loss_key == "Reproj-px" and pts is None:
                skipped[opt_label].add("3D points unavailable")
                continue
            if rgb_loss:
                if not sc.capabilities.differentiable_rgb:
                    skipped[opt_label].add("Dataset has no differentiable RGB renderer")
                    continue
                if target_rgb is None:
                    with torch.no_grad():
                        target_rgb = sc.render_optimization_rgb(t_cam)

                def loss_fn(camera, target, ctx):
                    return objective(sc.render_optimization_rgb(camera), target_rgb)
            else:
                loss_fn = objective

            snaps: List[Dict[str, torch.Tensor]] = []
            rec = optimize(loss_fn, data, lr=opt_cfg.lr, steps=opt_cfg.steps, snaps=snaps, snap_steps=set(snap_steps))
            conv = metrics_from_record(rec)
            completed[opt_label] += 1
            for step_idx, snap_cam in zip(snap_steps, snaps, strict=True):
                if step_idx == 0:
                    df_step = df_init.copy()
                    df_step["optimizer"] = opt_label
                    views = init_views
                    valid_mask = init_valid
                else:
                    valid_mask = view_valid(snap_cam)
                    df_step, views = score_camera_batch(snap_cam, opt_label, step_idx, valid_mask)
                with torch.no_grad():
                    # Preserve pose/error rows for divergent cameras without rendering their objective.
                    objective_vals = np.full(len(sc_samples), np.nan)
                    if valid_mask.all() or not rgb_loss:
                        objective_vals = loss_fn(snap_cam, t_cam, data["ctx"]).detach().cpu().numpy()
                    df_step["objective_loss"] = objective_vals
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
        sc.release()

    df_traj = pd.concat(traj_rows, ignore_index=True) if traj_rows else pd.DataFrame()
    df_final = pd.concat(final_rows, ignore_index=True) if final_rows else pd.DataFrame()
    for label, loss_key, _, _ in active_losses:
        status = "ok" if completed[label] == len(by_scene) else ("partial" if completed[label] else "unavailable")
        opt_statuses.append({"optimizer": label, "loss_key": loss_key, "status": status,
                             "reason": " | ".join(sorted(skipped[label])) or "ok",
                             "n_scenes": completed[label]})
    status = "unavailable" if df_final.empty else ("ok" if all(s["status"] == "ok" for s in opt_statuses) else "partial")
    return {
        "status": status,
        "reason": "ok" if status == "ok" else "See per-optimizer availability",
        "optimizer_statuses": opt_statuses,
        "trajectory": df_traj,
        "final": df_final,
        "visual_records": visual_records,
    }
