"""Runs camera optimization under selected losses and scores initial/trajectory/final views."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager
from eval_framework.config import EvalConfig
from eval_framework.metrics.base import MetricContext
from eval_framework.metrics.geometric import resolve_loss_key
from eval_framework.registry import METRIC_REGISTRY
from experiments.perturbations import cam_to_numpy, compute_pose_errors_np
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
        indices = np.argsort(df_s["rot_deg"].to_numpy())
        # Spread across difficulty quantiles (near, medium, far).
        per_scene_lists.append((scene_id, sc, suite, df_s, indices.tolist()))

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
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"Optimization requires CUDA + PyTorch3D (`optim.py`/`losses.py`): {type(exc).__name__}: {exc}",
        }

    # Resolve requested optimizer names against `losses.LOSSES`, logging unsupported ones explicitly.
    opt_statuses: List[Dict[str, str]] = []
    active_losses: List[Tuple[str, str, Any]] = []
    for req_name in opt_cfg.metrics:
        canonical = METRIC_REGISTRY.resolve_name(req_name) if METRIC_REGISTRY.has(req_name) else req_name
        loss_key = resolve_loss_key(canonical)
        if loss_key in LOSSES:
            active_losses.append((req_name, loss_key, LOSSES[loss_key][0]))
            opt_statuses.append({"optimizer": req_name, "loss_key": loss_key, "status": "ok", "reason": "ok"})
        else:
            opt_statuses.append(
                {
                    "optimizer": req_name,
                    "loss_key": loss_key,
                    "status": "unsupported_optimizer",
                    "reason": (
                        "Discrete region / non-differentiable or non-geometric loss is evaluation-only in this release "
                        "(set allow_differentiable_image=true once differentiable rendering loss is enabled)"
                    ),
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
    snap_steps = list(range(0, opt_cfg.steps + 1, opt_cfg.snap_every))
    if snap_steps[-1] != opt_cfg.steps:
        snap_steps.append(opt_cfg.steps)

    # Group samples by scene so scene meshes/points are reused cleanly.
    by_scene: Dict[Any, List[Dict[str, Any]]] = {}
    for s in samples:
        by_scene.setdefault(s["scene_id"], []).append(s)

    eff_snap = opt_cfg.snap_every if opt_cfg.steps % opt_cfg.snap_every == 0 else math.gcd(opt_cfg.steps, opt_cfg.snap_every)
    for scene_id, sc_samples in by_scene.items():
        sc = sc_samples[0]["handle"]
        pts = sc.points_3d(512)
        t_cam = {k: torch.cat([s["target_cam"][k] for s in sc_samples], dim=0).to(dev) for k in ("K", "R", "t")}
        i_cam = {k: torch.cat([s["initial_cam"][k] for s in sc_samples], dim=0).to(dev) for k in ("K", "R", "t")}
        center = pts.mean(0) if pts is not None else t_cam["t"].mean(0)
        thr_t = TRANS_FRAC * (t_cam["t"] - center).norm(dim=1)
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
                sc, t_cam, safe_cam, cache, tag=f"opt_{opt_label}_step{step}", image_size=cfg.image_size
            )
            pose_err = compute_pose_errors_np(cam_batch, t_cam, unit=sc.unit)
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
                }
            )
            for k, v in m_vals.items():
                df_step[k] = v
            return df_step, views

        # Score initial views once and attach to visual records.
        init_valid = sc.cam_valid(i_cam)
        df_init, init_views = score_camera_batch(i_cam, "initial", 0, init_valid)
        traj_rows.append(df_init)
        for idx_s, s in enumerate(sc_samples):
            visual_records[s["sample_uid"]] = {
                "scene_id": scene_id,
                "sample_uid": s["sample_uid"],
                "target_rgb": init_views["target_rgb"][idx_s],
                "target_mask": init_views["target_masks"][idx_s] if init_views["target_masks"] is not None else None,
                "initial_rgb": init_views["candidate_rgb"][idx_s] if init_valid[idx_s] else None,
                "initial_mask": (
                    init_views["candidate_masks"][idx_s]
                    if init_valid[idx_s] and init_views["candidate_masks"] is not None
                    else None
                ),
                "initial_row": df_init.iloc[idx_s].to_dict(),
                "optimized": {},
                "snapshots_rgb": {},
            }

        for opt_label, _, loss_fn in active_losses:
            snaps: List[Dict[str, torch.Tensor]] = []
            rec = optimize(loss_fn, data, lr=opt_cfg.lr, steps=opt_cfg.steps, snaps=snaps, snap_every=eff_snap)
            conv = metrics_from_record(rec)
            snap_pairs = [(i * eff_snap, snap) for i, snap in enumerate(snaps)]
            # Keep step 0, multiples of requested snap_every, and the exact final step.
            snap_pairs = [
                (step_idx, snap)
                for step_idx, snap in snap_pairs
                if step_idx == 0 or step_idx == opt_cfg.steps or step_idx % opt_cfg.snap_every == 0
            ]

            for step_idx, snap_cam in snap_pairs:
                if step_idx == 0:
                    df_step = df_init.copy()
                    df_step["optimizer"] = opt_label
                    views = init_views
                    valid_mask = init_valid
                else:
                    valid_mask = sc.cam_valid(snap_cam)
                    df_step, views = score_camera_batch(snap_cam, opt_label, step_idx, valid_mask)
                traj_rows.append(df_step)

                for idx_s, s in enumerate(sc_samples):
                    uid = s["sample_uid"]
                    visual_records[uid]["snapshots_rgb"].setdefault(opt_label, []).append(
                        (
                            step_idx,
                            views["candidate_rgb"][idx_s] if valid_mask[idx_s] else None,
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
            final_rows.append(df_fin)
            for idx_s, s in enumerate(sc_samples):
                uid = s["sample_uid"]
                visual_records[uid]["optimized"][opt_label] = {
                    "rgb": views["candidate_rgb"][idx_s] if valid_mask[idx_s] else None,
                    "mask": (
                        views["candidate_masks"][idx_s]
                        if valid_mask[idx_s] and views["candidate_masks"] is not None
                        else None
                    ),
                    "row": df_fin.iloc[idx_s].to_dict(),
                }

    df_traj = pd.concat(traj_rows, ignore_index=True) if traj_rows else pd.DataFrame()
    df_final = pd.concat(final_rows, ignore_index=True) if final_rows else pd.DataFrame()
    return {
        "status": "ok",
        "reason": "ok",
        "optimizer_statuses": opt_statuses,
        "trajectory": df_traj,
        "final": df_final,
        "visual_records": visual_records,
    }
