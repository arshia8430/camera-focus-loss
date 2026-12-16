"""Controlled camera perturbation sweeps and view-pair sampling protocols."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _is_torch_tensor(x: Any) -> bool:
    return not isinstance(x, np.ndarray) and hasattr(x, "detach") and hasattr(x, "device")


def _to_numpy(x: Any) -> np.ndarray:
    if _is_torch_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def cam_to_numpy(cam: Dict[str, Any]) -> Dict[str, np.ndarray]:
    return {k: _to_numpy(v).astype(np.float32) for k, v in cam.items()}


def cam_to_backend(cam: Dict[str, np.ndarray], like_cam: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numpy camera arrays to match `like_cam` tensor type/device if Torch-backed."""
    ref = like_cam["t"]
    if _is_torch_tensor(ref):
        import torch

        return {k: torch.as_tensor(v, dtype=torch.float32, device=ref.device) for k, v in cam.items()}
    return {k: np.asarray(v, dtype=np.float32) for k, v in cam.items()}


def _axis_angle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (np.eye(3) + s * K + (1.0 - c) * (K @ K)).astype(np.float32)


def compute_pose_errors_np(cam: Dict[str, Any], tgt: Dict[str, Any], unit: float = 1.0) -> Dict[str, np.ndarray]:
    """Compute rotation (deg), translation (m and raw), and |log focal| errors."""
    c, g = cam_to_numpy(cam), cam_to_numpy(tgt)
    rel = np.matmul(np.swapaxes(c["R"], -1, -2), g["R"])
    trace = np.trace(rel, axis1=-2, axis2=-1)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = np.rad2deg(np.arccos(cos_theta))
    trans_raw = np.linalg.norm(c["t"] - g["t"], axis=-1)
    trans_m = trans_raw / max(float(unit), 1e-12)
    logf = np.abs(np.log(np.maximum(c["K"][:, 0, 0], 1e-8)) - np.log(np.maximum(g["K"][:, 0, 0], 1e-8)))
    return {
        "rot_deg": rot_deg.astype(np.float32),
        "trans_raw": trans_raw.astype(np.float32),
        "trans_m": trans_m.astype(np.float32),
        "logf": logf.astype(np.float32),
    }


def apply_translation_sweep(
    gt_cam: Dict[str, Any],
    unit: float,
    steps_m: Sequence[float],
    axis: str = "right",
) -> Dict[str, Any]:
    """Generate pure translation perturbations along camera-local axis ('right', 'forward', or 'up')."""
    gt = cam_to_numpy(gt_cam)
    R0 = gt["R"][0]
    axis_map = {"right": R0[:, 0], "up": -R0[:, 1], "forward": R0[:, 2]}
    if axis not in axis_map:
        raise ValueError(f"Unknown translation axis '{axis}'")
    direction = axis_map[axis] / max(float(np.linalg.norm(axis_map[axis])), 1e-12)
    n = len(steps_m)
    offsets = np.asarray(steps_m, dtype=np.float32)[:, None] * float(unit) * direction[None, :]
    out = {
        "K": np.repeat(gt["K"][:1], n, axis=0),
        "R": np.repeat(gt["R"][:1], n, axis=0),
        "t": gt["t"][:1] + offsets,
    }
    return cam_to_backend(out, gt_cam)


def apply_rotation_sweep(
    gt_cam: Dict[str, Any],
    angles_deg: Sequence[float],
    axis: str = "yaw",
) -> Dict[str, Any]:
    """Generate pure rotation perturbations around camera-local yaw, pitch, or roll axes."""
    gt = cam_to_numpy(gt_cam)
    local_axes = {
        "yaw": np.array([0.0, 1.0, 0.0]),
        "pitch": np.array([1.0, 0.0, 0.0]),
        "roll": np.array([0.0, 0.0, 1.0]),
    }
    if axis not in local_axes:
        raise ValueError(f"Unknown rotation axis '{axis}'")
    R0 = gt["R"][0]
    Rs = np.stack([R0 @ _axis_angle_matrix(local_axes[axis], math.radians(float(a))) for a in angles_deg], axis=0)
    n = len(angles_deg)
    out = {
        "K": np.repeat(gt["K"][:1], n, axis=0),
        "R": Rs.astype(np.float32),
        "t": np.repeat(gt["t"][:1], n, axis=0),
    }
    return cam_to_backend(out, gt_cam)


def apply_focal_sweep(gt_cam: Dict[str, Any], ratios: Sequence[float]) -> Dict[str, Any]:
    """Generate pure focal-length perturbations keeping R, t, and principal point fixed."""
    gt = cam_to_numpy(gt_cam)
    n = len(ratios)
    Ks = np.repeat(gt["K"][:1], n, axis=0)
    r = np.asarray(ratios, dtype=np.float32)
    Ks[:, 0, 0] *= r
    Ks[:, 1, 1] *= r
    out = {
        "K": Ks,
        "R": np.repeat(gt["R"][:1], n, axis=0),
        "t": np.repeat(gt["t"][:1], n, axis=0),
    }
    return cam_to_backend(out, gt_cam)


def _concat_cams(cams: List[Dict[str, Any]]) -> Dict[str, Any]:
    if _is_torch_tensor(cams[0]["t"]):
        import torch

        return {k: torch.cat([c[k] for c in cams], dim=0) for k in cams[0]}
    return {k: np.concatenate([c[k] for c in cams], axis=0) for k in cams[0]}


def _index_cam(cam: Dict[str, Any], mask: np.ndarray) -> Dict[str, Any]:
    if _is_torch_tensor(cam["t"]):
        import torch

        idx = torch.as_tensor(np.nonzero(mask)[0], dtype=torch.long, device=cam["t"].device)
        return {k: v[idx] for k, v in cam.items()}
    return {k: v[mask] for k, v in cam.items()}


def build_pair_suite(
    scene_handle,
    rng: np.random.Generator,
    n_pairs: int,
    scales: Sequence[float],
) -> Dict[str, Any]:
    """Sample valid target/candidate camera pairs spanning perturbation scales."""
    prerendered = scene_handle.get_prerendered_pairs(rng, max_pairs=n_pairs)
    if prerendered is not None:
        return prerendered

    gt = scene_handle.sample_gt(rng)
    collected_cams = []
    collected_scales = []
    attempts = 0
    needed = n_pairs
    while needed > 0 and attempts < 12:
        attempts += 1
        batch_n = max(needed * 3, 24)
        cand, s_vals = scene_handle.sample_random_cams(rng, batch_n, gt)
        valid = scene_handle.cam_valid(cand)
        if valid.any():
            valid_cam = _index_cam(cand, valid)
            valid_s = np.asarray(s_vals, dtype=np.float32)[valid]
            take = min(needed, len(valid_s))
            mask = np.zeros(len(valid_s), dtype=bool)
            mask[:take] = True
            collected_cams.append(_index_cam(valid_cam, mask))
            collected_scales.append(valid_s[:take])
            needed -= take

    if not collected_cams:
        raise RuntimeError(f"Could not sample valid camera pairs for {scene_handle.dataset_name} scene {scene_handle.scene_id}")

    cand_all = _concat_cams(collected_cams)
    scales_all = np.concatenate(collected_scales, axis=0)
    n_actual = len(scales_all)
    gt_np = cam_to_numpy(gt)
    target_cam = cam_to_backend(
        {k: np.repeat(gt_np[k][:1], n_actual, axis=0) for k in ("K", "R", "t")},
        gt,
    )
    return {
        "target_cam": target_cam,
        "candidate_cam": cand_all,
        "scales": scales_all,
    }


def build_sensitivity_suite(
    scene_handle,
    rng: np.random.Generator,
    sens_cfg,
) -> Optional[Dict[str, Any]]:
    """Build controlled isolated translation, rotation, and focal sweeps around valid anchors."""
    if not scene_handle.capabilities.live_render:
        return None

    target_parts, cand_parts, records = [], [], []
    for anchor_idx in range(sens_cfg.n_anchors_per_scene):
        gt = scene_handle.sample_gt(rng)
        gt_np = cam_to_numpy(gt)

        def add_sweep(factor: str, axis_label: str, magnitudes: Sequence[float], sweep_cam: Dict[str, Any]):
            valid = scene_handle.cam_valid(sweep_cam)
            # Keep focal sweeps even if near-plane checks fluctuate slightly? Respect cam_valid uniformly.
            if not valid.any():
                return
            valid_cam = _index_cam(sweep_cam, valid)
            mags = np.asarray(magnitudes, dtype=np.float32)[valid]
            n_ok = len(mags)
            target_parts.append(
                cam_to_backend({k: np.repeat(gt_np[k][:1], n_ok, axis=0) for k in ("K", "R", "t")}, gt)
            )
            cand_parts.append(valid_cam)
            for mag in mags.tolist():
                records.append({"anchor": anchor_idx, "factor": factor, "axis": axis_label, "magnitude": float(mag)})

        # Translation along +/- right and forward
        trans_mags = [-m for m in reversed(sens_cfg.trans_steps_m)] + list(sens_cfg.trans_steps_m)
        add_sweep("translation", "right", trans_mags, apply_translation_sweep(gt, scene_handle.unit, trans_mags, "right"))
        add_sweep("translation", "forward", sens_cfg.trans_steps_m, apply_translation_sweep(gt, scene_handle.unit, sens_cfg.trans_steps_m, "forward"))

        # Rotation along yaw and pitch
        rot_mags = [-a for a in reversed(sens_cfg.rot_steps_deg)] + list(sens_cfg.rot_steps_deg)
        add_sweep("rotation", "yaw", rot_mags, apply_rotation_sweep(gt, rot_mags, "yaw"))
        add_sweep("rotation", "pitch", sens_cfg.rot_steps_deg, apply_rotation_sweep(gt, sens_cfg.rot_steps_deg, "pitch"))

        # Focal length ratios
        add_sweep("focal", "focal_ratio", sens_cfg.focal_ratios, apply_focal_sweep(gt, sens_cfg.focal_ratios))

    if not records:
        return None
    return {
        "target_cam": _concat_cams(target_parts),
        "candidate_cam": _concat_cams(cand_parts),
        "records": records,
    }


def label_separability_pairs(
    pose_errors: Dict[str, np.ndarray],
    region_miou: Optional[np.ndarray],
    sep_cfg,
) -> Tuple[np.ndarray, str]:
    """Label pairs as 1 (similar view), 0 (different view), or -1 (intermediate/excluded).

    Uses 2D instance mIoU when available; falls back to pose thresholds otherwise.
    """
    n = len(pose_errors["rot_deg"])
    labels = np.full(n, -1, dtype=np.int32)
    if region_miou is not None and np.isfinite(region_miou).any():
        pos = np.isfinite(region_miou) & (region_miou >= sep_cfg.positive_miou_min)
        neg = np.isfinite(region_miou) & (region_miou <= sep_cfg.negative_miou_max)
        labels[pos] = 1
        labels[neg] = 0
        return labels, f"instance_miou (pos >= {sep_cfg.positive_miou_min}, neg <= {sep_cfg.negative_miou_max})"

    pos = (pose_errors["rot_deg"] <= sep_cfg.positive_rot_deg_max) & (
        pose_errors["trans_m"] <= sep_cfg.positive_trans_m_max
    )
    neg = (pose_errors["rot_deg"] >= sep_cfg.negative_rot_deg_min) | (
        pose_errors["trans_m"] >= sep_cfg.negative_trans_m_min
    )
    labels[pos] = 1
    labels[neg] = 0
    return labels, (
        f"pose_fallback (pos: rot<={sep_cfg.positive_rot_deg_max}deg & trans<={sep_cfg.positive_trans_m_max}m; "
        f"neg: rot>={sep_cfg.negative_rot_deg_min}deg or trans>={sep_cfg.negative_trans_m_min}m)"
    )
