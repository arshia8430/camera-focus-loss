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
    vee = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0],
                    rel[:, 1, 0] - rel[:, 0, 1]], axis=1) * 0.5
    rot_deg = np.rad2deg(np.arctan2(np.linalg.norm(vee, axis=1), (trace - 1) * 0.5))
    trans_raw = np.linalg.norm(c["t"] - g["t"], axis=-1)
    trans_m = trans_raw / max(float(unit), 1e-12)
    logf = np.max(np.abs(np.log(np.maximum(c["K"][:, [0, 1], [0, 1]], 1e-8))
                         - np.log(np.maximum(g["K"][:, [0, 1], [0, 1]], 1e-8))), axis=1)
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


def sample_scaled_cameras(gt_cam, rng, scales, unit):
    """Apply mixed local translation, rotation and focal changes to one anchor."""
    from scipy.spatial.transform import Rotation

    gt = cam_to_numpy(gt_cam)
    n = len(scales)
    scales = np.asarray(scales)[:, None]
    r = gt["R"][0]
    offsets = rng.uniform(-1, 1, (n, 3)) * [1.5, 0.2, 1.0] * scales * unit
    angles = rng.uniform(-1, 1, (n, 3)) * [15, 85, 15] * scales
    focal = np.exp(rng.uniform(-1, 1, (n, 1)) * np.log(2) * scales)[:, 0]
    k = np.repeat(gt["K"], n, axis=0)
    k[:, 0, 0] *= focal
    k[:, 1, 1] *= focal
    return cam_to_backend({
        "K": k,
        "R": r @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix(),
        "t": gt["t"] + offsets @ r.T,
    }, gt_cam)


def build_pair_suite(
    scene_handle,
    rng: np.random.Generator,
    n_pairs: int,
    scales: Sequence[float],
    n_anchors: int = 1,
) -> Dict[str, Any]:
    """Sample valid target/candidate camera pairs spanning perturbation scales."""
    prerendered = scene_handle.get_prerendered_pairs(rng, max_pairs=n_pairs)
    if prerendered is not None:
        return prerendered
    if not scene_handle.capabilities.live_render:
        raise ValueError(f"No exported pairs for scene {scene_handle.scene_id}")

    n_anchors = min(n_anchors, n_pairs)
    base, remainder = divmod(n_pairs, n_anchors)
    suites = []
    for anchor in range(n_anchors):
        quota = base + int(anchor < remainder)
        try:
            suite = _sample_anchor_pairs(scene_handle, rng, quota, scales)
        except ValueError:
            continue
        suite["anchors"] = np.full(len(suite["scales"]), anchor, dtype=np.int32)
        suites.append(suite)
    if not suites:
        raise ValueError(f"Could not sample valid camera pairs for {scene_handle.dataset_name} scene {scene_handle.scene_id}")
    return {
        "target_cam": _concat_cams([s["target_cam"] for s in suites]),
        "candidate_cam": _concat_cams([s["candidate_cam"] for s in suites]),
        "scales": np.concatenate([s["scales"] for s in suites]),
        "anchors": np.concatenate([s["anchors"] for s in suites]),
    }


def _sample_anchor_pairs(scene_handle, rng, n_pairs, scales):
    gt = scene_handle.sample_gt(rng)
    levels = np.asarray(scales, dtype=np.float32)
    if not len(levels):
        levels = np.linspace(0.1, 1.0, min(5, n_pairs), dtype=np.float32)
    levels = rng.permutation(levels)
    quotas = np.bincount(np.arange(n_pairs) % len(levels), minlength=len(levels))
    collected_cams = []
    collected_scales = []
    for _ in range(12):
        if not quotas.any():
            break
        indices = np.repeat(np.arange(len(levels)), quotas * 3)
        # Near starts must be local to the actual anchor, including its roll. Native
        # coarse samplers can move the eye by a minimum distance even at scale zero.
        has_near = levels[indices] <= 0.1
        parts = []
        for near in (True, False):
            mask = has_near == near
            if mask.any():
                part = (sample_scaled_cameras(gt, rng, levels[indices][mask], scene_handle.unit) if near
                        else scene_handle.sample_scaled_cams(rng, levels[indices][mask], gt))
                parts.append((mask, part))
        order = np.argsort(np.concatenate([np.flatnonzero(mask) for mask, _ in parts]))
        cand = {key: value[order.tolist()] for key, value in _concat_cams([part for _, part in parts]).items()}
        valid = scene_handle.cam_valid(cand)
        take = np.zeros(len(indices), dtype=bool)
        for i in np.flatnonzero(quotas):
            eligible = np.flatnonzero(valid & (indices == i))[:quotas[i]]
            take[eligible] = True
            quotas[i] -= len(eligible)
        if take.any():
            collected_cams.append(_index_cam(cand, take))
            collected_scales.append(levels[indices[take]])

    if not collected_cams:
        raise ValueError(f"Could not sample valid camera pairs for {scene_handle.dataset_name} scene {scene_handle.scene_id}")

    cand_all = _concat_cams(collected_cams)
    scales_all = np.concatenate(collected_scales, axis=0)
    # Interleave proposal levels so a capped scene still spans its sampled range.
    groups = [np.flatnonzero(scales_all == scale) for scale in np.unique(scales_all)]
    order = np.concatenate([group for group in groups])
    positions = np.concatenate([np.arange(len(group)) for group in groups])
    order = order[np.argsort(positions, kind="stable")]
    cand_all = {k: v[order.tolist()] for k, v in cand_all.items()}
    scales_all = scales_all[order]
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

        trans_mags = sorted({0, *sens_cfg.trans_steps_m, *(-m for m in sens_cfg.trans_steps_m)})
        rot_mags = sorted({0, *sens_cfg.rot_steps_deg, *(-a for a in sens_cfg.rot_steps_deg)})
        for axis in ("right", "forward", "up"):
            add_sweep("translation", axis, trans_mags, apply_translation_sweep(gt, scene_handle.unit, trans_mags, axis))
        for axis in ("yaw", "pitch", "roll"):
            add_sweep("rotation", axis, rot_mags, apply_rotation_sweep(gt, rot_mags, axis))

        ratios = sorted({1.0, *sens_cfg.focal_ratios})
        add_sweep("focal", "focal_ratio", ratios, apply_focal_sweep(gt, ratios))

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
    depth_alignment: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Label pairs as 1 (similar view), 0 (different view), or -1 (intermediate/excluded).

    Uses 2D instance mIoU when available; falls back to pose thresholds otherwise.
    """
    n = len(pose_errors["rot_deg"])
    labels = np.full(n, -1, dtype=np.int32)
    mode = sep_cfg.reference
    for name, scores, positive, negative in (
        ("instance_miou", region_miou, sep_cfg.positive_miou_min, sep_cfg.negative_miou_max),
        ("depth_alignment", depth_alignment, sep_cfg.positive_depth_alignment_min, sep_cfg.negative_depth_alignment_max),
    ):
        if mode not in {"auto", name}:
            continue
        if scores is not None and np.isfinite(scores).any():
            finite = np.isfinite(scores)
            labels[finite & (scores >= positive)] = 1
            labels[finite & (scores <= negative)] = 0
            return labels, f"{name} (pos >= {positive}, neg <= {negative})"
        if mode == name:
            return labels, f"{name} unavailable"
    if mode == "reference_labels":
        return labels, "reference_labels"

    pos = (pose_errors["rot_deg"] <= sep_cfg.positive_rot_deg_max) & (
        pose_errors["trans_m"] <= sep_cfg.positive_trans_m_max
    ) & (pose_errors["logf"] <= sep_cfg.positive_logf_max)
    neg = (pose_errors["rot_deg"] >= sep_cfg.negative_rot_deg_min) | (
        pose_errors["trans_m"] >= sep_cfg.negative_trans_m_min
    ) | (pose_errors["logf"] >= sep_cfg.negative_logf_min)
    labels[pos] = 1
    labels[neg] = 0
    return labels, (
        f"pose_fallback (pos: rot<={sep_cfg.positive_rot_deg_max}deg & trans<={sep_cfg.positive_trans_m_max}m"
        f" & logf<={sep_cfg.positive_logf_max}; neg: rot>={sep_cfg.negative_rot_deg_min}deg"
        f" or trans>={sep_cfg.negative_trans_m_min}m or logf>={sep_cfg.negative_logf_min})"
    )
