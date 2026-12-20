"""Metric-to-metric correlation matrices and ranking agreement evaluations."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def rank_agreement(score: np.ndarray, reference_similarity: np.ndarray, k: int = 10) -> Tuple[float, float, float, float]:
    """Compute Spearman, Kendall, NDCG@k, and Top-k overlap when higher = more similar."""
    valid = np.isfinite(score) & np.isfinite(reference_similarity)
    if valid.sum() < 4:
        return (np.nan, np.nan, np.nan, np.nan)
    s = score[valid]
    r = reference_similarity[valid]
    if np.std(s) <= 1e-12 or np.std(r) <= 1e-12:
        return (np.nan, np.nan, np.nan, np.nan)

    rho = float(stats.spearmanr(s, r)[0])
    tau = float(stats.kendalltau(s, r)[0])
    n = len(r)
    # Selecting every item makes overlap trivially one and is not a top-k test.
    k_eff = min(int(k), n - 1)
    rel = stats.rankdata(r) - 1.0  # higher reference similarity -> higher relevance
    disc = 1.0 / np.log2(np.arange(2, k_eff + 2))
    ideal = np.sort(rel)[::-1][:k_eff]
    denom = float((ideal * disc).sum())

    def top_weights(values):
        order = np.argsort(-values, kind="stable")
        cuts = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, n]
        weights = np.zeros(n)
        dcg = 0.0
        for start, end in zip(cuts[:-1], cuts[1:]):
            if start >= k_eff:
                break
            stop = min(end, k_eff)
            members = order[start:end]
            weights[members] = (stop - start) / len(members)
            dcg += rel[members].mean() * disc[start:stop].sum()
        return weights, dcg

    selected, dcg = top_weights(s)
    reference, _ = top_weights(r)
    ndcg = float(dcg / denom) if denom > 0 else np.nan
    overlap = float(selected @ reference / k_eff)
    return rho, tau, ndcg, overlap


def _oriented_series(df: pd.DataFrame, metric_specs: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Return metrics aligned so larger values always indicate higher similarity."""
    oriented: Dict[str, np.ndarray] = {}
    for name, spec in metric_specs.items():
        if name not in df.columns:
            continue
        vals = df[name].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).any():
            continue
        oriented[name] = vals if spec.higher_is_better else -vals

    for err_col, label in [("rot_deg", "-rot_deg"), ("trans_m", "-trans_m"), ("logf", "-logf")]:
        if err_col in df.columns:
            vals = df[err_col].to_numpy(dtype=np.float64)
            if np.isfinite(vals).any():
                oriented[label] = -vals
    for column in ("depth_alignment", "surface_overlap", "instance_miou", "depth_correspondence_error"):
        if column in df:
            values = df[column].to_numpy(dtype=np.float64)
            if np.isfinite(values).any():
                oriented[column] = -values if column == "depth_correspondence_error" else values
    return oriented


def compute_correlation_matrix(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute pairwise correlation matrix across aligned metrics and pose errors."""
    oriented = _oriented_series(df, metric_specs)
    names = list(oriented.keys())
    mat = np.full((len(names), len(names)), np.nan, dtype=np.float64)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            va, vb = oriented[a], oriented[b]
            valid = np.isfinite(va) & np.isfinite(vb)
            if valid.sum() < 4 or np.std(va[valid]) <= 1e-12 or np.std(vb[valid]) <= 1e-12:
                continue
            if method == "kendall":
                mat[i, j] = float(stats.kendalltau(va[valid], vb[valid])[0])
            else:
                mat[i, j] = float(stats.spearmanr(va[valid], vb[valid])[0])
    return pd.DataFrame(mat, index=names, columns=names)


def compute_ranking_table(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
    top_k: int = 10,
    reference_pose_metric: str = "SE3-geo",
) -> pd.DataFrame:
    """Rank every metric against standard pose and view-overlap references (per-scene averaged)."""
    oriented = _oriented_series(df, metric_specs)
    references: List[Tuple[str, str, np.ndarray]] = []
    if "-rot_deg" in oriented:
        references.append(("Pose (-rot_deg)", "-rot_deg", oriented["-rot_deg"]))
    if "-trans_m" in oriented:
        references.append(("Pose (-trans_m)", "-trans_m", oriented["-trans_m"]))
    if "-logf" in oriented:
        references.append(("Pose (-logf)", "-logf", oriented["-logf"]))
    if reference_pose_metric in metric_specs and reference_pose_metric in oriented:
        direction = "" if metric_specs[reference_pose_metric].higher_is_better else "-"
        references.append((f"Pose ({direction}{reference_pose_metric})", reference_pose_metric, oriented[reference_pose_metric]))
    if "IoU" in oriented:
        references.append(("Region (IoU)", "IoU", oriented["IoU"]))
    elif "instance_miou" in oriented:
        references.append(("Region (mIoU)", "instance_miou", oriented["instance_miou"]))
    if "DINOv2" in oriented:
        references.append(("Perceptual (DINOv2)", "DINOv2", oriented["DINOv2"]))
    for column, title in (("depth_alignment", "Depth-aligned surface"), ("surface_overlap", "Shared visible surface")):
        if column in df and df[column].notna().any():
            references.append((title, column, df[column].to_numpy(dtype=float)))
    if "depth_correspondence_error" in oriented:
        references.append(("Depth correspondence (-error)", "depth_correspondence_error", oriented["depth_correspondence_error"]))

    rows = []
    scenes = df["scene"].unique().tolist() if "scene" in df.columns else [None]
    for m_name, spec in metric_specs.items():
        if m_name not in oriented:
            continue
        score = oriented[m_name]
        for ref_name, ref_metric, ref_vals in references:
            if m_name == ref_metric:
                continue
            scene_metrics = []
            for sc in scenes:
                mask = (df["scene"] == sc).to_numpy() if sc is not None else np.ones(len(df), dtype=bool)
                anchors = df["anchor"].to_numpy() if "anchor" in df else np.zeros(len(df), dtype=int)
                per_anchor = []
                for anchor in np.unique(anchors[mask]):
                    selected = mask & (anchors == anchor)
                    result = rank_agreement(score[selected], ref_vals[selected], k=top_k)
                    if np.isfinite(result[0]):
                        per_anchor.append(result)
                if per_anchor:
                    scene_metrics.append(np.mean(per_anchor, axis=0))
            if scene_metrics:
                arr = np.asarray(scene_metrics, dtype=np.float64)
                rho_m, tau_m, ndcg_m, ov_m = np.nanmean(arr, axis=0)
                if len(arr) >= 2:
                    rng = np.random.default_rng(0)
                    sampled = arr[rng.integers(len(arr), size=(1000, len(arr))), 0].mean(axis=1)
                    rho_lo, rho_hi = np.percentile(sampled, [2.5, 97.5])
                else:
                    rho_lo = rho_hi = np.nan
            else:
                rho_m, tau_m, ndcg_m, ov_m = (np.nan, np.nan, np.nan, np.nan)
                rho_lo = rho_hi = np.nan
            rows.append(
                {
                    "metric": m_name,
                    "category": spec.category,
                    "reference": ref_name,
                    "spearman_rho": float(rho_m),
                    "spearman_scene_bootstrap_lo": float(rho_lo),
                    "spearman_scene_bootstrap_hi": float(rho_hi),
                    "kendall_tau": float(tau_m),
                    f"ndcg@{top_k}": float(ndcg_m),
                    f"top{top_k}_overlap": float(ov_m),
                    "n_scenes": len(scene_metrics),
                }
            )
    return pd.DataFrame(rows)
