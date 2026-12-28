"""Metric-to-metric correlation matrices and ranking agreement evaluations."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


PAIRWISE_COLUMNS = [
    "metric_a", "metric_b", "n_shared_trials", "n_trial_pairs", "n_comparable_pairs", "n_concordant",
    "n_discordant", "n_ties_a_only", "n_ties_b_only", "n_ties_both", "kendall_tau_b",
    "spearman_rho", "pairwise_concordance",
]
DISAGREEMENT_COLUMNS = [
    "metric_a", "metric_b", "example_rank", "trial_i", "trial_j", "a_score_i", "a_score_j", "b_score_i",
    "b_score_j", "a_more_similar", "b_more_similar", "a_percentile_rank_gap", "b_percentile_rank_gap",
]


def paired_metric_agreement(scores, directions, *, examples_per_pair=3):
    """Compare unordered metric pairs on shared finite trials, oriented to higher similarity."""
    data = scores.set_index("trial", verify_integrity=True).sort_index()
    raw = data.reindex(columns=list(directions)).apply(pd.to_numeric)
    preferred = raw * pd.Series({name: 1 if higher else -1 for name, higher in directions.items()})
    rows, examples = [], []
    for a, b in combinations(directions, 2):
        x, y = preferred[a].to_numpy(dtype=float), preferred[b].to_numpy(dtype=float)
        usable = np.isfinite(x) & np.isfinite(y)
        x, y = x[usable], y[usable]
        left, right = np.triu_indices(len(x), k=1)
        sx, sy = np.sign(x[left] - x[right]), np.sign(y[left] - y[right])
        consistent = sx * sy > 0
        inversions = sx * sy < 0
        agree, disagree = int(consistent.sum()), int(inversions.sum())
        a_only = int(((sx == 0) & (sy != 0)).sum())
        b_only = int(((sy == 0) & (sx != 0)).sum())
        both = len(left) - agree - disagree - a_only - b_only
        comparable = len(left) - both
        rankable = np.unique(x).size > 1 and np.unique(y).size > 1
        rows.append({
            "metric_a": a, "metric_b": b, "n_shared_trials": len(x), "n_trial_pairs": len(left),
            "n_comparable_pairs": comparable, "n_concordant": agree, "n_discordant": disagree,
            "n_ties_a_only": a_only, "n_ties_b_only": b_only, "n_ties_both": both,
            "kendall_tau_b": stats.kendalltau(x, y, variant="b").statistic if rankable else np.nan,
            "spearman_rho": stats.spearmanr(x, y).statistic if rankable else np.nan,
            "pairwise_concordance": (agree + .5 * (a_only + b_only)) / comparable if comparable else np.nan,
        })
        if not disagree or not examples_per_pair:
            continue
        # Pick inversions that are large in both rankings on a unit-free scale.
        l, r = left[inversions], right[inversions]
        rx, ry = stats.rankdata(x), stats.rankdata(y)
        gx, gy = np.abs(rx[l] - rx[r]) / (len(x) - 1), np.abs(ry[l] - ry[r]) / (len(y) - 1)
        order = np.lexsort((r, l, -(gx + gy), -np.minimum(gx, gy)))[:examples_per_pair]
        trials = data.index[usable]
        for rank, idx in enumerate(order, 1):
            i, j = trials[l[idx]], trials[r[idx]]
            examples.append({
                "metric_a": a, "metric_b": b, "example_rank": rank, "trial_i": i, "trial_j": j,
                "a_score_i": raw.at[i, a], "a_score_j": raw.at[j, a],
                "b_score_i": raw.at[i, b], "b_score_j": raw.at[j, b],
                "a_more_similar": i if x[l[idx]] > x[r[idx]] else j,
                "b_more_similar": i if y[l[idx]] > y[r[idx]] else j,
                "a_percentile_rank_gap": gx[idx], "b_percentile_rank_gap": gy[idx],
            })
    return pd.DataFrame(rows, columns=PAIRWISE_COLUMNS), pd.DataFrame(examples, columns=DISAGREEMENT_COLUMNS)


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
