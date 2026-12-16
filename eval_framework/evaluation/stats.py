"""Distributional statistics, cross-scene robustness, and outlier/disagreement detection."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def summarize_distributions(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
    statuses: Dict[str, Dict[str, str]],
    outlier_z_thresh: float = 2.5,
) -> pd.DataFrame:
    """Compute distributional stats, IQR/z outliers, and cross-scene variance per metric."""
    rows = []
    for name, spec in metric_specs.items():
        st = statuses.get(name, {})
        if name not in df.columns:
            rows.append(
                {
                    "metric": name,
                    "category": spec.category,
                    "higher_is_better": spec.higher_is_better,
                    "status": st.get("status", "unavailable"),
                    "reason": st.get("reason", "not evaluated"),
                    "count": 0,
                    "mean": np.nan,
                    "std": np.nan,
                    "median": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "iqr": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "skew": np.nan,
                    "n_outliers": 0,
                    "cross_scene_std": np.nan,
                }
            )
            continue

        vals = df[name].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        x = vals[valid]
        if len(x) == 0:
            rows.append(
                {
                    "metric": name,
                    "category": spec.category,
                    "higher_is_better": spec.higher_is_better,
                    "status": st.get("status", "unavailable"),
                    "reason": st.get("reason", "all values NaN"),
                    "count": 0,
                    "mean": np.nan,
                    "std": np.nan,
                    "median": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "iqr": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "skew": np.nan,
                    "n_outliers": 0,
                    "cross_scene_std": np.nan,
                }
            )
            continue

        q25, med, q75 = np.percentile(x, [25.0, 50.0, 75.0])
        std = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        mean = float(np.mean(x))
        if std > 1e-12:
            z = np.abs((x - mean) / std)
            n_out = int((z > outlier_z_thresh).sum())
        else:
            n_out = 0
        scene_means = df.loc[valid].groupby("scene")[name].mean()
        cross_scene_std = float(scene_means.std(ddof=1)) if len(scene_means) > 1 else 0.0
        skew = float(stats.skew(x)) if len(x) > 2 and std > 1e-12 else 0.0
        rows.append(
            {
                "metric": name,
                "category": spec.category,
                "higher_is_better": spec.higher_is_better,
                "status": st.get("status", "ok"),
                "reason": st.get("reason", "ok"),
                "count": int(len(x)),
                "mean": mean,
                "std": std,
                "median": float(med),
                "q25": float(q25),
                "q75": float(q75),
                "iqr": float(q75 - q25),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "skew": skew,
                "n_outliers": n_out,
                "cross_scene_std": cross_scene_std,
            }
        )
    return pd.DataFrame(rows)


def detect_outliers_and_disagreements(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
    outlier_z_thresh: float = 2.5,
    top_n: int = 10,
) -> pd.DataFrame:
    """Identify extreme metric outliers and cross-category metric disagreements."""
    if df.empty:
        return pd.DataFrame()

    aligned_ranks = {}
    for name, spec in metric_specs.items():
        if name not in df.columns:
            continue
        vals = df[name].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 4 or np.nanstd(vals) <= 1e-12:
            continue
        oriented = vals if spec.higher_is_better else -vals
        ranks = np.full(len(vals), np.nan)
        ranks[valid] = stats.rankdata(oriented[valid]) / valid.sum()
        aligned_ranks[name] = ranks

    records: List[Dict[str, object]] = []
    # Disagreement: spread across category normalized ranks per sample.
    rank_df = pd.DataFrame(aligned_ranks, index=df.index) if aligned_ranks else pd.DataFrame(index=df.index)
    for idx, row in df.iterrows():
        r_vals = rank_df.loc[idx].dropna() if not rank_df.empty else pd.Series(dtype=float)
        disagreement = float(r_vals.max() - r_vals.min()) if len(r_vals) >= 2 else 0.0
        max_z = 0.0
        extreme_metric = ""
        for name in aligned_ranks:
            col = df[name].to_numpy(dtype=np.float64)
            v = row[name]
            if not np.isfinite(v):
                continue
            std = float(np.nanstd(col))
            if std > 1e-12:
                z = abs(float(v) - float(np.nanmean(col))) / std
                if z > max_z:
                    max_z = z
                    extreme_metric = name
        if max_z >= outlier_z_thresh or disagreement >= 0.45:
            records.append(
                {
                    "sample_uid": row.get("sample_uid", idx),
                    "scene": row.get("scene"),
                    "rot_deg": row.get("rot_deg"),
                    "trans_m": row.get("trans_m"),
                    "logf": row.get("logf"),
                    "max_abs_z": max_z,
                    "extreme_metric": extreme_metric,
                    "rank_disagreement": disagreement,
                }
            )

    if not records:
        return pd.DataFrame()
    out = pd.DataFrame(records).sort_values(["rank_disagreement", "max_abs_z"], ascending=False)
    return out.head(top_n).reset_index(drop=True)
