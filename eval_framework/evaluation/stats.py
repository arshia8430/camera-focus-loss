"""Distributional statistics, cross-scene robustness, and outlier/disagreement detection."""
from __future__ import annotations

from typing import Dict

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
    standardized = {}
    categories = {}
    scenes = df.get("scene", pd.Series(0, index=df.index))
    for name, spec in metric_specs.items():
        if name not in df.columns:
            continue
        vals = df[name].where(np.isfinite(df[name]))
        oriented = vals if spec.higher_is_better else -vals
        groups = oriented.groupby(scenes, sort=False)
        std = groups.transform("std")
        eligible = (groups.transform("count") >= 4) & (std > 1e-12)
        aligned_ranks[name] = groups.rank(pct=True).where(eligible)
        standardized[name] = ((oriented - groups.transform("mean")) / std).abs().where(eligible)
        categories[name] = spec.category

    if not standardized:
        return pd.DataFrame()
    z = pd.DataFrame(standardized).fillna(0)
    ranks = pd.DataFrame(aligned_ranks).T.groupby(categories).mean().T
    disagreement = (ranks.max(axis=1) - ranks.min(axis=1)).fillna(0)
    out = df.reindex(columns=["sample_uid", "scene", "rot_deg", "trans_m", "logf"]).copy()
    if "sample_uid" not in df:
        out["sample_uid"] = df.index
    out["max_abs_z"] = z.max(axis=1)
    out["extreme_metric"] = z.idxmax(axis=1).where(out["max_abs_z"] > 0, "")
    out["rank_disagreement"] = disagreement
    out = out[(out["max_abs_z"] >= outlier_z_thresh) | (out["rank_disagreement"] >= 0.45)]
    out = out.sort_values(["rank_disagreement", "max_abs_z"], ascending=False, kind="stable")
    return out.head(top_n).reset_index(drop=True)
