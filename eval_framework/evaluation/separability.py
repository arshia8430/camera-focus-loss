"""View separability analysis: how well each metric separates similar vs. different views."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _threshold_counts(labels, scores):
    """Count predictions at unique score thresholds, including the empty prediction."""
    order = np.argsort(-scores, kind="stable")
    y = labels[order]
    distinct = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    return np.r_[0, np.cumsum(y == 1)[distinct]], np.r_[0, np.cumsum(y == 0)[distinct]]


def compute_roc_curve(labels: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute (FPR, TPR, ROC-AUC) for binary labels (0/1) and continuous scores (higher = positive)."""
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    tps, fps = _threshold_counts(labels, scores)
    tpr, fpr = tps / n_pos, fps / n_neg
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5))
    return fpr, tpr, auc


def compute_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return non-interpolated PR area (average precision) at distinct thresholds."""
    n_pos = int((labels == 1).sum())
    if n_pos == 0:
        return float("nan")
    tps, fps = _threshold_counts(labels, scores)
    rec = tps / n_pos
    prec = tps[1:] / (tps + fps)[1:]
    return float(np.sum(np.diff(rec) * prec))


def summarize_separability(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]:
    """Evaluate binary separation between similar (1) and different (0) views."""
    if df.empty or "separability_label" not in df.columns:
        return pd.DataFrame(), {}

    binary_mask = df["separability_label"].isin([0, 1]).to_numpy()
    sub = df.loc[binary_mask]
    if sub.empty:
        return pd.DataFrame(), {}

    rows, curves = [], {}
    groups = list(sub.groupby("separability_rule", sort=False)) if "separability_rule" in sub else [("unknown", sub)]
    for rule, group in groups:
        group_rows, group_curves = _separability_for_rule(group, str(rule), metric_specs)
        rows.extend(group_rows)
        for name, curve in group_curves.items():
            label = name if len(groups) == 1 else f"{name} ({str(rule).split()[0]})"
            curves[label] = curve
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["label_rule", "roc_auc"], ascending=[True, False], kind="stable").reset_index(drop=True)
    return out, curves


def _separability_for_rule(sub, rule, metric_specs):
    y = sub["separability_label"].to_numpy(dtype=np.int32)
    rows = []
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for name, spec in metric_specs.items():
        if name not in sub.columns or (name == "IoU" and rule.startswith("instance_miou")):
            continue
        raw = sub[name].to_numpy(dtype=np.float64)
        valid = np.isfinite(raw)
        if len(np.unique(y[valid])) < 2:
            continue
        oriented = raw[valid] if spec.higher_is_better else -raw[valid]
        yv = y[valid]
        fpr, tpr, auc = compute_roc_curve(yv, oriented)
        pr_auc = compute_pr_auc(yv, oriented)
        pos_v, neg_v = oriented[yv == 1], oriented[yv == 0]
        pooled_sd = np.sqrt(((pos_v - pos_v.mean()) ** 2).sum() + ((neg_v - neg_v.mean()) ** 2).sum())
        pooled_sd = pooled_sd / np.sqrt(len(yv) - 2) if len(yv) > 2 else np.nan
        cohen_d = float((np.mean(pos_v) - np.mean(neg_v)) / pooled_sd) if pooled_sd > 1e-12 else np.nan
        roc_curves[name] = (fpr, tpr, auc)
        rows.append(
            {
                "metric": name,
                "category": spec.category,
                "roc_auc": auc,
                "pr_auc": pr_auc,
                "average_precision": pr_auc,
                "cohen_d": cohen_d,
                "mean_similar": float(np.mean(raw[valid][yv == 1])),
                "mean_different": float(np.mean(raw[valid][yv == 0])),
                "n_similar": int((yv == 1).sum()),
                "n_different": int((yv == 0).sum()),
                "n_scenes": int(sub.loc[valid, "scene"].nunique()) if "scene" in sub else 1,
                "label_rule": rule,
            }
        )

    return rows, roc_curves
