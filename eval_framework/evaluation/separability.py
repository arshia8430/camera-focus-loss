"""View separability analysis: how well each metric separates similar vs. different views."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def compute_roc_curve(labels: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute (FPR, TPR, ROC-AUC) for binary labels (0/1) and continuous scores (higher = positive)."""
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = np.concatenate([[0.0], tps / float(n_pos)])
    fpr = np.concatenate([[0.0], fps / float(n_neg)])
    # Rank-based exact AUC handles ties properly.
    ranks = stats.rankdata(scores)
    auc = float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return fpr, tpr, auc


def compute_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    tps = np.cumsum(y == 1)
    prec = tps / np.arange(1, len(y) + 1, dtype=np.float64)
    rec = tps / float(n_pos)
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(prec, rec))


def summarize_separability(
    df: pd.DataFrame,
    metric_specs: Dict[str, object],
) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]:
    """Evaluate binary separation between similar (1) and different (0) views."""
    if df.empty or "separability_label" not in df.columns:
        return pd.DataFrame(), {}

    binary_mask = df["separability_label"].isin([0, 1]).to_numpy()
    sub = df.loc[binary_mask]
    if sub.empty or sub["separability_label"].nunique() < 2:
        return pd.DataFrame(), {}

    y = sub["separability_label"].to_numpy(dtype=np.int32)
    rule = str(sub["separability_rule"].iloc[0]) if "separability_rule" in sub.columns else "unknown"
    rows = []
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for name, spec in metric_specs.items():
        if name not in sub.columns:
            continue
        raw = sub[name].to_numpy(dtype=np.float64)
        valid = np.isfinite(raw)
        if valid.sum() < 4 or len(np.unique(y[valid])) < 2:
            continue
        oriented = raw[valid] if spec.higher_is_better else -raw[valid]
        yv = y[valid]
        fpr, tpr, auc = compute_roc_curve(yv, oriented)
        pr_auc = compute_pr_auc(yv, oriented)
        pos_v, neg_v = oriented[yv == 1], oriented[yv == 0]
        pooled_sd = float(np.sqrt(0.5 * (np.var(pos_v, ddof=1) + np.var(neg_v, ddof=1)))) if len(pos_v) > 1 and len(neg_v) > 1 else 0.0
        cohen_d = float((np.mean(pos_v) - np.mean(neg_v)) / pooled_sd) if pooled_sd > 1e-12 else 0.0
        roc_curves[name] = (fpr, tpr, auc)
        rows.append(
            {
                "metric": name,
                "category": spec.category,
                "roc_auc": auc,
                "pr_auc": pr_auc,
                "cohen_d": cohen_d,
                "mean_similar": float(np.mean(raw[valid][yv == 1])),
                "mean_different": float(np.mean(raw[valid][yv == 0])),
                "n_similar": int((yv == 1).sum()),
                "n_different": int((yv == 0).sum()),
                "label_rule": rule,
            }
        )

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df_out, roc_curves
