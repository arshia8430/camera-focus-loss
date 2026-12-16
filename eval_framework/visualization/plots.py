"""Analytical plots for single-dataset and cross-dataset metric comparison."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: Path, dpi: int = 150) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_distributions(df: pd.DataFrame, dist_df: pd.DataFrame, out_path: Path, dpi: int = 150) -> str | None:
    avail = dist_df[dist_df["count"] > 0]
    if avail.empty:
        return None
    metrics = avail["metric"].tolist()
    n = len(metrics)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.0 * rows), squeeze=False)
    for idx, m in enumerate(metrics):
        ax = axes[idx // cols][idx % cols]
        vals = df[m].dropna().to_numpy(dtype=np.float64)
        ax.hist(vals, bins=min(20, max(6, len(vals) // 4)), color="#3b82f6", alpha=0.82, edgecolor="#1e293b")
        ax.axvline(np.median(vals), color="#ef4444", linestyle="--", linewidth=1.2, label="median")
        cat = avail.loc[avail["metric"] == m, "category"].iloc[0]
        ax.set_title(f"{m} ({cat})", fontsize=9)
        ax.grid(alpha=0.25)
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle("Metric Score Distributions", fontsize=12)
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_correlations(corr_df: pd.DataFrame, rank_df: pd.DataFrame, out_path: Path, dpi: int = 150) -> str | None:
    if corr_df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    ax0, ax1 = axes
    mat = corr_df.to_numpy(dtype=np.float64)
    im = ax0.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax0.set_xticks(range(len(corr_df.columns)))
    ax0.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
    ax0.set_yticks(range(len(corr_df.index)))
    ax0.set_yticklabels(corr_df.index, fontsize=8)
    ax0.set_title("Aligned Spearman Correlation Matrix")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    if not rank_df.empty:
        ref = rank_df["reference"].iloc[0]
        sub = rank_df[rank_df["reference"] == ref].dropna(subset=["spearman_rho"]).sort_values("spearman_rho")
        ax1.barh(sub["metric"], sub["spearman_rho"], color="#0ea5e9")
        ax1.set_xlim(-1.0, 1.0)
        ax1.axvline(0.0, color="#334155", linewidth=0.8)
        ax1.set_title(f"Ranking Agreement vs. {ref}")
        ax1.set_xlabel("Spearman rho")
        ax1.grid(axis="x", alpha=0.25)
    else:
        ax1.axis("off")
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_sensitivity(df_sens: pd.DataFrame, metric_specs: Dict[str, Any], out_path: Path, dpi: int = 150) -> str | None:
    if df_sens.empty:
        return None
    factors = [f for f in ("translation", "rotation", "focal") if f in df_sens["factor"].unique()]
    if not factors:
        return None
    fig, axes = plt.subplots(1, len(factors), figsize=(5.2 * len(factors), 4.2), squeeze=False)
    for idx, factor in enumerate(factors):
        ax = axes[0][idx]
        sub = df_sens[df_sens["factor"] == factor].copy()
        x_vals = np.abs(np.log(np.maximum(sub["magnitude"].to_numpy(dtype=float), 1e-8))) if factor == "focal" else np.abs(sub["magnitude"].to_numpy(dtype=float))
        sub["_x"] = x_vals
        for m_name, spec in metric_specs.items():
            if m_name not in sub.columns or not sub[m_name].notna().any():
                continue
            grp = sub.groupby("_x")[m_name].mean().sort_index()
            vals = grp.to_numpy(dtype=float)
            # Normalize [0, 1] and orient so 1.0 = degraded / higher error for visual comparability.
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            if hi - lo <= 1e-12:
                continue
            norm = (vals - lo) / (hi - lo)
            if spec.higher_is_better:
                norm = 1.0 - norm
            ax.plot(grp.index.to_numpy(), norm, marker="o", linewidth=1.6, markersize=4, label=m_name)
        ax.set_title(f"Normalized Response to {factor.title()}")
        ax.set_xlabel("|log(f/f*)|" if factor == "focal" else ("|deg|" if factor == "rotation" else "|metres|"))
        ax.set_ylabel("Normalized Dissimilarity (0 -> 1)")
        ax.grid(alpha=0.25)
        if idx == len(factors) - 1:
            ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_separability(
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    sep_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 150,
) -> str | None:
    if not roc_curves:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax0, ax1 = axes
    for name, (fpr, tpr, auc) in roc_curves.items():
        ax0.plot(fpr, tpr, linewidth=1.6, label=f"{name} (AUC={auc:.3f})")
    ax0.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax0.set_title("Similar vs. Different View ROC")
    ax0.set_xlabel("False Positive Rate")
    ax0.set_ylabel("True Positive Rate")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=7, loc="lower right")

    if not sep_df.empty:
        s = sep_df.sort_values("roc_auc")
        ax1.barh(s["metric"], s["roc_auc"], color="#10b981")
        ax1.set_xlim(0.0, 1.05)
        ax1.axvline(0.5, color="#334155", linestyle="--", linewidth=0.8)
        ax1.set_title("Separability ROC-AUC")
        ax1.set_xlabel("AUC")
        ax1.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_optimization_trajectories(
    traj_df: pd.DataFrame,
    metric_specs: Dict[str, Any],
    out_path: Path,
    dpi: int = 150,
) -> str | None:
    if traj_df.empty:
        return None
    sub = traj_df[traj_df["optimizer"] != "initial"]
    if sub.empty:
        return None
    panels = [("rot_deg", "Rotation Error (deg)"), ("trans_m", "Translation Error (m)")]
    for candidate in ("IoU", "DINOv2", "SSIM", "LPIPS"):
        if candidate in sub.columns and sub[candidate].notna().any():
            panels.append((candidate, candidate))
    panels = panels[:4]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.8), squeeze=False)
    for idx, (col, title) in enumerate(panels):
        ax = axes[0][idx]
        for opt_name, grp in sub.groupby("optimizer"):
            curve = grp.groupby("step")[col].mean().sort_index()
            ax.plot(curve.index.to_numpy(), curve.to_numpy(), marker="o", markersize=3.5, label=opt_name)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
        if idx == len(panels) - 1:
            ax.legend(fontsize=7)
    _ = metric_specs
    fig.suptitle("Optimization Trajectories Across Evaluators", fontsize=12)
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def generate_dataset_plots(
    out_dir: Path,
    df_pairs: pd.DataFrame,
    dist_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    rank_df: pd.DataFrame,
    df_sens: pd.DataFrame,
    sep_df: pd.DataFrame,
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    opt_res: Dict[str, Any],
    metric_specs: Dict[str, Any],
    dpi: int = 150,
) -> Dict[str, str]:
    plots: Dict[str, str] = {}
    p = plot_distributions(df_pairs, dist_df, out_dir / "plots" / "distributions.png", dpi=dpi)
    if p:
        plots["distributions"] = p
    p = plot_correlations(corr_df, rank_df, out_dir / "plots" / "correlations.png", dpi=dpi)
    if p:
        plots["correlations"] = p
    p = plot_sensitivity(df_sens, metric_specs, out_dir / "plots" / "sensitivity_curves.png", dpi=dpi)
    if p:
        plots["sensitivity"] = p
    p = plot_separability(roc_curves, sep_df, out_dir / "plots" / "separability_roc.png", dpi=dpi)
    if p:
        plots["separability"] = p
    if opt_res.get("status") == "ok":
        p = plot_optimization_trajectories(
            opt_res["trajectory"], metric_specs, out_dir / "plots" / "optimization_curves.png", dpi=dpi
        )
        if p:
            plots["optimization"] = p
    return plots


def generate_cross_dataset_plots(
    cross_sep_df: pd.DataFrame,
    cross_rank_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 150,
) -> Dict[str, str]:
    plots: Dict[str, str] = {}
    if not cross_sep_df.empty and "dataset" in cross_sep_df.columns:
        piv = cross_sep_df.pivot(index="metric", columns="dataset", values="roc_auc")
        if not piv.empty:
            fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(piv.columns) + 3), max(4, 0.35 * len(piv))))
            piv.plot(kind="barh", ax=ax)
            ax.set_xlim(0.0, 1.05)
            ax.set_title("Cross-Dataset Separability (ROC-AUC)")
            ax.set_xlabel("ROC-AUC")
            ax.grid(axis="x", alpha=0.25)
            plots["cross_separability"] = _save(fig, out_dir / "cross_dataset_separability.png", dpi=dpi)

    if not cross_rank_df.empty and "dataset" in cross_rank_df.columns:
        ref = cross_rank_df["reference"].iloc[0]
        sub = cross_rank_df[cross_rank_df["reference"] == ref]
        piv = sub.pivot(index="metric", columns="dataset", values="spearman_rho")
        if not piv.empty:
            fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(piv.columns) + 3), max(4, 0.35 * len(piv))))
            piv.plot(kind="barh", ax=ax)
            ax.set_xlim(-1.0, 1.0)
            ax.set_title(f"Cross-Dataset Ranking Agreement vs. {ref}")
            ax.set_xlabel("Spearman rho")
            ax.grid(axis="x", alpha=0.25)
            plots["cross_ranking"] = _save(fig, out_dir / "cross_dataset_ranking.png", dpi=dpi)
    return plots
