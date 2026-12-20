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
    if dist_df.empty:
        return None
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
        ranks = rank_df.pivot(index="metric", columns="reference", values="spearman_rho")
        rank_plot = ax1.imshow(ranks, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        ax1.set_xticks(range(len(ranks.columns)), ranks.columns, rotation=45, ha="right", fontsize=8)
        ax1.set_yticks(range(len(ranks.index)), ranks.index, fontsize=8)
        ax1.set_title("Mean per-scene ranking agreement")
        fig.colorbar(rank_plot, ax=ax1, fraction=0.046, pad=0.04)
    else:
        ax1.axis("off")
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_sensitivity(df_sens: pd.DataFrame, metric_specs: Dict[str, Any], out_path: Path, dpi: int = 150) -> str | None:
    if df_sens.empty:
        return None
    groups = list(df_sens.groupby(["factor", "axis"], sort=False))
    columns = min(3, len(groups))
    rows = int(np.ceil(len(groups) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 3.8 * rows), squeeze=False)
    colors = {name: plt.get_cmap("tab20")(i % 20) for i, name in enumerate(metric_specs)}
    for ax, ((factor, axis), sub) in zip(axes.flat, groups):
        sub = sub.copy()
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
            ax.plot(grp.index.to_numpy(), norm, marker="o", linewidth=1.6, markersize=4,
                    color=colors[m_name], label=m_name)
        ax.set_title(f"{factor.title()} · {axis}")
        ax.set_xlabel("|log(f/f*)|" if factor == "focal" else ("|deg|" if factor == "rotation" else "|metres|"))
        ax.set_ylabel("Normalized Dissimilarity (0 -> 1)")
        ax.grid(alpha=0.25)
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    handles = {label: item for ax in axes.flat for item, label in zip(*ax.get_legend_handles_labels())}
    if handles:
        fig.legend(handles.values(), handles.keys(), fontsize=7, ncols=min(5, len(handles)), loc="lower center")
        fig.subplots_adjust(bottom=0.13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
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
        labels = s["metric"] if s["label_rule"].nunique() == 1 else s["metric"] + " (" + s["label_rule"].str.split().str[0] + ")"
        ax1.barh(labels, s["roc_auc"], color="#10b981")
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
    panels = [("rot_deg", "Rotation error (deg) ↓"), ("trans_m", "Translation error (m) ↓"),
              ("logf", "Absolute log-focal error ↓"), ("pose_success", "Pose success ↑")]
    panels += [(name, f"{name} {'↑' if spec.higher_is_better else '↓'}")
               for name, spec in metric_specs.items() if name in sub and sub[name].notna().any()]
    panels += [(name, title) for name, title in (("depth_alignment", "Depth alignment ↑"),
                                                   ("surface_overlap", "Shared visible surface ↑"),
                                                   ("depth_correspondence_error", "Depth correspondence error ↓"))
               if name in sub and sub[name].notna().any()]
    cols = min(4, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.9 * rows), squeeze=False)
    for ax, (col, title) in zip(axes.flat, panels):
        for opt_name, grp in sub.groupby("optimizer"):
            curve = grp.groupby("step")[col].mean().sort_index()
            ax.plot(curve.index.to_numpy(), curve.to_numpy(), marker="o", markersize=3.5, label=opt_name)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncols=min(5, len(labels)))
    fig.suptitle("Optimization Trajectories Across Evaluators", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out_path, dpi)


def plot_optimization_objectives(trace: pd.DataFrame, out_path: Path, dpi: int = 150) -> str | None:
    if trace.empty:
        return None
    groups = list(trace.groupby("optimizer", sort=False))
    cols = min(3, len(groups))
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.2 * rows), squeeze=False)
    for ax, (name, group) in zip(axes.flat, groups):
        means = group.groupby("step")[["objective_loss", "acceptance_loss"]].mean()
        ax.plot(means.index, means.objective_loss, label="Optimization objective")
        if means.acceptance_loss.notna().any():
            ax.plot(means.index, means.acceptance_loss, label="Hard-rendered objective")
        ax.set_title(name)
        ax.set_xlabel("Step")
        ax.set_ylabel("Mean loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, out_path, dpi)


def plot_pose_convergence(trace: pd.DataFrame, out_path: Path, dpi: int = 150) -> str | None:
    """Use every optimizer step for pose curves and recovery from initially failed starts."""
    if trace.empty or "pose_success" not in trace:
        return None
    panels = [("rot_deg", "Rotation error (deg)"), ("trans_m", "Translation error (m)"),
              ("logf", "Absolute log-focal error"), ("normalized_pose_error", "Normalized pose error"),
              ("pose_success", "Pose success"), ("recovery", "Recovery of initially failed poses")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), squeeze=False)
    for ax, (column, title) in zip(axes.flat, panels):
        for optimizer, group in trace.groupby("optimizer", sort=False):
            if column == "recovery":
                group = group[group.initial_pose_success == 0]
                values = group.groupby("step").pose_success.mean()
            else:
                values = group.groupby("step")[column].mean()
            ax.plot(values.index, values, label=optimizer)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
        if column in {"pose_success", "recovery"}:
            ax.set_ylim(-0.02, 1.02)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncols=min(5, len(labels)))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out_path, dpi)


def plot_recovery_and_thresholds(final, thresholds, out_path, dpi=150):
    if final.empty or thresholds.empty:
        return None
    failures = final[final.initial_pose_success == 0]
    methods = final.optimizer.unique()
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.35 * len(methods))))
    recovery = failures.groupby(["optimizer", "difficulty"]).newly_recovered.mean().unstack()
    recovery = recovery.reindex(index=methods, columns=["near", "medium", "far"])
    rates = thresholds.groupby(["optimizer", "threshold_multiplier"]).pose_success.mean().unstack()
    rates = rates.reindex(index=methods)
    for ax, table, title in ((axes[0], recovery, "Recovery from initially failed poses"),
                             (axes[1], rates, "Pose success at different thresholds")):
        values = table.to_numpy(dtype=float)
        image = ax.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(table.columns)), labels=[str(value) for value in table.columns])
        ax.set_yticks(range(len(methods)), labels=methods)
        ax.set_title(title)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            ax.text(j, i, f"{value:.0%}" if np.isfinite(value) else "—", ha="center", va="center",
                    color="black" if np.isfinite(value) and value > 0.65 else "white", fontsize=8)
    fig.colorbar(image, ax=axes, fraction=0.035, pad=0.04)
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
    if not opt_res.get("trajectory", pd.DataFrame()).empty and not opt_res.get("final", pd.DataFrame()).empty:
        p = plot_optimization_trajectories(
            opt_res["trajectory"], metric_specs, out_dir / "plots" / "optimization_curves.png", dpi=dpi
        )
        if p:
            plots["optimization"] = p
        p = plot_optimization_objectives(opt_res.get("objective_trace", pd.DataFrame()),
                                         out_dir / "plots" / "optimization_objectives.png", dpi=dpi)
        if p:
            plots["optimization_objectives"] = p
        p = plot_pose_convergence(opt_res.get("objective_trace", pd.DataFrame()),
                                  out_dir / "plots" / "optimization_pose_convergence.png", dpi=dpi)
        if p:
            plots["optimization_pose_convergence"] = p
        p = plot_recovery_and_thresholds(opt_res["final"], opt_res.get("threshold_sensitivity", pd.DataFrame()),
                                         out_dir / "plots" / "optimization_recovery.png", dpi=dpi)
        if p:
            plots["optimization_recovery"] = p
    return plots


def generate_cross_dataset_plots(
    cross_sep_df: pd.DataFrame,
    cross_rank_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 150,
    cross_opt_df: pd.DataFrame | None = None,
) -> Dict[str, str]:
    plots: Dict[str, str] = {}
    if not cross_sep_df.empty and "dataset" in cross_sep_df.columns:
        piv = cross_sep_df.pivot(index=["label_rule", "metric"], columns="dataset", values="roc_auc")
        if not piv.empty:
            piv.index = [f"{metric} · {rule.split()[0]}" for rule, metric in piv.index]
            fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(piv.columns) + 3), max(4, 0.35 * len(piv))))
            piv.plot(kind="barh", ax=ax)
            ax.set_xlim(0.0, 1.05)
            ax.set_title("Cross-Dataset Separability (ROC-AUC)")
            ax.set_xlabel("ROC-AUC")
            ax.grid(axis="x", alpha=0.25)
            plots["cross_separability"] = _save(fig, out_dir / "cross_dataset_separability.png", dpi=dpi)

    if not cross_rank_df.empty and "dataset" in cross_rank_df.columns:
        refs = ["Region (IoU)", "Perceptual (DINOv2)"]
        refs = [ref for ref in refs if ref in cross_rank_df["reference"].values] or [cross_rank_df["reference"].iloc[0]]
        for ref in refs:
            sub = cross_rank_df[cross_rank_df["reference"] == ref]
            piv = sub.pivot(index="metric", columns="dataset", values="spearman_rho").dropna(how="all")
            if piv.empty:
                continue
            fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(piv.columns) + 3), max(4, 0.35 * len(piv))))
            piv.plot(kind="barh", ax=ax)
            ax.set_xlim(-1.0, 1.0)
            ax.set_title(f"Cross-Dataset Ranking Agreement vs. {ref}")
            ax.set_xlabel("Spearman rho")
            ax.grid(axis="x", alpha=0.25)
            suffix = refs.index(ref)
            plots[f"cross_ranking_{ref}"] = _save(fig, out_dir / f"cross_dataset_ranking_{suffix}.png", dpi=dpi)
    if cross_opt_df is not None and not cross_opt_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, max(4, 0.6 * cross_opt_df.optimizer.nunique())))
        for ax, col, label in zip(axes, ("pose_success", "ttc"), ("Final pose success ↑", "Steps to stable success ↓")):
            pivot = cross_opt_df.pivot(index="optimizer", columns="dataset", values=col)
            pivot.plot(kind="barh", ax=ax, legend=ax is axes[1])
            ax.set_xlabel(label)
            ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        plots["cross_optimization"] = _save(fig, out_dir / "cross_dataset_optimization.png", dpi=dpi)
    return plots
