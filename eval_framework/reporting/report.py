"""Structured Markdown & HTML reporting for per-dataset and cross-dataset results."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "_No data available._"
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in sub.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if pd.notna(v) else "N/A")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _df_to_html(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><em>No data available.</em></p>"
    return df.head(max_rows).to_html(index=False, float_format=lambda x: f"{x:.4f}", border=0, classes="table")


def _rel_path(path_str: str, base_dir: Path) -> str:
    try:
        return str(Path(path_str).relative_to(base_dir))
    except ValueError:
        return path_str


def write_dataset_report(
    out_dir: Path,
    dataset_name: str,
    capabilities_dict: Dict[str, Any],
    metric_specs: Dict[str, Any],
    statuses: Dict[str, Dict[str, str]],
    dist_df: pd.DataFrame,
    outliers_df: pd.DataFrame,
    rank_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    sep_df: pd.DataFrame,
    opt_res: Dict[str, Any],
    plots: Dict[str, str],
    visual_cards: List[Dict[str, str]],
    run_settings: Dict[str, Any] | None = None,
) -> Dict[str, str]:
    """Write structured `report.md` and `report.html` for one dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_rows = pd.DataFrame(
        [
            {
                "metric": m.name,
                "category": m.category,
                "direction": "higher is better" if m.higher_is_better else "lower is better",
                "status": statuses.get(m.name, {}).get("status", "unknown"),
                "reason": statuses.get(m.name, {}).get("reason", ""),
                "assumptions": m.assumptions,
                "limitations": m.limitations,
            }
            for m in metric_specs.values()
        ]
    )

    opt_summary = opt_res.get("summary", pd.DataFrame())
    if opt_summary.empty and not opt_res.get("final", pd.DataFrame()).empty:
        fin = opt_res["final"]
        num_cols = [c for c in ["pose_success", "rot_deg", "trans_m", "logf", "speed", "ttc",
                               "learning_rate", "normalized_pose_error"] if c in fin.columns]
        extra_cols = [m for m in metric_specs if m in fin.columns and fin[m].notna().any()]
        extra_cols += [name for name in ("depth_alignment", "surface_overlap", "instance_miou")
                       if name in fin and fin[name].notna().any()]
        grouped = fin.groupby("optimizer", sort=False)
        opt_summary = grouped[num_cols + extra_cols].mean()
        opt_summary["n_samples"] = grouped.size()
        opt_summary["n_scenes"] = grouped["scene"].nunique()
        opt_summary = opt_summary.reset_index()
    opt_statuses = pd.DataFrame(opt_res.get("optimizer_statuses", []))
    settings_table = pd.DataFrame(list((run_settings or {}).items()), columns=["setting", "value"])
    interpretation = (
        "Pose success requires rotation, translation, and absolute log-focal errors below their thresholds. "
        "Steps to stable success cover the full optimization trace. A failed trial receives the step budget. "
        "View metrics score rendered checkpoints. Average precision is reported as PR AUC. "
        "Separability compares pairs within each labeling rule."
        " The dedicated live separability sample is balanced by reference labels and kept separate from ranking pairs."
    )

    md_sections = [
        f"# Camera Similarity Evaluation Report: `{dataset_name}`",
        "## Run Settings",
        _df_to_markdown(settings_table),
        "[Resolved configuration](../resolved_config.json)",
        interpretation,
        "## Dataset Capabilities",
        f"```json\n{pd.Series(capabilities_dict).to_json(indent=2)}\n```",
        "## Metric Catalog & Availability",
        _df_to_markdown(spec_rows, max_rows=50),
        "## Distributional Summary & Cross-Scene Robustness",
        _df_to_markdown(dist_df, max_rows=50),
        "## Outlier & Cross-Category Disagreement Samples",
        _df_to_markdown(outliers_df, max_rows=15),
        "## Metric Ranking Agreement",
        _df_to_markdown(rank_df, max_rows=60),
        "## Sensitivity to Isolated Translation, Rotation, and Focal Perturbations",
        _df_to_markdown(sens_df, max_rows=60),
        "## View Separability (Similar vs. Different Views)",
        "[Class coverage and rejected proposals](separability_coverage.csv)" if (out_dir / "separability_coverage.csv").is_file() else "_Separability disabled._",
        _df_to_markdown(sep_df, max_rows=40),
        "## Optimization Benchmark",
        (
            f"Status: **{opt_res.get('status')}** ({opt_res.get('reason', '')})\n\n"
            + _df_to_markdown(opt_summary, max_rows=30)
        ),
        _df_to_markdown(opt_statuses),
        "[Tuning trials](optimization_tuning.csv)" if (out_dir / "optimization_tuning.csv").is_file() else "_Fixed learning rates._",
        "[Step-by-step objective trace](optimization_objective_trace.csv)" if (out_dir / "optimization_objective_trace.csv").is_file() else "",
        "[Metric coverage by analysis](metric_stage_coverage.csv)",
        *[f"[{title}]({filename})" for title, filename in (
            ("Recovery by initial difficulty", "optimization_by_difficulty.csv"),
            ("Paired optimizer differences", "optimization_paired_comparisons.csv"),
            ("Pose threshold sensitivity", "optimization_thresholds.csv"),
            ("RGB camera gradient diagnostics", "optimization_gradient_checks.csv"),
        ) if (out_dir / filename).is_file()],
        "## Analytical Plots",
    ]
    for title, p in plots.items():
        md_sections.append(f"### {title.title()}\n![{title}]({_rel_path(p, out_dir)})")

    md_sections.append("## Representative Visual Comparison Cards")
    if not visual_cards:
        md_sections.append("_No visual cards generated._")
    for card in visual_cards:
        rel = _rel_path(card["path"], out_dir)
        md_sections.append(f"### {card['sample_uid']} ({card['kind']} / {card['tag']})\n![{card['sample_uid']}]({rel})")
        if "gif_path" in card:
            md_sections.append(f"- Trajectory GIF: [{Path(card['gif_path']).name}]({_rel_path(card['gif_path'], out_dir)})")

    md_path = out_dir / "report.md"
    md_path.write_text("\n\n".join(md_sections) + "\n", encoding="utf-8")

    # Styled HTML report for easy visual inspection in browser / Kaggle.
    plot_html = "".join(
        f"<h3>{html.escape(t.title())}</h3><img src='{html.escape(_rel_path(p, out_dir))}' style='max-width:100%;'/>"
        for t, p in plots.items()
    )
    card_html = "".join(
        f"<div class='card'><h4>{html.escape(c['sample_uid'])} ({html.escape(c['tag'])})</h4>"
        f"<img src='{html.escape(_rel_path(c['path'], out_dir))}' style='max-width:100%;'/>"
        + (f"<a href='{html.escape(_rel_path(c['gif_path'], out_dir))}'>Trajectory GIF</a>" if "gif_path" in c else "")
        + "</div>"
        for c in visual_cards
    )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Evaluation Report - {html.escape(dataset_name)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0;}}
h1,h2,h3,h4{{color:#f8fafc;}}
.table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px;background:#1e293b;}}
.table th,.table td{{border:1px solid #334155;padding:6px 8px;text-align:left;}}
.table th{{background:#0f172a;}}
.card{{margin:16px 0;padding:12px;background:#1e293b;border-radius:8px;}}
</style></head><body>
<h1>Camera Similarity Evaluation Report: {html.escape(dataset_name)}</h1>
<h2>Run Settings</h2>{_df_to_html(settings_table)}
<p><a href="../resolved_config.json">Resolved configuration</a></p>
<p>{html.escape(interpretation)}</p>
<h2>Metric Availability &amp; Documentation</h2>{_df_to_html(spec_rows, 50)}
<h2>Distributions &amp; Robustness</h2>{_df_to_html(dist_df, 50)}
<h2>Outliers &amp; Disagreements</h2>{_df_to_html(outliers_df, 15)}
<h2>Ranking Agreement</h2>{_df_to_html(rank_df, 60)}
<h2>Perturbation Sensitivity</h2>{_df_to_html(sens_df, 60)}
<h2>View Separability</h2>{_df_to_html(sep_df, 40)}
{('<p><a href="separability_coverage.csv">Class coverage and rejected proposals</a></p>' if (out_dir / "separability_coverage.csv").is_file() else '')}
<h2>Optimization Benchmark ({html.escape(str(opt_res.get('status')))})</h2>{_df_to_html(opt_summary, 30)}
{_df_to_html(opt_statuses)}
{('<p><a href="optimization_tuning.csv">Tuning trials</a></p>' if (out_dir / "optimization_tuning.csv").is_file() else '')}
{('<p><a href="optimization_objective_trace.csv">Step-by-step objective trace</a></p>' if (out_dir / "optimization_objective_trace.csv").is_file() else '')}
<p><a href="metric_stage_coverage.csv">Metric coverage by analysis</a></p>
{''.join(f'<p><a href="{filename}">{title}</a></p>' for title, filename in (("Recovery by initial difficulty", "optimization_by_difficulty.csv"), ("Paired optimizer differences", "optimization_paired_comparisons.csv"), ("Pose threshold sensitivity", "optimization_thresholds.csv"), ("RGB camera gradient diagnostics", "optimization_gradient_checks.csv")) if (out_dir / filename).is_file())}
<h2>Analytical Plots</h2>{plot_html}
<h2>Visual Comparison Cards</h2>{card_html}
</body></html>"""
    html_path = out_dir / "report.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return {"markdown": str(md_path), "html": str(html_path)}


def write_cross_dataset_report(
    out_dir: Path,
    dataset_statuses: List[Dict[str, Any]],
    cross_sep_df: pd.DataFrame,
    cross_rank_df: pd.DataFrame,
    cross_opt_df: pd.DataFrame,
    plots: Dict[str, str],
) -> Dict[str, str]:
    """Write top-level cross-dataset comparison Markdown and HTML reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status_df = pd.DataFrame(dataset_statuses)

    best_rows = []
    if not cross_sep_df.empty:
        for (ds, rule), grp in cross_sep_df.groupby(["dataset", "label_rule"]):
            top = grp.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False).head(3)
            for _, r in top.iterrows():
                best_rows.append({"dataset": ds, "criterion": f"separability_roc_auc ({rule})", "metric": r["metric"], "score": r["roc_auc"]})
    if not cross_rank_df.empty:
        for (ds, ref), grp in cross_rank_df.groupby(["dataset", "reference"]):
            top = grp.dropna(subset=["spearman_rho"]).sort_values("spearman_rho", ascending=False).head(3)
            for _, r in top.iterrows():
                best_rows.append({"dataset": ds, "criterion": f"rank_{ref}", "metric": r["metric"], "score": r["spearman_rho"]})
    best_df = pd.DataFrame(best_rows)
    reports = [ds["dataset"] for ds in dataset_statuses if ds["status"] in {"ok", "partial"}]

    sections = [
        "# Cross-Dataset Camera Similarity Comparison",
        "## Dataset Execution & Availability Status",
        _df_to_markdown(status_df, 20),
        "## Dataset Reports",
        "\n".join(f"- [{name}]({name}/report.md)" for name in reports) or "_No dataset reports were generated._",
        "## Top Performing Metrics per Dataset",
        _df_to_markdown(best_df, 40),
        "## Separability Comparison Across Datasets",
        _df_to_markdown(cross_sep_df, 60),
        "## Ranking Agreement Comparison Across Datasets",
        _df_to_markdown(cross_rank_df, 80),
        "## Optimization Summary Across Datasets",
        _df_to_markdown(cross_opt_df, 40),
        "## Cross-Dataset Plots",
    ]
    for title, p in plots.items():
        sections.append(f"### {title.replace('_', ' ').title()}\n![{title}]({_rel_path(p, out_dir)})")

    md_path = out_dir / "cross_dataset_report.md"
    md_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")

    plot_html = "".join(
        f"<h3>{html.escape(t)}</h3><img src='{html.escape(_rel_path(p, out_dir))}' style='max-width:100%;'/>"
        for t, p in plots.items()
    )
    html_path = out_dir / "cross_dataset_report.html"
    html_path.write_text(
        f"""<!doctype html><html><head><meta charset="utf-8"><title>Cross-Dataset Comparison</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0;}}
.table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px;background:#1e293b;}}
.table th,.table td{{border:1px solid #334155;padding:6px 8px;text-align:left;}}</style></head>
<body><h1>Cross-Dataset Camera Similarity Comparison</h1>
<h2>Dataset Status</h2>{_df_to_html(status_df, 20)}
<h2>Dataset Reports</h2><ul>{''.join(f'<li><a href="{html.escape(name)}/report.html">{html.escape(name)}</a></li>' for name in reports)}</ul>
<h2>Top Performing Metrics</h2>{_df_to_html(best_df, 40)}
<h2>Separability Across Datasets</h2>{_df_to_html(cross_sep_df, 60)}
<h2>Ranking Agreement Across Datasets</h2>{_df_to_html(cross_rank_df, 80)}
<h2>Optimization Summary</h2>{_df_to_html(cross_opt_df, 40)}
{plot_html}</body></html>""",
        encoding="utf-8",
    )
    return {"markdown": str(md_path), "html": str(html_path)}
