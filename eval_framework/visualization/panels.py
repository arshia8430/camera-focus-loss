"""Side-by-side visual comparison cards (Target | Initial | Optimized) with metric readouts."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trajectory_preview import color_instances


def _fmt_val(v: Any, fmt: str = ".3f") -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "N/A"
    return format(fv, fmt)


def _format_column_caption(row: Dict[str, Any], metric_names: Sequence[str], is_target: bool = False) -> List[str]:
    if is_target:
        return ["Ground-truth target view", "Pose err: 0.00 deg / 0.000 m", "Reference for all metrics"]
    lines = [
        f"Rot: {_fmt_val(row.get('rot_deg'), '.2f')} deg | Trans: {_fmt_val(row.get('trans_m'), '.3f')} m",
        f"LogF: {_fmt_val(row.get('logf'), '.3f')} | Valid: {bool(row.get('view_valid', True))}",
    ]
    if "pose_success" in row and np.isfinite(row["pose_success"]):
        lines[-1] += f" | OK: {int(round(float(row['pose_success'])))}"
    for m in metric_names:
        if m in row and _fmt_val(row[m]) != "N/A":
            lines.append(f"{m}: {_fmt_val(row.get(m), '.3f')}")
    return lines


def _draw_panel(
    out_path: Path,
    header_text: str,
    columns: List[Tuple[str, Optional[np.ndarray], Optional[np.ndarray], List[str]]],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_rgb = next((rgb for _, rgb, _, _ in columns if rgb is not None), None)
    img_h, img_w = ref_rgb.shape[:2] if ref_rgb is not None else (224, 224)
    has_masks = any(mask is not None for _, _, mask, _ in columns)

    gap, margin, header_h, title_h = 10, 14, 34, 22
    max_lines = max(len(lines) for _, _, _, lines in columns)
    caption_h = max(60, 15 * max_lines + 12)
    col_w = max(img_w, 200)
    canvas_w = len(columns) * (col_w + gap) - gap + 2 * margin
    canvas_h = header_h + title_h + img_h + (gap + img_h if has_masks else 0) + caption_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), "#11151c")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, 9), header_text, fill="#f3f5f7", font=font)

    for idx, (title, rgb, mask, lines) in enumerate(columns):
        x = margin + idx * (col_w + gap)
        y = header_h + title_h
        draw.text((x, header_h), title[:30], fill="#f3f5f7", font=font)
        if rgb is None:
            draw.rectangle([x, y, x + img_w - 1, y + img_h - 1], outline="#f5b5a9", fill="#1c222d")
            draw.text((x + 12, y + img_h // 2 - 8), "Invalid / OOB View", fill="#f5b5a9", font=font)
        else:
            canvas.paste(Image.fromarray(rgb), (x, y))
        if has_masks:
            my = y + img_h + gap
            if mask is not None:
                canvas.paste(Image.fromarray(color_instances(mask)), (x, my))
            else:
                draw.rectangle([x, my, x + img_w - 1, my + img_h - 1], outline="#333c4a", fill="#181d26")
                draw.text((x + 12, my + img_h // 2 - 8), "Mask N/A", fill="#9aa5b5", font=font)
        cy = y + img_h + (gap + img_h if has_masks else 0) + 8
        draw.multiline_text((x, cy), "\n".join(lines), fill="#dbe4ed", font=font, spacing=3)

    canvas.save(out_path)
    return out_path


def _pick_representative_indices(df, num_samples: int, outliers_df=None) -> List[Tuple[int, str]]:
    if df.empty or num_samples <= 0:
        return []
    n = len(df)
    picked: List[Tuple[int, str]] = []
    used = set()

    def add_idx(i: int, reason: str) -> None:
        if 0 <= i < n and i not in used and len(picked) < num_samples:
            used.add(i)
            picked.append((i, reason))

    # First include top outlier / disagreement sample if available.
    if outliers_df is not None and not outliers_df.empty and "sample_uid" in df.columns:
        for uid in outliers_df["sample_uid"].tolist():
            matches = df.index[df["sample_uid"] == uid].tolist()
            if matches:
                add_idx(df.index.get_loc(matches[0]), "outlier_or_disagreement")
                break

    order = np.argsort(df["rot_deg"].to_numpy()) if "rot_deg" in df.columns else np.arange(n)
    quantiles = [0.0, 0.5, 1.0, 0.25, 0.75]
    labels = ["best_pose", "median_pose", "hardest_pose", "q25_pose", "q75_pose"]
    for q, lbl in zip(quantiles, labels):
        pos = int(round(q * (len(order) - 1)))
        add_idx(int(order[pos]), lbl)

    for i in range(n):
        add_idx(i, "sample")
    return picked


def render_pair_cards(
    out_dir: Path,
    dataset_name: str,
    scene_bundles: Dict[Any, Dict[str, Any]],
    metric_names: Sequence[str],
    num_samples: int = 5,
    outliers_df=None,
) -> List[Dict[str, str]]:
    """Render Target vs. Candidate pair comparison cards for representative and outlier samples."""
    if not scene_bundles or num_samples <= 0:
        return []

    # Concatenate scene DataFrames while tracking local index into scene views.
    meta_rows = []
    for scene_id, bundle in scene_bundles.items():
        df_s = bundle["df"]
        views = bundle["views"]
        for local_idx in range(len(df_s)):
            meta_rows.append((scene_id, local_idx, df_s.iloc[local_idx], views))
    if not meta_rows:
        return []

    import pandas as pd

    df_combined = pd.concat([b["df"] for b in scene_bundles.values()], ignore_index=True)
    chosen = _pick_representative_indices(df_combined, num_samples, outliers_df=outliers_df)
    saved: List[Dict[str, str]] = []
    for global_idx, tag in chosen:
        scene_id, local_idx, row_s, views = meta_rows[global_idx]
        row = row_s.to_dict()
        uid = str(row.get("sample_uid", f"{dataset_name}_{scene_id}_{local_idx:03d}"))
        t_rgb = views["target_rgb"][local_idx] if views["target_rgb"] is not None else None
        c_rgb = views["candidate_rgb"][local_idx] if views["candidate_rgb"] is not None else None
        t_mask = views["target_masks"][local_idx] if views.get("target_masks") is not None else None
        c_mask = views["candidate_masks"][local_idx] if views.get("candidate_masks") is not None else None
        cols = [
            ("Target View", t_rgb, t_mask, _format_column_caption(row, metric_names, is_target=True)),
            ("Candidate View", c_rgb, c_mask, _format_column_caption(row, metric_names, is_target=False)),
        ]
        path = _draw_panel(
            out_dir / f"pair_{uid}.png",
            f"{dataset_name} | scene {scene_id} | {uid} ({tag})",
            cols,
        )
        saved.append({"sample_uid": uid, "tag": tag, "kind": "pair", "path": str(path)})
    return saved


def render_optimization_cards(
    out_dir: Path,
    dataset_name: str,
    visual_records: Dict[str, Dict[str, Any]],
    metric_names: Sequence[str],
    num_samples: int = 5,
    include_gif: bool = True,
) -> List[Dict[str, str]]:
    """Render Target | Initial | Optimized side-by-side cards and optional optimization GIFs."""
    if not visual_records or num_samples <= 0:
        return []

    items = [rec for rec in visual_records.values() if rec["optimized"]]
    # Sort by initial rotation error so selection spans easy, median, and hard starts.
    items.sort(key=lambda rec: float(rec["initial_row"].get("rot_deg", 0.0)))
    if len(items) > num_samples:
        idxs = np.unique(np.linspace(0, len(items) - 1, num_samples, dtype=int))
        chosen = [items[int(i)] for i in idxs]
    else:
        chosen = items

    saved: List[Dict[str, str]] = []
    for rec in chosen:
        uid = rec["sample_uid"]
        scene_id = rec["scene_id"]
        cols: List[Tuple[str, Optional[np.ndarray], Optional[np.ndarray], List[str]]] = [
            ("Target", rec["target_rgb"], rec["target_mask"], _format_column_caption({}, metric_names, is_target=True)),
            ("Initial", rec["initial_rgb"], rec["initial_mask"], _format_column_caption(rec["initial_row"], metric_names)),
        ]
        for opt_name, opt_data in rec["optimized"].items():
            cols.append(
                (
                    f"Opt: {opt_name}",
                    opt_data["rgb"],
                    opt_data["mask"],
                    _format_column_caption(opt_data["row"], metric_names),
                )
            )
        png_path = _draw_panel(
            out_dir / f"opt_{uid}.png",
            f"{dataset_name} | scene {scene_id} | {uid} | Target vs Initial vs Optimized",
            cols,
        )
        entry = {"sample_uid": uid, "tag": "optimization", "kind": "optimization", "path": str(png_path)}

        if include_gif and rec["snapshots_rgb"]:
            gif_path = _render_trajectory_gif(out_dir / f"opt_{uid}_traj.gif", dataset_name, rec, metric_names)
            if gif_path is not None:
                entry["gif_path"] = str(gif_path)
        saved.append(entry)
    return saved


def _render_trajectory_gif(
    gif_path: Path,
    dataset_name: str,
    rec: Dict[str, Any],
    metric_names: Sequence[str],
) -> Optional[Path]:
    opt_names = list(rec["snapshots_rgb"].keys())
    if not opt_names:
        return None
    n_frames = min(len(rec["snapshots_rgb"][name]) for name in opt_names)
    if n_frames < 2:
        return None

    frames = []
    tmp_dir = gif_path.parent / "_tmp_gif"
    for f_idx in range(n_frames):
        step_val = rec["snapshots_rgb"][opt_names[0]][f_idx][0]
        cols: List[Tuple[str, Optional[np.ndarray], Optional[np.ndarray], List[str]]] = [
            ("Target", rec["target_rgb"], rec["target_mask"], _format_column_caption({}, metric_names, is_target=True)),
        ]
        for name in opt_names:
            _, rgb, mask, row = rec["snapshots_rgb"][name][f_idx]
            cols.append((f"{name} @ {step_val}", rgb, mask, _format_column_caption(row, metric_names)))
        frame_path = _draw_panel(
            tmp_dir / f"{gif_path.stem}_{f_idx:02d}.png",
            f"{dataset_name} | {rec['sample_uid']} | optimization step {step_val}",
            cols,
        )
        frames.append(Image.open(frame_path).convert("RGB"))
        frame_path.unlink(missing_ok=True)
    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=380, loop=0)
    return gif_path
