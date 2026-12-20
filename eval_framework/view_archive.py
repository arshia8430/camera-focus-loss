"""Lossless, deduplicated inputs for post-run view comparison and metric replay."""
from pathlib import Path

import numpy as np
import pandas as pd

from eval_framework.cache import CacheManager, fingerprint_array_dict
from experiments.perturbations import cam_to_numpy


def archive_scored_views(cfg, dataset_name, frame, views, candidate_valid=None):
    """Store scored inputs and attach paths relative to the dataset result directory."""
    if not cfg.evaluation.archive_scored_views:
        return
    store = CacheManager(Path(cfg.output_dir) / dataset_name)
    for role in ("target", "candidate"):
        arrays = {name: views[f"{role}_{name}"] for name in ("rgb", "masks", "depth")
                  if views.get(f"{role}_{name}") is not None}
        paths = []
        for i in range(len(frame)):
            if not arrays or (role == "candidate" and candidate_valid is not None and not candidate_valid[i]):
                paths.append(None)
                continue
            payload = {name: np.asarray(value[i]) for name, value in arrays.items()}
            key = fingerprint_array_dict(payload)
            relative = Path("scored_views") / f"{key}.npz"
            if not (store.root / relative).is_file():
                store.save_npz("scored_views", key, payload)
            paths.append(relative.as_posix())
        frame[f"{role}_view_file"] = paths


def archived_views_available(frame, dataset_dir):
    """Check that a restored score table still has its referenced view files."""
    return all((dataset_dir / relative).is_file()
               for column in ("target_view_file", "candidate_view_file") if column in frame
               for relative in frame[column].dropna().unique())


def add_camera_columns(frame, target, candidate, unit):
    """Record calibrated camera parameters for every scored pair."""
    frame["scene_units_per_metre"] = unit
    for role, camera in (("target", target), ("candidate", candidate)):
        for name, values in cam_to_numpy(camera).items():
            for i, component in enumerate(values.reshape(len(frame), -1).T):
                frame[f"{role}_{name}_{i}"] = component


def score_archived_rgb(frame, dataset_dir, dataset_name, metrics, cache, batch_size=8):
    """Score each valid archived view pair, preserving all other columns and row identities."""
    from eval_framework.metrics.base import MetricContext
    from experiments.protocols import evaluate_metric_suite

    columns = ["target_view_file", "candidate_view_file"]
    if not set(columns) <= set(frame):
        raise ValueError(f"{dataset_dir} lacks archived view references; use the full results ZIP from an archive-enabled run")
    eligible = frame.view_valid.astype(bool) if "view_valid" in frame else pd.Series(True, index=frame.index)
    valid = eligible & frame[columns].notna().all(axis=1)
    result = frame.copy()
    for metric in metrics:
        result[metric.spec.name] = np.nan

    def rgb(relative):
        with np.load(dataset_dir / relative, allow_pickle=False) as arrays:
            return arrays["rgb"] if "rgb" in arrays else None

    for metric in metrics:
        print(f"[{dataset_name}] scoring archived {metric.spec.name} views", flush=True)
        for sid, group in frame.loc[valid].groupby("scene", sort=False):
            for start in range(0, len(group), batch_size):
                batch = group.iloc[start:start + batch_size]
                targets = [rgb(relative) for relative in batch.target_view_file]
                candidates = [rgb(relative) for relative in batch.candidate_view_file]
                keep = [i for i, (t, c) in enumerate(zip(targets, candidates)) if t is not None and c is not None]
                if not keep:
                    continue
                ctx = MetricContext(dataset_name, sid, target_rgb=np.stack([targets[i] for i in keep]),
                                    candidate_rgb=np.stack([candidates[i] for i in keep]), cache=cache)
                scores, _ = evaluate_metric_suite([metric], ctx)
                for name, values in scores.items():
                    result.loc[batch.index[keep], name] = values
    coverage = [{"metric": m.spec.name, "eligible_pairs": int(eligible.sum()), "archived_pairs": int(valid.sum()),
                 "finite_scores": int(np.isfinite(result[m.spec.name]).sum())} for m in metrics]
    return result, coverage


