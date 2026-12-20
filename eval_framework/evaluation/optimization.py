"""Matched optimizer comparisons with scene-level uncertainty estimates."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_optimizer_comparisons(final, metric_specs, baselines=("Hard", "P-MSE")):
    """Average paired method-minus-baseline differences within scene, then across scenes."""
    directions = {"pose_success": True, "rot_deg": False, "trans_m": False, "logf": False,
                  "speed": True, "normalized_pose_error": False, "depth_alignment": True,
                  "surface_overlap": True, "depth_correspondence_error": False}
    directions.update({name: spec.higher_is_better for name, spec in metric_specs.items()
                       if spec.category != "geometric"})
    groups = {name: group.set_index(["scene", "sample_uid"]) for name, group in final.groupby("optimizer")}
    rows = []
    for baseline in baselines:
        if baseline not in groups:
            continue
        for method, group in groups.items():
            if method == baseline:
                continue
            for metric, higher in directions.items():
                if metric not in group or metric not in groups[baseline]:
                    continue
                delta = (group[metric] - groups[baseline][metric]).replace([np.inf, -np.inf], np.nan).dropna()
                if delta.empty:
                    continue
                scene_delta = delta.groupby(level="scene").mean().to_numpy()
                low = high = np.nan
                if len(scene_delta) >= 2:
                    rng = np.random.default_rng(0)
                    boot = scene_delta[rng.integers(len(scene_delta), size=(1000, len(scene_delta)))].mean(axis=1)
                    low, high = np.percentile(boot, [2.5, 97.5])
                rows.append({"optimizer": method, "baseline": baseline, "metric": metric,
                             "higher_is_better": higher, "mean_paired_delta": float(scene_delta.mean()),
                             "bootstrap_lo": low, "bootstrap_hi": high,
                             "n_samples": len(delta), "n_scenes": len(scene_delta)})
    return pd.DataFrame(rows)
