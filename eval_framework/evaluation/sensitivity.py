"""Sensitivity analysis across isolated translation, rotation, and focal perturbations."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


def summarize_sensitivity(df_sens: pd.DataFrame, metric_specs: Dict[str, object]) -> pd.DataFrame:
    """Quantify monotonicity and dynamic range for each metric and perturbation factor."""
    if df_sens.empty:
        return pd.DataFrame()

    rows = []
    for factor, group in df_sens.groupby("factor"):
        mags = group["magnitude"].to_numpy(dtype=np.float64)
        # Convert focal ratios to symmetric log distance from 1.0; translation/rotation use |magnitude|.
        dist = np.abs(np.log(np.maximum(mags, 1e-8))) if factor == "focal" else np.abs(mags)

        for name, spec in metric_specs.items():
            if name not in group.columns:
                continue
            vals = group[name].to_numpy(dtype=np.float64)
            valid = np.isfinite(vals) & np.isfinite(dist)
            if valid.sum() < 4:
                continue
            v = vals[valid]
            d = dist[valid]
            # Expected direction: similarity decreases with perturbation distance; loss increases.
            expected_sign_vals = -v if spec.higher_is_better else v
            mono = (
                float(stats.spearmanr(d, expected_sign_vals)[0])
                if np.std(expected_sign_vals) > 1e-12 and np.std(d) > 1e-12
                else 0.0
            )
            q05, q95 = np.percentile(v, [5.0, 95.0])
            span = float(q95 - q05)
            std = float(np.std(v))
            rows.append(
                {
                    "factor": factor,
                    "metric": name,
                    "category": spec.category,
                    "higher_is_better": spec.higher_is_better,
                    "monotonicity_rho": mono,
                    "dynamic_range_p95_p05": span,
                    "std": std,
                    "n_samples": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows)
