"""Experiment protocols and controlled camera perturbation generators."""

from experiments.perturbations import (
    apply_focal_sweep,
    apply_rotation_sweep,
    apply_translation_sweep,
    build_pair_suite,
    build_sensitivity_suite,
    compute_pose_errors_np,
    label_separability_pairs,
)

__all__ = [
    "apply_focal_sweep",
    "apply_rotation_sweep",
    "apply_translation_sweep",
    "build_pair_suite",
    "build_sensitivity_suite",
    "compute_pose_errors_np",
    "label_separability_pairs",
]
