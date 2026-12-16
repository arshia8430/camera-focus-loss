"""Statistical, correlation, sensitivity, and separability evaluation modules."""

from eval_framework.evaluation.correlation import compute_correlation_matrix, compute_ranking_table
from eval_framework.evaluation.sensitivity import summarize_sensitivity
from eval_framework.evaluation.separability import compute_roc_curve, summarize_separability
from eval_framework.evaluation.stats import detect_outliers_and_disagreements, summarize_distributions

__all__ = [
    "compute_correlation_matrix",
    "compute_ranking_table",
    "compute_roc_curve",
    "detect_outliers_and_disagreements",
    "summarize_distributions",
    "summarize_sensitivity",
    "summarize_separability",
]
