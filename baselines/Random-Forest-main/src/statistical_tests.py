"""Valid paired prediction tests and multiple-testing correction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import permutation_test, wilcoxon


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(values, np.nan)
    valid = np.isfinite(values)
    subset = values[valid]
    if not len(subset):
        return adjusted
    order = np.argsort(subset)
    ranked = subset[order]
    corrected = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    adjusted[valid] = np.minimum(corrected[inverse], 1.0)
    return adjusted


def paired_model_tests(
    predictions: pd.DataFrame,
    reference_column: str = "rf_prediction",
    comparison_columns: tuple[str, ...] = (
        "dummy_mean_prediction",
        "dummy_median_prediction",
        "ridge_prediction",
    ),
    seed: int = 42,
) -> pd.DataFrame:
    """Compare paired absolute test errors without treating Pareto points as replicates."""
    rows = []
    actual = predictions["actual"].to_numpy(dtype=float)
    reference_error = np.abs(
        predictions[reference_column].to_numpy(dtype=float) - actual
    )
    for comparison in comparison_columns:
        other_error = np.abs(predictions[comparison].to_numpy(dtype=float) - actual)
        difference = reference_error - other_error
        try:
            wilcoxon_p = float(wilcoxon(difference).pvalue)
        except ValueError:
            wilcoxon_p = np.nan
        permutation = permutation_test(
            (reference_error, other_error),
            statistic=lambda left, right, axis: np.mean(left - right, axis=axis),
            permutation_type="samples",
            vectorized=True,
            n_resamples=9999,
            random_state=seed,
        )
        rows.append(
            {
                "target": "proliferation",
                "comparison": f"random_forest_vs_{comparison.removesuffix('_prediction')}",
                "paired_n": len(actual),
                "mean_absolute_error_difference_rf_minus_comparison": float(
                    difference.mean()
                ),
                "median_absolute_error_difference": float(np.median(difference)),
                "paired_effect_size_mean_over_sd": float(
                    difference.mean() / difference.std(ddof=1)
                )
                if difference.std(ddof=1) > 0
                else np.nan,
                "wilcoxon_p": wilcoxon_p,
                "paired_permutation_p": float(permutation.pvalue),
                "interpretation_scope": "same untouched RF test observations",
            }
        )
    frame = pd.DataFrame(rows)
    frame["wilcoxon_p_bh"] = benjamini_hochberg(frame["wilcoxon_p"].to_numpy())
    frame["paired_permutation_p_bh"] = benjamini_hochberg(
        frame["paired_permutation_p"].to_numpy()
    )
    return frame
