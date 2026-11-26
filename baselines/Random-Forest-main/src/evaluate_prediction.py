"""Prediction metrics, confidence intervals, and baseline comparisons."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def _safe_correlation(function: Callable, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(function(y_true, y_pred).statistic)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reference_std: float,
) -> dict[str, float]:
    """Calculate all required target-specific metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    denominator = reference_std if np.isfinite(reference_std) and reference_std > 0 else np.nan
    return {
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "explained_variance": float(explained_variance_score(y_true, y_pred)),
        "pearson": _safe_correlation(pearsonr, y_true, y_pred),
        "spearman": _safe_correlation(spearmanr, y_true, y_pred),
        "nmae": float(mae / denominator),
        "nrmse": float(rmse / denominator),
        "n": int(len(y_true)),
    }


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reference_std: float,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Percentile bootstrap 95% intervals for every scalar metric."""
    rng = np.random.default_rng(seed)
    metrics = []
    for _ in range(int(repetitions)):
        indices = rng.integers(0, len(y_true), len(y_true))
        metrics.append(regression_metrics(y_true[indices], y_pred[indices], reference_std))
    frame = pd.DataFrame(metrics)
    point = regression_metrics(y_true, y_pred, reference_std)
    rows = []
    for metric, value in point.items():
        if metric == "n":
            continue
        values = frame[metric].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "metric": metric,
                "estimate": value,
                "ci_lower_95": float(values.quantile(0.025)) if len(values) else np.nan,
                "ci_upper_95": float(values.quantile(0.975)) if len(values) else np.nan,
                "bootstrap_repetitions": repetitions,
            }
        )
    return pd.DataFrame(rows)
