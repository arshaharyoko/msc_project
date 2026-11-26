"""Transparent physical-unit and normalized optimization objectives."""

from __future__ import annotations

import numpy as np


def proliferation_target_error(prediction: np.ndarray, desired: float = 1.0) -> np.ndarray:
    """Absolute target-value error for the RF proliferation surrogate."""
    return np.abs(np.asarray(prediction, dtype=float) - desired)


def concentration_burden(concentrations: np.ndarray) -> np.ndarray:
    """Mean log1p concentration burden over fixed base ingredients."""
    values = np.asarray(concentrations, dtype=float)
    return np.mean(np.log1p(np.clip(values, 0.0, None)), axis=1)


def base_recipe_deviation(
    concentrations: np.ndarray, base_concentrations: np.ndarray
) -> np.ndarray:
    """Mean squared deviation from base log-concentrations."""
    values = np.log1p(np.clip(np.asarray(concentrations, dtype=float), 0.0, None))
    base = np.log1p(np.clip(np.asarray(base_concentrations, dtype=float), 0.0, None))
    return np.mean((values - base) ** 2, axis=1)


def objective_denominators(
    upper_bounds: np.ndarray, base_concentrations: np.ndarray
) -> np.ndarray:
    """Predefine scales before optimization for fair hypervolume calculation."""
    upper_log = np.log1p(np.clip(upper_bounds, 0.0, None))
    base_log = np.log1p(np.clip(base_concentrations, 0.0, None))
    burden_max = max(float(np.mean(upper_log)), 1e-12)
    deviation_max = max(
        float(np.mean(np.maximum(base_log**2, (upper_log - base_log) ** 2))),
        1e-12,
    )
    return np.array([1.0, burden_max, deviation_max], dtype=float)


def normalize_objectives(objectives: np.ndarray, denominators: np.ndarray) -> np.ndarray:
    """Normalize all minimization objectives against predefined common scales."""
    return np.asarray(objectives, dtype=float) / np.asarray(denominators, dtype=float)
