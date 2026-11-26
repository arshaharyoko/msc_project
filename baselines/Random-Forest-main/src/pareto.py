"""Pareto ranking, crowding distance, and transparent candidate selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def pareto_ranks(objectives: np.ndarray) -> np.ndarray:
    """Return zero-based nondominated sorting ranks."""
    fronts = NonDominatedSorting().do(np.asarray(objectives, dtype=float))
    ranks = np.full(len(objectives), -1, dtype=int)
    for rank, indices in enumerate(fronts):
        ranks[indices] = rank
    return ranks


def crowding_distance(objectives: np.ndarray) -> np.ndarray:
    """Calculate NSGA-II crowding distance for a single front."""
    values = np.asarray(objectives, dtype=float)
    n, m = values.shape
    if n <= 2:
        return np.full(n, np.inf)
    distances = np.zeros(n)
    for column in range(m):
        order = np.argsort(values[:, column], kind="mergesort")
        distances[order[0]] = distances[order[-1]] = np.inf
        span = values[order[-1], column] - values[order[0], column]
        if span <= 0:
            continue
        for position in range(1, n - 1):
            if np.isfinite(distances[order[position]]):
                distances[order[position]] += (
                    values[order[position + 1], column]
                    - values[order[position - 1], column]
                ) / span
    return distances


def rank_candidates(frame: pd.DataFrame, objective_columns: list[str]) -> pd.DataFrame:
    """Add per-base Pareto rank and crowding distance."""
    ranked_parts = []
    for _, part in frame.groupby("base_formulation", sort=False):
        part = part.copy()
        values = part[objective_columns].to_numpy(dtype=float)
        part["pareto_rank"] = pareto_ranks(values)
        part["crowding_distance"] = 0.0
        for rank in sorted(part["pareto_rank"].unique()):
            mask = part["pareto_rank"].eq(rank)
            part.loc[mask, "crowding_distance"] = crowding_distance(
                part.loc[mask, objective_columns].to_numpy(dtype=float)
            )
        ranked_parts.append(part)
    return pd.concat(ranked_parts, ignore_index=True)


def select_representatives(
    feasible_front: pd.DataFrame,
    normalized_columns: list[str],
    raw_objective_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select ideal-distance, per-objective, and diverse front candidates."""
    compromises = []
    per_objective = []
    diverse = []
    for base, part in feasible_front.groupby("base_formulation", sort=False):
        part = part.copy()
        normalized = part[normalized_columns].to_numpy(dtype=float)
        ideal = normalized.min(axis=0)
        nadir = normalized.max(axis=0)
        scaled = (normalized - ideal) / np.maximum(nadir - ideal, 1e-12)
        part["ideal_distance"] = np.linalg.norm(scaled, axis=1)
        compromise = part.nsmallest(1, "ideal_distance").copy()
        compromise["selection_method"] = "equal-axis distance to within-base ideal point"
        compromises.append(compromise)
        for objective in raw_objective_columns:
            selected = part.nsmallest(1, objective).copy()
            selected["selection_method"] = f"best_{objective}"
            per_objective.append(selected)
        order = np.argsort(part["ideal_distance"].to_numpy())
        count = min(5, len(order))
        positions = np.unique(np.linspace(0, len(order) - 1, count).round().astype(int))
        selected = part.iloc[order[positions]].copy()
        selected["selection_method"] = "ideal-distance quantile diversity"
        diverse.append(selected)
    return (
        pd.concat(compromises, ignore_index=True),
        pd.concat(per_objective, ignore_index=True),
        pd.concat(diverse, ignore_index=True),
    )
