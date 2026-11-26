"""Validated configuration and scientifically evidenced task definitions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


RunMode = Literal["quick", "full"]


@dataclass(frozen=True)
class ObjectiveDefinition:
    """One optimization objective expressed in minimization form."""

    name: str
    direction: str
    unit: str
    surrogate_target: str
    transformation: str


OBJECTIVES = (
    ObjectiveDefinition(
        "proliferation_target_error",
        "minimize",
        "dimensionless",
        "proliferation",
        "abs(predicted_proliferation - 1.0)",
    ),
    ObjectiveDefinition(
        "concentration_burden",
        "minimize",
        "mean log1p(mg/L)",
        "analytic",
        "mean(log1p(concentration))",
    ),
    ObjectiveDefinition(
        "base_recipe_deviation",
        "minimize",
        "mean squared log1p(mg/L) difference",
        "analytic",
        "mean((log1p(candidate)-log1p(base))**2)",
    ),
)


def load_config(path: Path, mode: RunMode, seed: int) -> dict[str, Any]:
    """Load, validate, and apply quick/full execution settings."""
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    required = {"project", "data", "split", "model", "optimization", "uncertainty", "robustness"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Configuration lacks sections: {sorted(missing)}")

    merged = deepcopy(config)
    overlay = merged[f"{mode}_test" if mode == "quick" else "full_run"]
    for key in ("outer_folds", "inner_folds", "search_iterations", "bootstrap_repetitions", "permutation_repetitions"):
        if key in overlay:
            merged["model"][key] = overlay[key]
    for key in ("population_size", "generations", "replicates"):
        if key in overlay:
            merged["optimization"][key] = overlay[key]
    if "perturbations_per_candidate" in overlay:
        merged["robustness"]["perturbations_per_candidate"] = overlay["perturbations_per_candidate"]
    if mode == "quick":
        merged["model"]["quick_n_estimators"] = overlay["n_estimators"]

    merged["project"]["random_state"] = int(seed)
    replicates = int(merged["optimization"]["replicates"])
    merged["optimization"]["seeds"] = [seed + index for index in range(replicates)]

    if merged["project"]["target"] != "proliferation":
        raise ValueError("Only the evidenced proliferation target is valid for this dataset")
    if float(merged["project"]["desired_target"]) != 1.0:
        raise ValueError("MVRRAE source evidence defines the positive target as 1.0")
    if not (0 < float(merged["split"]["test_fraction"]) < 0.5):
        raise ValueError("test_fraction must be between 0 and 0.5")
    if int(merged["optimization"]["population_size"]) < 4:
        raise ValueError("NSGA-II population_size must be at least 4")
    if int(merged["optimization"]["generations"]) < 1:
        raise ValueError("NSGA-II generations must be positive")
    if merged["data"].get("use_component_vectors"):
        raise ValueError("Primary Random Forest baseline may not use MVRRAE component vectors")
    return merged
