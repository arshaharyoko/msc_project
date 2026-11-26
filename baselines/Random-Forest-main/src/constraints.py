"""Explicit formulation constraints, deterministic repair, and validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RepairResult:
    """Raw and repaired values with an auditable repair magnitude."""

    raw: np.ndarray
    repaired: np.ndarray
    repair_magnitude: float
    excessive_repair: bool


@dataclass
class FormulationConstraints:
    """Fixed-identity, nonnegative, empirically bounded formulation domain."""

    ingredient_names: list[str]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    bound_basis: str
    max_repair_fraction: float = 0.05

    @classmethod
    def for_base(
        cls,
        base_values: pd.Series,
        feature_summary: pd.DataFrame,
        max_repair_fraction: float,
    ) -> "FormulationConstraints":
        """Build bounds only for quantified ingredients in one base recipe."""
        summary = feature_summary.set_index("ingredient_name")
        names = [
            name
            for name, value in base_values.items()
            if pd.notna(value) and float(value) >= 0 and name in summary.index
        ]
        lower = np.zeros(len(names), dtype=float)
        upper = np.array(
            [
                max(
                    float(base_values[name]),
                    float(summary.loc[name, "maximum_observed"]),
                )
                for name in names
            ],
            dtype=float,
        )
        return cls(
            ingredient_names=names,
            lower_bounds=lower,
            upper_bounds=upper,
            bound_basis="data-supported interpolation bounds",
            max_repair_fraction=float(max_repair_fraction),
        )

    def repair(self, values: np.ndarray) -> RepairResult:
        """Deterministically clip small numerical violations and flag large ones."""
        raw = np.asarray(values, dtype=float)
        repaired = np.clip(raw, self.lower_bounds, self.upper_bounds)
        scale = np.maximum(self.upper_bounds - self.lower_bounds, 1.0)
        relative = np.abs(repaired - raw) / scale
        magnitude = float(np.linalg.norm(relative) / np.sqrt(max(len(relative), 1)))
        return RepairResult(
            raw=raw.copy(),
            repaired=repaired,
            repair_magnitude=magnitude,
            excessive_repair=bool(magnitude > self.max_repair_fraction),
        )

    def validate(self, values: np.ndarray, tolerance: float = 1e-9) -> dict[str, object]:
        """Validate every hard constraint independently."""
        array = np.asarray(values, dtype=float)
        finite = bool(np.isfinite(array).all())
        nonnegative = bool((array >= self.lower_bounds - tolerance).all()) if finite else False
        within_upper = bool((array <= self.upper_bounds + tolerance).all()) if finite else False
        violations = np.maximum(self.lower_bounds - array, 0) + np.maximum(
            array - self.upper_bounds, 0
        )
        total_violation = float(np.nansum(violations))
        return {
            "finite": finite,
            "nonnegative": nonnegative,
            "within_upper_bounds": within_upper,
            "fixed_component_identity": True,
            "sum_constraint_applicable": False,
            "sum_of_ingredients": float(np.nansum(array)),
            "total_constraint_violation": total_violation,
            "constraint_status": "feasible"
            if finite and nonnegative and within_upper
            else "infeasible",
        }
