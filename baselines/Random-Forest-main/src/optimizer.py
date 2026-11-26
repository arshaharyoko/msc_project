"""Repeated, bounded NSGA-II optimization over fixed-identity base recipes."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from .constraints import FormulationConstraints
from .objective_functions import (
    base_recipe_deviation,
    concentration_burden,
    normalize_objectives,
    objective_denominators,
    proliferation_target_error,
)
from .pareto import rank_candidates
from .uncertainty import ApplicabilityDomain


OBJECTIVE_COLUMNS = [
    "objective_proliferation_target_error",
    "objective_concentration_burden",
    "objective_base_recipe_deviation",
]
NORMALIZED_COLUMNS = [f"normalized_{name}" for name in OBJECTIVE_COLUMNS]


class SurrogateProblem(Problem):
    """Pymoo problem using log-concentration variables and RF prediction."""

    def __init__(
        self,
        model: Any,
        all_columns: list[str],
        base_values: pd.Series,
        constraints: FormulationConstraints,
        desired_target: float,
        applicability_domain: ApplicabilityDomain,
        enforce_applicability: bool,
    ) -> None:
        self.model = model
        self.all_columns = all_columns
        self.base_values = base_values
        self.constraints_model = constraints
        self.desired_target = desired_target
        self.applicability_domain = applicability_domain
        self.enforce_applicability = enforce_applicability
        self.base_decisions = base_values.loc[constraints.ingredient_names].to_numpy(dtype=float)
        self.denominators = objective_denominators(
            constraints.upper_bounds, self.base_decisions
        )
        super().__init__(
            n_var=len(constraints.ingredient_names),
            n_obj=3,
            n_ieq_constr=1 if enforce_applicability else 0,
            xl=np.log1p(constraints.lower_bounds),
            xu=np.log1p(constraints.upper_bounds),
        )

    def candidate_frame(self, concentrations: np.ndarray) -> pd.DataFrame:
        """Build the same sparse-wide feature frame used for model fitting."""
        frame = pd.DataFrame(
            0.0, index=np.arange(len(concentrations)), columns=self.all_columns
        )
        for index, name in enumerate(self.constraints_model.ingredient_names):
            frame[name] = concentrations[:, index]
        for name, value in self.base_values.items():
            if name in frame.columns and pd.isna(value):
                frame[name] = np.nan
        return frame

    def evaluate_physical(
        self, concentrations: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        frame = self.candidate_frame(concentrations)
        prediction = np.asarray(self.model.predict(frame), dtype=float)
        objectives = np.column_stack(
            [
                proliferation_target_error(prediction, self.desired_target),
                concentration_burden(concentrations),
                base_recipe_deviation(concentrations, self.base_decisions),
            ]
        )
        return prediction, objectives, frame

    def _evaluate(self, log_concentrations: np.ndarray, out: dict, *args, **kwargs) -> None:
        concentrations = np.expm1(np.asarray(log_concentrations, dtype=float))
        _, objectives, frame = self.evaluate_physical(concentrations)
        out["F"] = objectives
        if self.enforce_applicability:
            assessment = self.applicability_domain.assess(frame)
            out["G"] = (
                assessment["nearest_training_distance"].to_numpy()
                - self.applicability_domain.threshold
            )[:, None]


class ConvergenceCallback(Callback):
    """Record fixed-reference normalized hypervolume and feasibility by generation."""

    def __init__(self, denominators: np.ndarray, reference: np.ndarray) -> None:
        super().__init__()
        self.denominators = denominators
        self.indicator = HV(ref_point=reference)
        self.rows: list[dict[str, Any]] = []

    def notify(self, algorithm) -> None:
        objectives = algorithm.pop.get("F")
        violations = algorithm.pop.get("CV")
        feasible = (
            np.ones(len(objectives), dtype=bool)
            if violations is None
            else np.asarray(violations).reshape(-1) <= 0
        )
        normalized = normalize_objectives(objectives[feasible], self.denominators)
        hypervolume = float(self.indicator(normalized)) if len(normalized) else 0.0
        self.rows.append(
            {
                "generation": int(algorithm.n_gen),
                "hypervolume_normalized": hypervolume,
                "constraint_violation_rate": float(1.0 - feasible.mean()),
                "nondominated_population_size": int(len(objectives)),
                "best_target_error": float(np.min(objectives[:, 0])),
                "best_concentration_burden": float(np.min(objectives[:, 1])),
                "best_base_deviation": float(np.min(objectives[:, 2])),
            }
        )


@dataclass
class OptimizationOutputs:
    candidates: pd.DataFrame
    run_summary: pd.DataFrame
    convergence: pd.DataFrame
    elapsed_seconds: float
    failures: list[str]


def optimize_base_recipe(
    base_name: str,
    base_sample_id: str,
    base_values: pd.Series,
    feature_summary: pd.DataFrame,
    model: Any,
    all_columns: list[str],
    applicability_domain: ApplicabilityDomain,
    config: dict,
) -> OptimizationOutputs:
    """Run every configured independent NSGA-II replicate for one formulation."""
    started = time.perf_counter()
    opt = config["optimization"]
    constraints = FormulationConstraints.for_base(
        base_values,
        feature_summary,
        float(opt["max_repair_fraction"]),
    )
    if not constraints.ingredient_names:
        raise ValueError(f"{base_name} has no quantified ingredient decision variables")
    problem = SurrogateProblem(
        model=model,
        all_columns=all_columns,
        base_values=base_values,
        constraints=constraints,
        desired_target=float(config["project"]["desired_target"]),
        applicability_domain=applicability_domain,
        enforce_applicability=bool(opt["enforce_applicability_as_hard_constraint"]),
    )
    candidate_parts: list[pd.DataFrame] = []
    run_rows: list[dict[str, Any]] = []
    convergence_parts: list[pd.DataFrame] = []
    failures: list[str] = []
    mutation_probability = opt["mutation_probability"]
    if mutation_probability is None:
        mutation_probability = 1.0 / len(constraints.ingredient_names)

    for replicate, seed in enumerate(opt["seeds"], start=1):
        try:
            callback = ConvergenceCallback(
                problem.denominators,
                np.asarray(opt["hypervolume_reference_normalized"], dtype=float),
            )
            rng = np.random.default_rng(int(seed))
            population_size = int(opt["population_size"])
            initial = rng.uniform(
                problem.xl,
                problem.xu,
                size=(population_size, problem.n_var),
            )
            base_log = np.log1p(problem.base_decisions)
            local_count = min(population_size, max(4, population_size // 4))
            initial[0] = base_log
            if local_count > 1:
                local_scale = 0.01 * np.maximum(problem.xu - problem.xl, 1e-12)
                initial[1:local_count] = np.clip(
                    base_log[None, :]
                    + rng.normal(
                        0.0,
                        local_scale,
                        size=(local_count - 1, problem.n_var),
                    ),
                    problem.xl,
                    problem.xu,
                )
            algorithm = NSGA2(
                pop_size=population_size,
                sampling=initial,
                crossover=SBX(
                    prob=float(opt["crossover_probability"]),
                    eta=float(opt["crossover_distribution_index"]),
                ),
                mutation=PM(
                    prob=float(mutation_probability),
                    eta=float(opt["mutation_distribution_index"]),
                ),
                eliminate_duplicates=True,
            )
            run_started = time.perf_counter()
            result = minimize(
                problem,
                algorithm,
                termination=("n_gen", int(opt["generations"])),
                seed=int(seed),
                callback=callback,
                save_history=False,
                verbose=False,
            )
            run_seconds = time.perf_counter() - run_started
            log_values = np.atleast_2d(result.X)
            concentrations = np.expm1(log_values)
            predictions, objectives, _ = problem.evaluate_physical(concentrations)
            normalized = normalize_objectives(objectives, problem.denominators)
            rows = []
            for position, values in enumerate(concentrations):
                repair = constraints.repair(values)
                validation = constraints.validate(repair.repaired)
                row: dict[str, Any] = {
                    "candidate_id": f"{base_name.lower()}_s{seed}_c{position:04d}",
                    "base_formulation": base_name,
                    "base_sample_id": base_sample_id,
                    "optimization_seed": int(seed),
                    "replicate": replicate,
                    "predicted_proliferation": predictions[position],
                    "raw_candidate": json.dumps(
                        dict(zip(constraints.ingredient_names, repair.raw.tolist(), strict=True)),
                        sort_keys=True,
                    ),
                    "repaired_candidate": json.dumps(
                        dict(
                            zip(
                                constraints.ingredient_names,
                                repair.repaired.tolist(),
                                strict=True,
                            )
                        ),
                        sort_keys=True,
                    ),
                    "repair_magnitude": repair.repair_magnitude,
                    "excessive_repair": repair.excessive_repair,
                    "bound_basis": constraints.bound_basis,
                    "source_missing_concentration_count": int(base_values.isna().sum()),
                    "complete_source_quantification": bool(base_values.notna().all()),
                    **validation,
                }
                for index, column in enumerate(OBJECTIVE_COLUMNS):
                    row[column] = objectives[position, index]
                    row[NORMALIZED_COLUMNS[index]] = normalized[position, index]
                for name, value in zip(
                    constraints.ingredient_names, repair.repaired, strict=True
                ):
                    row[f"ingredient::{name}"] = value
                rows.append(row)
            candidate_parts.append(pd.DataFrame(rows))
            convergence = pd.DataFrame(callback.rows)
            convergence.insert(0, "optimization_seed", seed)
            convergence.insert(0, "base_formulation", base_name)
            convergence_parts.append(convergence)
            run_rows.append(
                {
                    "base_formulation": base_name,
                    "optimization_seed": seed,
                    "status": "success",
                    "population_size": int(opt["population_size"]),
                    "generations": int(opt["generations"]),
                    "generated_candidates": int(opt["population_size"])
                    * int(opt["generations"]),
                    "final_pareto_size": len(concentrations),
                    "final_hypervolume_normalized": callback.rows[-1][
                        "hypervolume_normalized"
                    ],
                    "constraint_violation_rate": callback.rows[-1][
                        "constraint_violation_rate"
                    ],
                    "run_seconds": run_seconds,
                }
            )
        except Exception as exc:
            message = f"{base_name}/seed={seed}: {type(exc).__name__}: {exc}"
            failures.append(message)
            run_rows.append(
                {
                    "base_formulation": base_name,
                    "optimization_seed": seed,
                    "status": "failed",
                    "error": message,
                }
            )
    if not candidate_parts:
        raise RuntimeError(f"All optimization runs failed for {base_name}: {failures}")
    candidates = rank_candidates(
        pd.concat(candidate_parts, ignore_index=True), OBJECTIVE_COLUMNS
    )
    return OptimizationOutputs(
        candidates=candidates,
        run_summary=pd.DataFrame(run_rows),
        convergence=pd.concat(convergence_parts, ignore_index=True),
        elapsed_seconds=time.perf_counter() - started,
        failures=failures,
    )
