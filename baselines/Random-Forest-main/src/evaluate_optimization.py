"""Candidate re-evaluation, applicability, nearest neighbors, and robustness."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .constraints import FormulationConstraints
from .optimizer import OBJECTIVE_COLUMNS
from .uncertainty import ApplicabilityDomain, prediction_uncertainty


def candidate_feature_frame(
    candidates: pd.DataFrame, all_columns: list[str]
) -> pd.DataFrame:
    """Recover sparse-wide model inputs from candidate ingredient columns."""
    frame = pd.DataFrame(0.0, index=candidates.index, columns=all_columns)
    for name in all_columns:
        column = f"ingredient::{name}"
        if column in candidates:
            values = candidates[column]
            frame.loc[values.notna(), name] = values.loc[values.notna()]
    frame.index = candidates["candidate_id"].to_numpy()
    frame.index.name = "candidate_id"
    return frame


def enrich_candidates(
    candidates: pd.DataFrame,
    model: Any,
    fold_models: list[Any],
    domain: ApplicabilityDomain,
    X_observed: pd.DataFrame,
    y_observed: pd.Series,
    uncertainty_config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-evaluate final candidates and add uncertainty/domain evidence."""
    features = candidate_feature_frame(candidates, list(X_observed.columns))
    final_prediction = model.predict(features)
    uncertainty = prediction_uncertainty(
        model,
        features,
        float(uncertainty_config["tree_interval_lower_quantile"]),
        float(uncertainty_config["tree_interval_upper_quantile"]),
    )
    domain_frame = domain.assess(features)
    fold_predictions = (
        np.column_stack([fold.predict(features) for fold in fold_models])
        if fold_models
        else np.empty((len(features), 0))
    )
    enriched = candidates.set_index("candidate_id").copy()
    enriched["predicted_proliferation"] = final_prediction
    for column in uncertainty.columns:
        enriched[column] = uncertainty[column]
    for column in domain_frame.columns:
        enriched[column] = domain_frame[column]
    enriched["cv_ensemble_prediction_mean"] = (
        fold_predictions.mean(axis=1) if fold_predictions.size else np.nan
    )
    enriched["cv_ensemble_prediction_std"] = (
        fold_predictions.std(axis=1, ddof=1)
        if fold_predictions.shape[1] > 1
        else np.nan
    )
    threshold = uncertainty[
        "prediction_standard_deviation_across_trees"
    ].quantile(float(uncertainty_config["flag_standard_deviation_quantile"]))
    enriched["uncertainty_flag"] = (
        enriched["prediction_standard_deviation_across_trees"] > threshold
    )

    observed_lookup = X_observed
    nearest_compositions = []
    nearest_outcomes = []
    predicted_improvements = []
    for _, row in enriched.iterrows():
        nearest_id = row["nearest_training_sample"]
        nearest_row = observed_lookup.loc[nearest_id]
        composition = {
            key: float(value)
            for key, value in nearest_row.items()
            if pd.notna(value) and float(value) != 0.0
        }
        nearest_compositions.append(json.dumps(composition, sort_keys=True))
        outcome = float(y_observed.loc[nearest_id])
        nearest_outcomes.append(json.dumps({"proliferation": outcome}))
        candidate_error = abs(float(row["predicted_proliferation"]) - 1.0)
        observed_error = abs(outcome - 1.0)
        predicted_improvements.append(observed_error - candidate_error)
    enriched["nearest_observed_ingredient_composition"] = nearest_compositions
    enriched["nearest_observed_outcomes"] = nearest_outcomes
    enriched["predicted_improvement_over_nearest_observation"] = predicted_improvements
    enriched = enriched.reset_index()
    applicability = enriched[
        [
            "candidate_id",
            "base_formulation",
            "within_feature_ranges",
            "nearest_training_distance",
            "nearest_training_sample",
            "applicability_score",
            "extrapolation_flag",
            "uncertainty_flag",
        ]
    ].copy()
    return enriched, applicability


def robustness_analysis(
    selected: pd.DataFrame,
    base_values_by_name: dict[str, pd.Series],
    feature_summary: pd.DataFrame,
    model: Any,
    all_columns: list[str],
    relative_tolerance: float,
    tolerance_basis: str,
    perturbations: int,
    max_repair_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Perturb selected formulations under a labeled configurable tolerance."""
    rng = np.random.default_rng(seed)
    rows = []
    for candidate in selected.itertuples(index=False):
        base_values = base_values_by_name[candidate.base_formulation]
        constraints = FormulationConstraints.for_base(
            base_values, feature_summary, max_repair_fraction
        )
        nominal = np.array(
            [
                float(getattr(candidate, f"_ingredient_{index}", np.nan))
                for index in range(len(constraints.ingredient_names))
            ]
        )
        # Namedtuple field mangling is implementation-specific; use the source row.
        source_row = selected.loc[selected["candidate_id"].eq(candidate.candidate_id)].iloc[0]
        nominal = np.array(
            [
                float(source_row[f"ingredient::{name}"])
                for name in constraints.ingredient_names
            ]
        )
        noise = rng.uniform(
            -relative_tolerance, relative_tolerance, size=(perturbations, len(nominal))
        )
        raw = nominal[None, :] * (1.0 + noise)
        violation = (
            (raw < constraints.lower_bounds[None, :])
            | (raw > constraints.upper_bounds[None, :])
        ).any(axis=1)
        repaired = np.clip(
            raw, constraints.lower_bounds[None, :], constraints.upper_bounds[None, :]
        )
        features = pd.DataFrame(0.0, index=np.arange(perturbations), columns=all_columns)
        for index, name in enumerate(constraints.ingredient_names):
            features[name] = repaired[:, index]
        predictions = np.asarray(model.predict(features), dtype=float)
        errors = np.abs(predictions - 1.0)
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "base_formulation": candidate.base_formulation,
                "relative_perturbation_tolerance": relative_tolerance,
                "tolerance_basis": tolerance_basis,
                "perturbations": perturbations,
                "robustness_mean": float(predictions.mean()),
                "robustness_standard_deviation": float(predictions.std(ddof=1)),
                "worst_case_objective": float(errors.max()),
                "mean_target_error_under_perturbation": float(errors.mean()),
                "constraint_violation_under_perturbation": float(violation.mean()),
            }
        )
    return pd.DataFrame(rows)
