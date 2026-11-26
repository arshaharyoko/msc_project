"""RBF-SVR surrogate modelling and concentration-space formulation optimization.

The SVR is trained at formulation level. Each formulation is represented by
concentration-weighted component embeddings, and the binary proliferation flag
is treated as a continuous response in [0, 1]. Formula generation is an
inverse-design step: ingredient identities are fixed to a valid base recipe
while a bounded numerical optimizer changes their log-concentrations.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


DEFAULT_CONCENTRATION_MG_L = 1.0


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate the formulation database."""
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not records:
        raise ValueError("The formulation database must be a nonempty JSON list.")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Every formulation record must be a JSON object.")
    return records


def _normalise_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def _concentration(component: dict[str, Any]) -> float:
    raw = component.get("concentration")
    value = DEFAULT_CONCENTRATION_MG_L if raw is None else float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid component concentration: {raw!r}")
    return value


def discover_modalities(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Return one fixed component-vector dimension for every modality."""
    dimensions: dict[str, set[int]] = {}
    for record in records:
        for component in record.get("components") or []:
            modality = _normalise_text(component.get("component_source"))
            vector = np.asarray(component.get("component_vec"), dtype=float)
            if not modality or vector.ndim != 1 or vector.size == 0:
                raise ValueError("Every component needs a modality and a 1-D vector.")
            if not np.isfinite(vector).all():
                raise ValueError("Component vectors must contain only finite values.")
            dimensions.setdefault(modality, set()).add(int(vector.size))
    inconsistent = {
        modality: sorted(values)
        for modality, values in dimensions.items()
        if len(values) != 1
    }
    if inconsistent:
        raise ValueError(f"Inconsistent vector dimensions: {inconsistent}")
    if not dimensions:
        raise ValueError("No component-vector modalities were found.")
    return {
        modality: next(iter(values))
        for modality, values in sorted(dimensions.items())
    }


def feature_names(modalities: dict[str, int]) -> list[str]:
    """Names for concentration-sensitive, formulation-level predictors.

    Component-count predictors are deliberately absent. In this database all
    negative synthetic records contain five ingredients, making count a severe
    construction shortcut that is also constant during concentration search.
    """
    names: list[str] = []
    for modality, dimension in modalities.items():
        names.extend(
            f"{modality}_weighted_sum_{index:04d}" for index in range(dimension)
        )
        names.extend(
            [
                f"{modality}_concentration_sum",
                f"{modality}_log_concentration_sum",
                f"{modality}_log_concentration_mean",
            ]
        )
    names.extend(["all_concentration_sum", "all_log_concentration_sum"])
    return names


@dataclass(frozen=True)
class CandidateFeatureMap:
    """Fast map from a base recipe's log-concentrations to SVR predictors."""

    names: tuple[str, ...]
    modality_order: tuple[str, ...]
    modality_indices: dict[str, np.ndarray]
    modality_vectors: dict[str, np.ndarray]
    original_concentrations: np.ndarray

    @classmethod
    def from_record(
        cls, record: dict[str, Any], modalities: dict[str, int]
    ) -> "CandidateFeatureMap":
        components = record.get("components") or []
        if not components:
            raise ValueError("The selected base formulation has no components.")

        modality_indices: dict[str, np.ndarray] = {}
        modality_vectors: dict[str, np.ndarray] = {}
        for modality, dimension in modalities.items():
            indices: list[int] = []
            vectors: list[np.ndarray] = []
            for index, component in enumerate(components):
                if _normalise_text(component.get("component_source")) != modality:
                    continue
                vector = np.asarray(component.get("component_vec"), dtype=float)
                if vector.shape != (dimension,) or not np.isfinite(vector).all():
                    raise ValueError(
                        f"Base component {index} has an invalid {modality} vector."
                    )
                indices.append(index)
                vectors.append(vector)
            modality_indices[modality] = np.asarray(indices, dtype=int)
            modality_vectors[modality] = (
                np.vstack(vectors)
                if vectors
                else np.empty((0, dimension), dtype=float)
            )

        return cls(
            names=tuple(feature_names(modalities)),
            modality_order=tuple(modalities),
            modality_indices=modality_indices,
            modality_vectors=modality_vectors,
            original_concentrations=np.asarray(
                [_concentration(component) for component in components], dtype=float
            ),
        )

    def transform_log_concentrations(self, log_concentrations: np.ndarray) -> np.ndarray:
        """Construct one raw predictor row from ``log1p(concentration)`` values."""
        z = np.asarray(log_concentrations, dtype=float)
        if z.shape != self.original_concentrations.shape:
            raise ValueError(
                f"Expected {self.original_concentrations.size} concentrations; "
                f"received shape {z.shape}."
            )
        if not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError("Log-concentrations must be finite and nonnegative.")

        concentrations = np.expm1(z)
        values: list[float] = []
        for modality in self.modality_order:
            indices = self.modality_indices[modality]
            vectors = self.modality_vectors[modality]
            modality_z = z[indices]
            modality_concentrations = concentrations[indices]
            pooled = (
                modality_z @ vectors
                if indices.size
                else np.zeros(vectors.shape[1], dtype=float)
            )
            values.extend(np.asarray(pooled, dtype=float).tolist())
            values.extend(
                [
                    float(modality_concentrations.sum()),
                    float(modality_z.sum()),
                    float(modality_z.mean()) if modality_z.size else 0.0,
                ]
            )
        values.extend([float(concentrations.sum()), float(z.sum())])
        output = np.asarray(values, dtype=float)
        if output.size != len(self.names):
            raise RuntimeError("Internal feature-name and feature-value mismatch.")
        return output

    def transform_original(self) -> np.ndarray:
        return self.transform_log_concentrations(
            np.log1p(self.original_concentrations)
        )


def build_feature_matrix(
    records: Sequence[dict[str, Any]], modalities: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build one concentration-sensitive predictor row per formulation."""
    names = feature_names(modalities)
    rows: list[np.ndarray] = []
    targets: list[float] = []
    for index, record in enumerate(records):
        if not (record.get("components") or []):
            continue
        feature_map = CandidateFeatureMap.from_record(record, modalities)
        row = feature_map.transform_original()
        target = float(record.get("proliferation"))
        if not math.isfinite(target):
            raise ValueError(f"Record {index} has an invalid proliferation target.")
        rows.append(row)
        targets.append(target)
    X = np.vstack(rows)
    y = np.asarray(targets, dtype=float)
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("This optimizer expects proliferation targets encoded as 0/1.")
    return X, y, names


def nonempty_record_indices(records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Indices retained by :func:`build_feature_matrix`."""
    return np.asarray(
        [
            index
            for index, record in enumerate(records)
            if record.get("components") or []
        ],
        dtype=int,
    )


def leakage_groups(records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Connect records sharing source, product, or target-free ingredient identity."""
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    owner: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        identities = [
            (
                _normalise_text(component.get("component_source")),
                _normalise_text(component.get("component")),
            )
            for component in record.get("components") or []
        ]
        signature = hashlib.sha256(
            json.dumps(identities, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        keys = [("formula", signature)]
        source = _normalise_text(record.get("source"))
        product = _normalise_text(record.get("product"))
        if source:
            keys.append(("source", source))
        if product:
            keys.append(("product", product))
        for key in keys:
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index

    roots = [find(index) for index in range(len(records))]
    root_labels = {
        root: f"group_{position:04d}"
        for position, root in enumerate(sorted(set(roots)))
    }
    return np.asarray([root_labels[root] for root in roots], dtype=object)


def make_svr_pipeline(cache_size_mb: int = 512) -> Pipeline:
    """Create the numeric RBF-SVR surrogate pipeline."""
    return Pipeline(
        [
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", cache_size=float(cache_size_mb))),
        ]
    )


@dataclass
class SurrogateTrainingResult:
    model: Pipeline
    search_results: pd.DataFrame
    cv_predictions: pd.DataFrame
    metrics: dict[str, float | int | str]
    selected_hyperparameters: dict[str, Any]


def _effective_group_folds(y: np.ndarray, groups: np.ndarray, requested: int) -> int:
    counts = [
        np.unique(groups[y == label]).size for label in sorted(np.unique(y))
    ]
    folds = min(int(requested), min(counts))
    if folds < 2:
        raise ValueError(
            "At least two independent groups per proliferation class are required."
        )
    return folds


def train_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 42,
    folds: int = 5,
    search_iterations: int = 24,
    n_jobs: int = 1,
) -> SurrogateTrainingResult:
    """Tune an RBF-SVR and report nested group-aware out-of-fold performance."""
    effective_folds = _effective_group_folds(y, groups, folds)
    outer_cv = StratifiedGroupKFold(
        n_splits=effective_folds, shuffle=True, random_state=seed
    )
    distributions = {
        "svr__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
        "svr__gamma": ["scale", "auto", 0.0001, 0.001, 0.01, 0.1],
        "svr__epsilon": [0.001, 0.01, 0.03, 0.05, 0.1, 0.2],
    }
    total_combinations = int(np.prod([len(values) for values in distributions.values()]))
    iterations = min(int(search_iterations), total_combinations)

    def make_search(
        train_y: np.ndarray, train_groups: np.ndarray, search_seed: int
    ) -> RandomizedSearchCV:
        inner_folds = _effective_group_folds(
            train_y, train_groups, max(2, effective_folds - 1)
        )
        inner_cv = StratifiedGroupKFold(
            n_splits=inner_folds, shuffle=True, random_state=search_seed
        )
        return RandomizedSearchCV(
            estimator=make_svr_pipeline(),
            param_distributions=distributions,
            n_iter=iterations,
            scoring="neg_mean_squared_error",
            cv=inner_cv,
            refit=True,
            random_state=search_seed,
            n_jobs=int(n_jobs),
            return_train_score=False,
            error_score="raise",
        )

    prediction = np.full(y.shape, np.nan, dtype=float)
    outer_fold_by_row = np.full(y.shape, -1, dtype=int)
    search_frames: list[pd.DataFrame] = []
    dummy = np.zeros((y.size, 1), dtype=float)
    for outer_fold, (train_indices, validation_indices) in enumerate(
        outer_cv.split(dummy, y, groups)
    ):
        outer_search = make_search(
            y[train_indices], groups[train_indices], seed + outer_fold + 1
        )
        outer_search.fit(
            X[train_indices],
            y[train_indices],
            groups=groups[train_indices],
        )
        prediction[validation_indices] = outer_search.predict(X[validation_indices])
        outer_fold_by_row[validation_indices] = outer_fold
        frame = pd.DataFrame(outer_search.cv_results_)
        frame.insert(0, "phase", "nested_outer")
        frame.insert(1, "outer_fold", outer_fold)
        search_frames.append(frame)
    if not np.isfinite(prediction).all() or np.any(outer_fold_by_row < 0):
        raise RuntimeError("Nested cross-validation did not predict every record.")

    final_search = make_search(y, groups, seed + 99991)
    final_search.fit(X, y, groups=groups)
    final_frame = pd.DataFrame(final_search.cv_results_)
    final_frame.insert(0, "phase", "final_training")
    final_frame.insert(1, "outer_fold", np.nan)
    search_frames.append(final_frame)

    threshold_prediction = (prediction >= 0.5).astype(int)
    metrics: dict[str, float | int | str] = {
        "n_records": int(y.size),
        "n_groups": int(np.unique(groups).size),
        "cv_folds": int(effective_folds),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(mean_squared_error(y, prediction) ** 0.5),
        "r2": float(r2_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, prediction)),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(y.astype(int), threshold_prediction)
        ),
        "final_search_best_cv_negative_mse": float(final_search.best_score_),
        "performance_estimation": "nested_stratified_group_cross_validation",
    }
    cv_predictions = pd.DataFrame(
        {
            "record_index": np.arange(y.size),
            "group_id": groups,
            "outer_fold": outer_fold_by_row,
            "proliferation_true": y,
            "proliferation_svr_prediction": prediction,
        }
    )
    return SurrogateTrainingResult(
        model=final_search.best_estimator_,
        search_results=pd.concat(search_frames, ignore_index=True),
        cv_predictions=cv_predictions,
        metrics=metrics,
        selected_hyperparameters={
            key.removeprefix("svr__"): value
            for key, value in final_search.best_params_.items()
        },
    )


@dataclass
class FormulationOptimizationResult:
    optimized_concentrations: np.ndarray
    original_prediction: float
    optimized_prediction: float
    original_objective: float
    optimized_objective: float
    outcome_loss: float
    anchor_loss: float
    sparsity_loss: float
    solver_success: bool
    solver_message: str
    solver_iterations: int
    restarts: int


def optimize_concentrations(
    model: Pipeline,
    feature_map: CandidateFeatureMap,
    *,
    desired_response: float = 1.0,
    outcome_weight: float = 5.0,
    anchor_weight: float = 1.0,
    sparsity_weight: float = 0.5,
    upper_multiplier: float = 4.0,
    max_iterations: int = 250,
    restarts: int = 4,
    seed: int = 42,
) -> FormulationOptimizationResult:
    """Optimize a fixed ingredient set in bounded log-concentration space."""
    if not 0.0 <= desired_response <= 1.0:
        raise ValueError("desired_response must be between 0 and 1.")
    if min(outcome_weight, anchor_weight, sparsity_weight) < 0:
        raise ValueError("Objective weights must be nonnegative.")
    if upper_multiplier <= 1:
        raise ValueError("upper_multiplier must exceed 1.")
    if max_iterations < 1 or restarts < 1:
        raise ValueError("max_iterations and restarts must be positive.")

    original = feature_map.original_concentrations
    original_z = np.log1p(original)
    upper_concentration = np.maximum(
        original * float(upper_multiplier), original + 1.0
    )
    upper_z = np.log1p(upper_concentration)
    bounds = list(zip(np.zeros_like(upper_z), upper_z, strict=True))

    def prediction(z: np.ndarray) -> float:
        row = feature_map.transform_log_concentrations(z).reshape(1, -1)
        return float(model.predict(row)[0])

    def terms(z: np.ndarray) -> tuple[float, float, float, float]:
        score = prediction(z)
        probability = float(np.clip(score, 1e-6, 1.0 - 1e-6))
        outcome = float(
            -desired_response * np.log(probability)
            - (1.0 - desired_response) * np.log1p(-probability)
        )
        anchor = float(np.mean((z - original_z) ** 2))
        sparsity = float(np.mean(z))
        total = (
            outcome_weight * outcome
            + anchor_weight * anchor
            + sparsity_weight * sparsity
        )
        return total, outcome, anchor, sparsity

    def objective(z: np.ndarray) -> float:
        return terms(z)[0]

    rng = np.random.default_rng(seed)
    starts = [original_z.copy()]
    for _ in range(restarts - 1):
        perturbation = rng.normal(loc=0.0, scale=0.08, size=original_z.size)
        starts.append(np.clip(original_z + perturbation, 0.0, upper_z))

    best: OptimizeResult | None = None
    for start in starts:
        result = minimize(
            objective,
            x0=start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(max_iterations), "ftol": 1e-10, "maxls": 40},
        )
        if best is None or float(result.fun) < float(best.fun):
            best = result
    if best is None:
        raise RuntimeError("No optimization result was produced.")

    optimized_z = np.asarray(best.x, dtype=float)
    original_total, _, _, _ = terms(original_z)
    optimized_total, outcome, anchor, sparsity = terms(optimized_z)
    return FormulationOptimizationResult(
        optimized_concentrations=np.expm1(optimized_z),
        original_prediction=prediction(original_z),
        optimized_prediction=prediction(optimized_z),
        original_objective=float(original_total),
        optimized_objective=float(optimized_total),
        outcome_loss=float(outcome),
        anchor_loss=float(anchor),
        sparsity_loss=float(sparsity),
        solver_success=bool(best.success),
        solver_message=str(best.message),
        solver_iterations=int(getattr(best, "nit", 0)),
        restarts=int(restarts),
    )


def find_base_record(
    records: Sequence[dict[str, Any]],
    *,
    record_index: int | None = None,
    source_contains: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Resolve one unambiguous base recipe."""
    if record_index is not None:
        if record_index < 0 or record_index >= len(records):
            raise IndexError("base record index is out of range.")
        return int(record_index), records[record_index]
    if not source_contains:
        raise ValueError("Specify either record_index or source_contains.")
    needle = _normalise_text(source_contains)
    matches = [
        (index, record)
        for index, record in enumerate(records)
        if needle in _normalise_text(record.get("source"))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one source match for {source_contains!r}; found {len(matches)}."
        )
    return matches[0]


def formulation_table(
    record: dict[str, Any], optimized_concentrations: np.ndarray
) -> pd.DataFrame:
    """Return ingredient-level original and optimized quantities."""
    components = record.get("components") or []
    optimized = np.asarray(optimized_concentrations, dtype=float)
    if optimized.shape != (len(components),):
        raise ValueError("Optimized concentration count does not match ingredients.")
    rows = []
    for index, (component, optimized_value) in enumerate(
        zip(components, optimized, strict=True)
    ):
        original_value = _concentration(component)
        rows.append(
            {
                "component_index": index,
                "component": component.get("component"),
                "component_source": component.get("component_source"),
                "unit": component.get("unit") or "mg/L",
                "original_concentration_mg_L": original_value,
                "optimized_concentration_mg_L": float(optimized_value),
                "absolute_change_mg_L": float(optimized_value - original_value),
                "relative_change": (
                    float((optimized_value - original_value) / original_value)
                    if original_value > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)
