"""Nested group-aware Random Forest tuning with invalid combinations removed."""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from .evaluate_prediction import regression_metrics
from .splitting import group_kfold
from .surrogate_models import random_forest_pipeline


@dataclass
class TuningResult:
    final_model: Pipeline
    best_parameters: dict[str, Any]
    cv_fold_results: pd.DataFrame
    cv_predictions: pd.DataFrame
    hyperparameter_results: pd.DataFrame
    fold_models: list[Pipeline]
    elapsed_seconds: float
    warnings: list[str]
    failed_runs: list[str]


def parameter_distributions(config: dict, quick: bool) -> list[dict[str, list[Any]]]:
    """Create valid bootstrap-specific RandomizedSearchCV spaces."""
    space = config["model"]["search_space"]
    estimators = (
        config["model"]["quick_n_estimators"]
        if quick
        else space["n_estimators"]
    )
    common = {
        "model__n_estimators": estimators,
        "model__max_depth": space["max_depth"],
        "model__min_samples_split": space["min_samples_split"],
        "model__min_samples_leaf": space["min_samples_leaf"],
        "model__max_features": space["max_features"],
        "model__criterion": space["criterion"],
    }
    return [
        {
            **common,
            "model__bootstrap": [True],
            "model__max_samples": space["max_samples"],
        },
        {
            **common,
            "model__bootstrap": [False],
            "model__max_samples": [None],
        },
    ]


def make_random_forest_search(
    cv: Any,
    *,
    config: dict,
    seed: int,
    quick: bool,
) -> RandomizedSearchCV:
    """Build the existing Random Forest pipeline and tuning protocol."""
    return RandomizedSearchCV(
        estimator=random_forest_pipeline(seed, int(config["model"]["n_jobs"])),
        param_distributions=parameter_distributions(config, quick),
        n_iter=int(config["model"]["search_iterations"]),
        scoring=str(config["model"]["primary_selection_metric"]),
        n_jobs=int(config["model"]["n_jobs"]),
        cv=cv,
        random_state=seed,
        refit=True,
        return_train_score=True,
        error_score=np.nan,
    )


def _search(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    config: dict,
    seed: int,
    quick: bool,
) -> RandomizedSearchCV:
    inner_cv = group_kfold(groups, int(config["model"]["inner_folds"]))
    search = make_random_forest_search(
        inner_cv,
        config=config,
        seed=seed,
        quick=quick,
    )
    search.fit(X, y, groups=groups)
    return search


def tune_nested_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    target: str,
    config: dict,
    seed: int,
    quick: bool,
) -> TuningResult:
    """Tune independently in every outer fold, then fit the final development model."""
    started = time.perf_counter()
    outer_cv = group_kfold(groups, int(config["model"]["outer_folds"]))
    fold_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    search_frames: list[pd.DataFrame] = []
    fold_models: list[Pipeline] = []
    captured_warnings: list[str] = []
    failed: list[str] = []
    reference_std = float(y.std(ddof=1))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fold, (train_index, validation_index) in enumerate(
            outer_cv.split(X, y, groups), start=1
        ):
            try:
                X_train, X_validation = X.iloc[train_index], X.iloc[validation_index]
                y_train, y_validation = y.iloc[train_index], y.iloc[validation_index]
                train_groups = groups.iloc[train_index]
                search = _search(
                    X_train,
                    y_train,
                    train_groups,
                    config,
                    seed + fold,
                    quick,
                )
                predictions = search.predict(X_validation)
                metrics = regression_metrics(
                    y_validation.to_numpy(), predictions, reference_std
                )
                fold_rows.append(
                    {
                        "target": target,
                        "outer_fold": fold,
                        "train_n": len(train_index),
                        "validation_n": len(validation_index),
                        "train_groups": train_groups.nunique(),
                        "validation_groups": groups.iloc[validation_index].nunique(),
                        "status": "success",
                        "best_parameters": json.dumps(search.best_params_, sort_keys=True),
                        **metrics,
                    }
                )
                for sid, actual, predicted in zip(
                    X_validation.index,
                    y_validation,
                    predictions,
                    strict=True,
                ):
                    prediction_rows.append(
                        {
                            "sample_id": sid,
                            "target": target,
                            "outer_fold": fold,
                            "actual": actual,
                            "predicted": predicted,
                        }
                    )
                results = pd.DataFrame(search.cv_results_)
                keep = [
                    column
                    for column in results
                    if column.startswith("param_")
                    or column
                    in {
                        "mean_test_score",
                        "std_test_score",
                        "rank_test_score",
                        "mean_train_score",
                        "mean_fit_time",
                        "std_fit_time",
                    }
                ]
                results = results[keep].copy()
                results.insert(0, "outer_fold", fold)
                results.insert(0, "target", target)
                results.insert(2, "search_stage", "nested_outer")
                search_frames.append(results)
                fold_models.append(search.best_estimator_)
            except Exception as exc:  # failures are recorded, never hidden
                failed.append(f"outer_fold_{fold}: {type(exc).__name__}: {exc}")
                fold_rows.append(
                    {
                        "target": target,
                        "outer_fold": fold,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        captured_warnings.extend(
            f"{warning.category.__name__}: {warning.message}" for warning in caught
        )

    if not fold_models:
        raise RuntimeError(f"All nested-CV folds failed: {failed}")

    final_search = _search(X, y, groups, config, seed, quick)
    final_results = pd.DataFrame(final_search.cv_results_)
    keep = [
        column
        for column in final_results
        if column.startswith("param_")
        or column
        in {
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
            "mean_train_score",
            "mean_fit_time",
            "std_fit_time",
        }
    ]
    final_results = final_results[keep].copy()
    final_results.insert(0, "outer_fold", 0)
    final_results.insert(0, "target", target)
    final_results.insert(2, "search_stage", "final_development")
    search_frames.append(final_results)
    return TuningResult(
        final_model=final_search.best_estimator_,
        best_parameters=final_search.best_params_,
        cv_fold_results=pd.DataFrame(fold_rows),
        cv_predictions=pd.DataFrame(prediction_rows),
        hyperparameter_results=pd.concat(search_frames, ignore_index=True),
        fold_models=fold_models,
        elapsed_seconds=time.perf_counter() - started,
        warnings=sorted(set(captured_warnings)),
        failed_runs=failed,
    )
