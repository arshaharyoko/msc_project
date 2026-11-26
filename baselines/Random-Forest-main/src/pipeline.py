"""End-to-end inspection, training, optimization, evaluation, and comparison."""

from __future__ import annotations

import json
import logging
import shutil
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance

from .compare_mvrrae import compare_optimization_outputs
from .data_loader import FormulationData, load_formulation_data
from .evaluate_optimization import enrich_candidates, robustness_analysis
from .evaluate_prediction import bootstrap_metric_intervals, regression_metrics
from .hyperparameter_tuning import TuningResult, tune_nested_random_forest
from .optimizer import (
    NORMALIZED_COLUMNS,
    OBJECTIVE_COLUMNS,
    OptimizationOutputs,
    optimize_base_recipe,
)
from .paper_outputs import generate_paper_outputs
from .pareto import select_representatives
from .plots import (
    plot_dataset_and_features,
    plot_optimization,
    plot_prediction_diagnostics,
)
from .preprocessing import transformed_feature_names
from .project_inspector import inspect_mvrrae_project
from .schema_inspector import inspect_dataset
from .splitting import SplitData, assert_no_group_leakage, make_splits
from .statistical_tests import paired_model_tests
from .surrogate_models import baseline_pipelines
from .task_definition import load_config
from .uncertainty import ApplicabilityDomain, prediction_uncertainty
from .utils import (
    ensure_result_dirs,
    environment_metadata,
    git_commit,
    project_root,
    set_global_seed,
    sha256_file,
    slugify,
    utc_timestamp,
    write_csv,
    write_json,
)


LOGGER = logging.getLogger("rf_ingredient_optimizer.pipeline")
Stage = Literal["all", "inspect", "train", "optimize", "evaluate", "compare"]


@dataclass
class TrainedArtifacts:
    model: Any
    fold_models: list[Any]
    split: SplitData
    domain: ApplicabilityDomain
    test_predictions: pd.DataFrame
    test_metrics: pd.DataFrame
    baseline_comparison: pd.DataFrame
    cv_summary: pd.DataFrame
    importance: pd.DataFrame
    tuning: TuningResult | None
    training_seconds: float
    prediction_seconds: float
    warnings: list[str]
    failures: list[str]


def _base_values(data: FormulationData, marker: str) -> tuple[str, pd.Series]:
    metadata = data.metadata.set_index("sample_id")
    matches = metadata[
        metadata["dataset_source"].fillna("").str.contains(marker, regex=False)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one base matching {marker!r}; found {len(matches)}")
    sid = str(matches.index[0])
    components = data.raw_components.loc[
        data.raw_components["sample_id"].eq(sid)
    ]
    values: dict[str, float] = {}
    for name, part in components.groupby("ingredient_name", sort=False):
        finite = part["concentration"].dropna()
        values[str(name)] = float(finite.sum()) if len(finite) else np.nan
    return sid, pd.Series(values, dtype=float)


def _cv_summary(frame: pd.DataFrame) -> pd.DataFrame:
    successful = frame.loc[frame["status"].eq("success")]
    rows = []
    metrics = [
        "mae",
        "rmse",
        "mse",
        "median_absolute_error",
        "r2",
        "explained_variance",
        "pearson",
        "spearman",
        "nmae",
        "nrmse",
    ]
    for metric in metrics:
        values = pd.to_numeric(successful[metric], errors="coerce").dropna()
        rows.append(
            {
                "target": "proliferation",
                "metric": metric,
                "mean": values.mean(),
                "standard_deviation": values.std(ddof=1),
                "median": values.median(),
                "iqr": values.quantile(0.75) - values.quantile(0.25),
                "successful_folds": len(values),
                "failed_folds": int((frame["status"] == "failed").sum()),
            }
        )
    return pd.DataFrame(rows)


def _fit_or_load(
    data: FormulationData,
    split: SplitData,
    config: dict[str, Any],
    paths: dict[str, Path],
    seed: int,
    quick: bool,
    train: bool,
) -> TrainedArtifacts:
    target = str(config["project"]["target"])
    assignments = split.assignments.set_index("sample_id")
    development_ids = split.development_ids
    test_ids = split.test_ids
    X_dev = data.X.loc[development_ids]
    y_dev = data.y.loc[development_ids, target]
    groups = assignments.loc[development_ids, "group_id"]
    X_test = data.X.loc[test_ids]
    y_test = data.y.loc[test_ids, target]
    model_path = paths["models"] / f"random_forest_{slugify(target)}.joblib"
    tuning: TuningResult | None = None
    training_seconds = 0.0
    warnings_found: list[str] = []
    failures: list[str] = []

    if train:
        tuning = tune_nested_random_forest(
            X_dev, y_dev, groups, target, config, seed, quick
        )
        model = tuning.final_model
        joblib.dump(model, model_path)
        write_csv(tuning.cv_fold_results, paths["tables"] / "cv_fold_results.csv")
        write_csv(tuning.cv_predictions, paths["tables"] / "cv_predictions.csv")
        write_csv(
            tuning.hyperparameter_results,
            paths["tables"] / "hyperparameter_results.csv",
        )
        cv_summary = _cv_summary(tuning.cv_fold_results)
        write_csv(cv_summary, paths["tables"] / "cv_summary.csv")
        training_seconds = tuning.elapsed_seconds
        warnings_found.extend(tuning.warnings)
        failures.extend(tuning.failed_runs)
        best_parameters = pd.DataFrame(
            [
                {
                    "target": target,
                    "best_parameters": json.dumps(
                        tuning.best_parameters, sort_keys=True
                    ),
                }
            ]
        )
        write_csv(best_parameters, paths["tables"] / "selected_hyperparameters.csv")
    else:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No fitted surrogate found for requested stage: {model_path}"
            )
        model = joblib.load(model_path)
        tuning = None
        cv_path = paths["tables"] / "cv_summary.csv"
        cv_summary = pd.read_csv(cv_path) if cv_path.is_file() else pd.DataFrame()

    prediction_started = time.perf_counter()
    rf_prediction = np.asarray(model.predict(X_test), dtype=float)
    baselines = baseline_pipelines(seed)
    prediction_data: dict[str, Any] = {
        "sample_id": test_ids,
        "target": target,
        "actual": y_test.to_numpy(),
        "rf_prediction": rf_prediction,
    }
    for name, baseline in baselines.items():
        baseline.fit(X_dev, y_dev)
        prediction_data[f"{name}_prediction"] = baseline.predict(X_test)
    test_predictions = pd.DataFrame(prediction_data)
    uncertainty = prediction_uncertainty(
        model,
        X_test,
        float(config["uncertainty"]["tree_interval_lower_quantile"]),
        float(config["uncertainty"]["tree_interval_upper_quantile"]),
    ).reset_index(drop=True)
    test_predictions = pd.concat([test_predictions, uncertainty], axis=1)
    prediction_seconds = time.perf_counter() - prediction_started

    reference_std = float(y_dev.std(ddof=1))
    model_columns = {
        "random_forest": "rf_prediction",
        "dummy_mean": "dummy_mean_prediction",
        "dummy_median": "dummy_median_prediction",
        "ridge": "ridge_prediction",
    }
    metric_rows = []
    ci_parts = []
    for name, column in model_columns.items():
        metrics = regression_metrics(
            y_test.to_numpy(),
            test_predictions[column].to_numpy(),
            reference_std,
        )
        metric_rows.append({"target": target, "model": name, **metrics})
        intervals = bootstrap_metric_intervals(
            y_test.to_numpy(),
            test_predictions[column].to_numpy(),
            reference_std,
            int(config["model"]["bootstrap_repetitions"]),
            seed,
        )
        intervals.insert(0, "model", name)
        intervals.insert(0, "target", target)
        ci_parts.append(intervals)
    test_metrics = pd.DataFrame(metric_rows)
    write_csv(test_predictions, paths["tables"] / "test_predictions.csv")
    write_csv(test_metrics, paths["tables"] / "test_metrics.csv")
    write_csv(
        pd.concat(ci_parts, ignore_index=True),
        paths["tables"] / "test_metrics_with_ci.csv",
    )
    rf_metrics = test_metrics.loc[test_metrics["model"].eq("random_forest")].iloc[0]
    baseline_comparison = test_metrics.copy()
    baseline_comparison["rmse_difference_vs_rf"] = (
        baseline_comparison["rmse"] - rf_metrics["rmse"]
    )
    baseline_comparison["rf_outperforms_model_on_rmse"] = (
        rf_metrics["rmse"] < baseline_comparison["rmse"]
    )
    baseline_comparison["surrogate_trust_flag"] = np.where(
        rf_metrics["rmse"]
        < test_metrics.loc[test_metrics["model"].eq("dummy_mean"), "rmse"].iloc[0],
        "RF beats mean dummy on untouched-test RMSE",
        "weak: RF does not beat mean dummy on untouched-test RMSE",
    )
    write_csv(baseline_comparison, paths["tables"] / "baseline_comparison.csv")

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="r2",
        n_repeats=int(config["model"]["permutation_repetitions"]),
        random_state=seed,
        n_jobs=int(config["model"]["n_jobs"]),
    )
    importance = pd.DataFrame(
        {
            "target": target,
            "feature": data.X.columns,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
            "importance_method": "permutation on untouched test; not causal",
        }
    ).sort_values("importance_mean", ascending=False)
    write_csv(importance, paths["tables"] / "permutation_importance.csv")
    write_csv(
        importance,
        paths["tables"] / f"permutation_importance_{slugify(target)}.csv",
    )
    retained = transformed_feature_names(
        model.named_steps["preprocessor"], list(data.X.columns)
    )
    impurity = pd.DataFrame(
        {
            "target": target,
            "feature": retained,
            "importance": model.named_steps["model"].feature_importances_,
            "importance_method": "supplementary impurity importance; potentially biased",
        }
    ).sort_values("importance", ascending=False)
    write_csv(
        impurity,
        paths["tables"] / f"impurity_importance_{slugify(target)}.csv",
    )

    tests = paired_model_tests(test_predictions, seed=seed)
    write_csv(tests, paths["tables"] / "statistical_comparison.csv")
    domain = ApplicabilityDomain.fit(
        X_dev, float(config["optimization"]["applicability_quantile"])
    )
    test_domain = domain.assess(X_test).reset_index().rename(
        columns={"index": "sample_id"}
    )
    test_domain.insert(0, "record_type", "test_observation")
    write_csv(test_domain, paths["tables"] / "applicability_domain.csv")
    return TrainedArtifacts(
        model=model,
        fold_models=tuning.fold_models if tuning else [],
        split=split,
        domain=domain,
        test_predictions=test_predictions,
        test_metrics=test_metrics,
        baseline_comparison=baseline_comparison,
        cv_summary=cv_summary,
        importance=importance,
        tuning=tuning,
        training_seconds=training_seconds,
        prediction_seconds=prediction_seconds,
        warnings=warnings_found,
        failures=failures,
    )


def _optimize(
    data: FormulationData,
    artifacts: TrainedArtifacts,
    config: dict[str, Any],
    paths: dict[str, Path],
    mvrrae_project: Path,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], float, list[str]]:
    feature_summary = pd.read_csv(paths["tables"] / "feature_summary.csv")
    candidates_parts = []
    run_parts = []
    convergence_parts = []
    failures = []
    base_values_by_name: dict[str, pd.Series] = {}
    optimization_seconds = 0.0
    for base_name, marker in config["optimization"]["base_formulations"].items():
        sid, values = _base_values(data, marker)
        base_values_by_name[base_name] = values
        outputs: OptimizationOutputs = optimize_base_recipe(
            base_name,
            sid,
            values,
            feature_summary,
            artifacts.model,
            list(data.X.columns),
            artifacts.domain,
            config,
        )
        candidates_parts.append(outputs.candidates)
        run_parts.append(outputs.run_summary)
        convergence_parts.append(outputs.convergence)
        optimization_seconds += outputs.elapsed_seconds
        failures.extend(outputs.failures)
    candidates = pd.concat(candidates_parts, ignore_index=True)
    run_summary = pd.concat(run_parts, ignore_index=True)
    convergence = pd.concat(convergence_parts, ignore_index=True)
    enriched, applicability = enrich_candidates(
        candidates,
        artifacts.model,
        artifacts.fold_models,
        artifacts.domain,
        data.X.loc[artifacts.split.development_ids],
        data.y.loc[artifacts.split.development_ids, "proliferation"],
        config["uncertainty"],
    )
    enriched["objective_directions"] = json.dumps(
        {column: "minimize" for column in OBJECTIVE_COLUMNS}, sort_keys=True
    )
    enriched["selection_method"] = "unselected Pareto candidate"
    enriched["pareto_rank"] = pd.to_numeric(enriched["pareto_rank"], downcast="integer")
    enriched["applicability_constraint_status"] = np.where(
        enriched["extrapolation_flag"],
        "outside_trusted_domain",
        "within_trusted_domain",
    )
    if bool(config["optimization"]["enforce_applicability_as_hard_constraint"]):
        enriched.loc[
            enriched["extrapolation_flag"].astype(bool), "constraint_status"
        ] = "infeasible_applicability_domain"
    feasible = enriched.loc[
        enriched["constraint_status"].eq("feasible")
        & ~enriched["excessive_repair"].astype(bool)
    ].copy()
    front = feasible.loc[feasible["pareto_rank"].eq(0)].copy()
    if front.empty:
        raise RuntimeError("NSGA-II produced no numerically feasible Pareto candidates")
    best, per_objective, diverse = select_representatives(
        front, NORMALIZED_COLUMNS, OBJECTIVE_COLUMNS
    )
    selected_for_robustness = pd.concat([best, diverse], ignore_index=True).drop_duplicates(
        "candidate_id"
    )
    robustness = robustness_analysis(
        selected_for_robustness,
        base_values_by_name,
        feature_summary,
        artifacts.model,
        list(data.X.columns),
        float(config["robustness"]["relative_perturbation_tolerance"]),
        str(config["robustness"]["tolerance_basis"]),
        int(config["robustness"]["perturbations_per_candidate"]),
        float(config["optimization"]["max_repair_fraction"]),
        seed,
    )
    write_csv(enriched, paths["optimized"] / "pareto_front_all.csv")
    write_csv(feasible, paths["optimized"] / "pareto_front_feasible.csv")
    write_csv(
        enriched.sort_values(["base_formulation", "pareto_rank", "crowding_distance"], ascending=[True, True, False]),
        paths["optimized"] / "pareto_front_ranked.csv",
    )
    write_csv(best, paths["optimized"] / "best_compromise_candidate.csv")
    write_csv(per_objective, paths["optimized"] / "best_candidate_per_objective.csv")
    write_csv(diverse, paths["optimized"] / "diverse_representative_candidates.csv")
    write_csv(robustness, paths["optimized"] / "robustness_analysis.csv")
    write_csv(run_summary, paths["tables"] / "optimization_run_summary.csv")
    write_csv(convergence, paths["tables"] / "optimization_convergence.csv")
    existing_ad = pd.read_csv(paths["tables"] / "applicability_domain.csv")
    candidate_ad = applicability.copy()
    candidate_ad.insert(0, "record_type", "optimized_candidate")
    write_csv(
        pd.concat([existing_ad, candidate_ad], ignore_index=True, sort=False),
        paths["tables"] / "applicability_domain.csv",
    )
    model_comparison, mvrrae_detail, comparison_validity = compare_optimization_outputs(
        mvrrae_project, best
    )
    write_csv(model_comparison, paths["tables"] / "model_comparison.csv")
    write_csv(mvrrae_detail, paths["tables"] / "mvrrae_candidate_comparison.csv")
    write_csv(comparison_validity, paths["tables"] / "comparison_validity.csv")
    return (
        {
            "candidates": enriched,
            "feasible": feasible,
            "front": front,
            "best": best,
            "per_objective": per_objective,
            "diverse": diverse,
            "robustness": robustness,
            "run_summary": run_summary,
            "convergence": convergence,
            "model_comparison": model_comparison,
            "mvrrae_detail": mvrrae_detail,
            "comparison_validity": comparison_validity,
        },
        optimization_seconds,
        failures,
    )


def _read_optimization_outputs(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    mapping = {
        "candidates": paths["optimized"] / "pareto_front_all.csv",
        "feasible": paths["optimized"] / "pareto_front_feasible.csv",
        "front": paths["optimized"] / "pareto_front_feasible.csv",
        "best": paths["optimized"] / "best_compromise_candidate.csv",
        "per_objective": paths["optimized"] / "best_candidate_per_objective.csv",
        "diverse": paths["optimized"] / "diverse_representative_candidates.csv",
        "robustness": paths["optimized"] / "robustness_analysis.csv",
        "run_summary": paths["tables"] / "optimization_run_summary.csv",
        "convergence": paths["tables"] / "optimization_convergence.csv",
        "model_comparison": paths["tables"] / "model_comparison.csv",
        "mvrrae_detail": paths["tables"] / "mvrrae_candidate_comparison.csv",
        "comparison_validity": paths["tables"] / "comparison_validity.csv",
    }
    return {
        name: pd.read_csv(path) if path.is_file() else pd.DataFrame()
        for name, path in mapping.items()
    }


def _snapshot(paths: dict[str, Path], run_id: str, config_path: Path) -> Path:
    destination = paths["runs"] / run_id
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("tables", "models", "optimized", "figures", "logs"):
        source = paths[name]
        if source.exists():
            shutil.copytree(source, destination / name)
    shutil.copytree(paths["paper"], destination / "paper_outputs")
    shutil.copy2(paths["results"] / "run_metadata.json", destination / "run_metadata.json")
    shutil.copy2(config_path, destination / "config.yaml")
    return destination


def run_pipeline(
    data_path: Path,
    mvrrae_project: Path,
    config_path: Path,
    seed: int,
    mode: Literal["quick", "full"],
    stage: Stage = "all",
) -> dict[str, Any]:
    """Execute the requested pipeline stage and return final metadata."""
    root = project_root()
    paths = ensure_result_dirs(root)
    config = load_config(config_path, mode, seed)
    set_global_seed(seed)
    run_id = utc_timestamp().replace(":", "").replace("+", "_")
    tracemalloc.start()
    started = time.perf_counter()
    LOGGER.info("Starting %s/%s run %s", mode, stage, run_id)

    inspect_mvrrae_project(mvrrae_project, paths["tables"])
    task = inspect_dataset(data_path, paths["tables"])
    data = load_formulation_data(data_path)
    split = make_splits(data, config, seed)
    assert_no_group_leakage(split.assignments)
    write_csv(split.assignments, paths["tables"] / "split_assignments.csv")
    (paths["results"] / "config_snapshot.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if stage == "inspect":
        return {"run_id": run_id, "task": task, "stage": stage}

    train_model = stage in {"all", "train"}
    artifacts = _fit_or_load(
        data, split, config, paths, seed, mode == "quick", train=train_model
    )
    plot_dataset_and_features(
        data.y.loc[split.development_ids, "proliferation"],
        pd.read_csv(paths["tables"] / "feature_summary.csv"),
        paths["figures"],
    )
    hyperparameters = (
        artifacts.tuning.hyperparameter_results
        if artifacts.tuning
        else pd.read_csv(paths["tables"] / "hyperparameter_results.csv")
    )
    cv_folds = (
        artifacts.tuning.cv_fold_results
        if artifacts.tuning
        else pd.read_csv(paths["tables"] / "cv_fold_results.csv")
    )
    plot_prediction_diagnostics(
        artifacts.test_predictions,
        cv_folds,
        hyperparameters,
        artifacts.importance,
        paths["figures"],
    )
    if stage in {"train", "evaluate"}:
        return {
            "run_id": run_id,
            "task": task,
            "stage": stage,
            "test_metrics": artifacts.test_metrics.to_dict(orient="records"),
        }

    optimization_seconds = 0.0
    optimization_failures: list[str] = []
    if stage in {"all", "optimize"}:
        optimization, optimization_seconds, optimization_failures = _optimize(
            data, artifacts, config, paths, mvrrae_project, seed
        )
    else:
        optimization = _read_optimization_outputs(paths)

    if stage == "compare":
        model_comparison, detail, validity = compare_optimization_outputs(
            mvrrae_project, optimization["best"]
        )
        write_csv(model_comparison, paths["tables"] / "model_comparison.csv")
        write_csv(detail, paths["tables"] / "mvrrae_candidate_comparison.csv")
        write_csv(validity, paths["tables"] / "comparison_validity.csv")
        optimization["model_comparison"] = model_comparison
        optimization["mvrrae_detail"] = detail
        optimization["comparison_validity"] = validity

    plot_optimization(
        optimization["candidates"],
        optimization["convergence"],
        optimization["robustness"],
        optimization["mvrrae_detail"],
        paths["figures"],
    )
    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    selected_parameters = (
        {"proliferation": artifacts.tuning.best_parameters}
        if artifacts.tuning
        else {
            "proliferation": artifacts.model.named_steps["model"].get_params()
        }
    )
    split_counts = split.assignments["split"].value_counts().to_dict()
    transformed_count = len(
        transformed_feature_names(
            artifacts.model.named_steps["preprocessor"], list(data.X.columns)
        )
    )
    run_summary = optimization["run_summary"]
    candidates = optimization["candidates"]
    best = optimization["best"]
    metadata = {
        "run_id": run_id,
        "execution_timestamp": utc_timestamp(),
        "mode": mode,
        "stage": stage,
        "scientific_task": task["scientific_task"],
        "dataset_path": str(data_path),
        "dataset_sha256": sha256_file(data_path),
        "mvrrae_project_path": str(mvrrae_project),
        "rf_project_path": str(root),
        "sample_count": len(data.records),
        "modeling_sample_count": len(split.train_ids)
        + len(split.validation_ids)
        + len(split.test_ids),
        "raw_feature_count": data.X.shape[1],
        "transformed_feature_count": transformed_count,
        "ingredient_variables": list(data.X.columns),
        "objective_variables": ["proliferation"],
        "objective_directions": {
            "proliferation_target_error": "minimize",
            "concentration_burden": "minimize",
            "base_recipe_deviation": "minimize",
        },
        "target_units": {"proliferation": "dimensionless binary label"},
        "ingredient_bounds": "per-ingredient 0 to observed maximum; interpolation only",
        "hard_constraints": task["hard_constraints"],
        "split_strategy": config["split"]["strategy"],
        "split_counts": split_counts,
        "group_identifier": "publication source and identical-composition connected groups",
        "cross_validation_strategy": (
            f"nested GroupKFold outer={config['model']['outer_folds']}, "
            f"inner={config['model']['inner_folds']}"
        ),
        "hyperparameter_search_method": "RandomizedSearchCV",
        "primary_selection_metric": config["model"]["primary_selection_metric"],
        "search_space": config["model"]["search_space"],
        "selected_parameters": selected_parameters,
        "number_of_trees": int(
            artifacts.model.named_steps["model"].n_estimators
        ),
        "optimization_algorithm": "pymoo NSGA-II",
        "optimization_settings": config["optimization"],
        "optimization_seeds": config["optimization"]["seeds"],
        "optimization_repeated_runs": int(len(run_summary)),
        "generated_candidate_evaluations": int(
            pd.to_numeric(run_summary.get("generated_candidates"), errors="coerce")
            .fillna(0)
            .sum()
        ),
        "reported_candidate_count": int(len(candidates)),
        "feasible_candidate_count": int(
            candidates["constraint_status"].eq("feasible").sum()
        ),
        "pareto_front_size": int(
            (
                candidates["constraint_status"].eq("feasible")
                & candidates["pareto_rank"].eq(0)
            ).sum()
        ),
        "best_compromise_candidate_ids": list(best["candidate_id"]),
        "training_time_seconds": artifacts.training_seconds,
        "prediction_time_seconds": artifacts.prediction_seconds,
        "optimization_time_seconds": optimization_seconds,
        "total_time_seconds": time.perf_counter() - started,
        "peak_traced_python_memory_bytes": peak_bytes,
        "warnings": artifacts.warnings,
        "failed_runs": artifacts.failures + optimization_failures,
        "weak_surrogate_targets": artifacts.baseline_comparison.loc[
            artifacts.baseline_comparison["surrogate_trust_flag"].str.startswith("weak"),
            "target",
        ].unique().tolist(),
        "mvrrae_comparison_status": optimization[
            "comparison_validity"
        ].to_dict(orient="records"),
        "statistical_test_status": (
            "RF versus common-test baselines performed; RF versus MVRRAE not valid"
        ),
        "git_commits": {
            "rf_project": git_commit(root),
            "mvrrae_project": git_commit(mvrrae_project),
        },
        "environment": environment_metadata(),
    }
    write_json(metadata, paths["results"] / "run_metadata.json")
    statistical = pd.read_csv(paths["tables"] / "statistical_comparison.csv")
    generate_paper_outputs(
        paths["paper"],
        metadata,
        config,
        pd.read_csv(paths["tables"] / "target_summary.csv"),
        artifacts.cv_summary,
        artifacts.test_metrics,
        artifacts.baseline_comparison,
        optimization["run_summary"],
        optimization["best"],
        optimization["robustness"],
        optimization["model_comparison"],
        optimization["comparison_validity"],
        statistical,
    )
    snapshot = _snapshot(paths, run_id, config_path)
    metadata["snapshot_path"] = str(snapshot)
    write_json(metadata, paths["results"] / "run_metadata.json")
    LOGGER.info("Completed run %s; snapshot=%s", run_id, snapshot)
    return metadata
