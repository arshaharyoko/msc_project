"""Publication-quality figures saved in both 300-DPI PNG and vector PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="paper")


def save_figure(fig: plt.Figure, directory: Path, name: str) -> None:
    """Save one figure in both required formats."""
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_dataset_and_features(
    y: pd.Series, feature_summary: pd.DataFrame, directory: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    counts = y.value_counts().sort_index()
    axes[0].bar([str(value) for value in counts.index], counts.values, color="#3B82F6")
    axes[0].set(xlabel="Observed proliferation label", ylabel="Formulations", title="Outcome distribution")
    top = feature_summary.nlargest(25, "records_present").sort_values("records_present")
    axes[1].barh(np.arange(len(top)), top["records_present"], color="#10B981")
    axes[1].set_yticks(np.arange(len(top)), [str(value)[:28] for value in top["ingredient_name"]])
    axes[1].set(xlabel="Records present", title="Most prevalent ingredients")
    save_figure(fig, directory, "dataset_objective_distributions")

    fig, axis = plt.subplots(figsize=(7, 4))
    ordered = feature_summary.nlargest(35, "maximum_observed").sort_values("maximum_observed")
    axis.barh(
        np.arange(len(ordered)),
        np.log10(ordered["maximum_observed"].clip(lower=1e-12)),
        color="#6366F1",
    )
    axis.set_yticks(np.arange(len(ordered)), [str(value)[:32] for value in ordered["ingredient_name"]])
    axis.set(xlabel="log10 maximum observed concentration (mg/L)", title="Ingredient interpolation ranges")
    save_figure(fig, directory, "ingredient_range_distributions")


def plot_prediction_diagnostics(
    predictions: pd.DataFrame,
    cv_folds: pd.DataFrame,
    hyperparameters: pd.DataFrame,
    importance: pd.DataFrame,
    directory: Path,
) -> None:
    actual = predictions["actual"]
    predicted = predictions["rf_prediction"]
    fig, axis = plt.subplots(figsize=(4.2, 4))
    axis.scatter(actual, predicted, alpha=0.75, color="#2563EB")
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axis.plot(limits, limits, "--", color="black", linewidth=1)
    axis.set(xlabel="Observed proliferation", ylabel="RF prediction", title="Untouched-test parity")
    save_figure(fig, directory, "parity_proliferation")

    fig, axis = plt.subplots(figsize=(4.8, 3.6))
    residual = predicted - actual
    axis.scatter(predicted, residual, alpha=0.75, color="#DC2626")
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set(xlabel="RF prediction", ylabel="Residual (predicted - observed)", title="Test residuals")
    save_figure(fig, directory, "residuals_proliferation")

    successful = cv_folds.loc[cv_folds["status"].eq("success")].copy()
    fig, axis = plt.subplots(figsize=(5, 3.5))
    if not successful.empty:
        axis.boxplot(
            [successful["mae"].dropna(), successful["rmse"].dropna()],
            tick_labels=["MAE", "RMSE"],
        )
        axis.scatter(
            np.repeat([1, 2], [len(successful), len(successful)]),
            pd.concat([successful["mae"], successful["rmse"]]),
            alpha=0.6,
        )
    axis.set(ylabel="Error", title="Nested group-CV performance")
    save_figure(fig, directory, "cross_validation_performance")

    fig, axis = plt.subplots(figsize=(6, 3.5))
    final = hyperparameters.loc[
        hyperparameters["search_stage"].eq("final_development")
    ].sort_values("rank_test_score")
    if not final.empty:
        axis.errorbar(
            np.arange(len(final)),
            -final["mean_test_score"],
            yerr=final["std_test_score"],
            fmt="o",
            color="#7C3AED",
        )
    axis.set(xlabel="Randomized-search candidate", ylabel="CV RMSE", title="Hyperparameter search")
    save_figure(fig, directory, "hyperparameter_search_summary")

    fig, axis = plt.subplots(figsize=(7, 4))
    top = importance.nlargest(25, "importance_mean").sort_values("importance_mean")
    axis.barh(
        np.arange(len(top)),
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#0F766E",
    )
    axis.set_yticks(np.arange(len(top)), [str(value)[:34] for value in top["feature"]])
    axis.set(xlabel="Permutation importance (decrease in R²)", title="Target-specific feature importance")
    save_figure(fig, directory, "permutation_importance_proliferation")


def plot_optimization(
    front: pd.DataFrame,
    convergence: pd.DataFrame,
    robustness: pd.DataFrame,
    mvrrae_detail: pd.DataFrame,
    directory: Path,
) -> None:
    feasible = front.loc[front["constraint_status"].eq("feasible")].copy()
    fig, axis = plt.subplots(figsize=(5, 4))
    for base, part in feasible.groupby("base_formulation"):
        axis.scatter(
            part["objective_concentration_burden"],
            part["objective_proliferation_target_error"],
            s=18,
            alpha=0.7,
            label=base,
        )
    axis.set(
        xlabel="Concentration burden (mean log1p mg/L)",
        ylabel="Proliferation target error",
        title="Pareto front (2-D projection)",
    )
    axis.legend()
    save_figure(fig, directory, "pareto_front_2d_projection")

    fig = plt.figure(figsize=(6, 5))
    axis = fig.add_subplot(111, projection="3d")
    for base, part in feasible.groupby("base_formulation"):
        axis.scatter(
            part["objective_proliferation_target_error"],
            part["objective_concentration_burden"],
            part["objective_base_recipe_deviation"],
            s=14,
            alpha=0.65,
            label=base,
        )
    axis.set(
        xlabel="Target error",
        ylabel="Burden",
        zlabel="Base deviation",
        title="Three-objective Pareto front",
    )
    axis.legend()
    save_figure(fig, directory, "pareto_front_3d")

    fig, axis = plt.subplots(figsize=(6, 3.8))
    for (base, seed), part in convergence.groupby(
        ["base_formulation", "optimization_seed"]
    ):
        axis.plot(part["generation"], part["best_target_error"], alpha=0.55, label=f"{base}-{seed}")
    axis.set(xlabel="Generation", ylabel="Best target error", title="NSGA-II convergence")
    if convergence["optimization_seed"].nunique() <= 4:
        axis.legend(fontsize=6)
    save_figure(fig, directory, "optimization_convergence")

    fig, axis = plt.subplots(figsize=(6, 3.8))
    for (base, seed), part in convergence.groupby(
        ["base_formulation", "optimization_seed"]
    ):
        axis.plot(part["generation"], part["hypervolume_normalized"], alpha=0.6)
    axis.set(xlabel="Generation", ylabel="Normalized hypervolume", title="Fixed-reference hypervolume")
    save_figure(fig, directory, "hypervolume_vs_generation")

    fig, axis = plt.subplots(figsize=(6, 3.8))
    for (base, seed), part in convergence.groupby(
        ["base_formulation", "optimization_seed"]
    ):
        axis.plot(part["generation"], part["constraint_violation_rate"], alpha=0.6)
    axis.set(xlabel="Generation", ylabel="Violation rate", title="Constraint violations")
    save_figure(fig, directory, "constraint_violation_rate_vs_generation")

    fig, axis = plt.subplots(figsize=(5, 3.8))
    axis.scatter(
        feasible["nearest_training_distance"],
        feasible["applicability_score"],
        c=feasible["extrapolation_flag"].astype(int),
        cmap="coolwarm",
        alpha=0.65,
    )
    axis.set(xlabel="Nearest-training distance", ylabel="Applicability score", title="Applicability domain")
    save_figure(fig, directory, "applicability_domain")

    fig, axis = plt.subplots(figsize=(5, 3.8))
    axis.scatter(
        feasible["objective_proliferation_target_error"],
        feasible["prediction_standard_deviation_across_trees"],
        c=feasible["nearest_training_distance"],
        cmap="viridis",
        alpha=0.65,
    )
    axis.set(xlabel="Target error", ylabel="Tree prediction SD", title="Candidate uncertainty")
    save_figure(fig, directory, "candidate_uncertainty")

    fig, axis = plt.subplots(figsize=(5, 3.8))
    axis.scatter(
        feasible["nearest_training_distance"],
        feasible["predicted_improvement_over_nearest_observation"],
        alpha=0.65,
        color="#EA580C",
    )
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set(xlabel="Nearest-training distance", ylabel="Surrogate-estimated improvement", title="Improvement vs distance")
    save_figure(fig, directory, "predicted_improvement_vs_training_distance")

    fig, axis = plt.subplots(figsize=(6, 3.8))
    if not robustness.empty:
        axis.errorbar(
            np.arange(len(robustness)),
            robustness["robustness_mean"],
            yerr=robustness["robustness_standard_deviation"],
            fmt="o",
            color="#0891B2",
        )
        axis.set_xticks(np.arange(len(robustness)), robustness["candidate_id"], rotation=75, ha="right")
    axis.set(ylabel="Perturbed RF proliferation prediction", title="Robustness under assumed tolerance")
    save_figure(fig, directory, "robustness_under_perturbation")

    fig, axis = plt.subplots(figsize=(7, 4))
    if not mvrrae_detail.empty:
        sample = mvrrae_detail.loc[mvrrae_detail["base_formulation"].eq("Wu")].copy()
        sample["difference"] = (
            sample["rf_candidate_concentration_mg_L"]
            - sample["mvrrae_optimized_concentration_mg_L"]
        ).abs()
        sample = sample.nlargest(20, "difference").sort_values("difference")
        positions = np.arange(len(sample))
        axis.barh(
            positions - 0.18,
            np.log1p(sample["rf_candidate_concentration_mg_L"]),
            height=0.35,
            label="RF candidate",
        )
        axis.barh(
            positions + 0.18,
            np.log1p(sample["mvrrae_optimized_concentration_mg_L"]),
            height=0.35,
            label="MVRRAE output",
        )
        axis.set_yticks(positions, [str(value)[:28] for value in sample["identifier"]])
        axis.legend()
    axis.set(xlabel="log1p concentration (mg/L)", title="Ingredient composition comparison")
    save_figure(fig, directory, "ingredient_composition_comparison")

    fig, axis = plt.subplots(figsize=(5.5, 3.8))
    if not mvrrae_detail.empty:
        melted = mvrrae_detail.melt(
            id_vars=["base_formulation"],
            value_vars=["rf_log10_change_from_original", "mvrrae_log10_change_from_original"],
            var_name="method",
            value_name="normalized_change",
        )
        sns.boxplot(data=melted, x="base_formulation", y="normalized_change", hue="method", ax=axis)
    axis.set(ylabel="log10 change from common original", title="RF vs MVRRAE normalized change")
    save_figure(fig, directory, "rf_vs_mvrrae_normalized_objective")
