"""Generate paper-ready prose and configuration artifacts from executed results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import write_json


LIMITATIONS = [
    "Random Forest cannot extrapolate reliably beyond the training domain.",
    "Surrogate quality determines optimizer reliability, and optimization can exploit surrogate errors.",
    "Random Forest predictions are piecewise constant and can be discontinuous across the decision space.",
    "Tree-level dispersion is not a calibrated confidence interval.",
    "Independent target models would not directly model dependencies among multiple observed outcomes, and this dataset exposes only one observed outcome.",
    "Feature importance is associational and does not imply causality.",
    "Pareto-optimality is conditional on the fitted surrogate, empirical bounds, and encoded constraints.",
    "Computational optimization does not replace experimental validation.",
    "Sparse and imbalanced formulation regions can have lower predictive accuracy.",
    "Empirical interpolation bounds are not established physical limits.",
    "The MVRRAE and Random Forest have different inductive biases.",
    "MVRRAE can model latent ingredient relationships that an independent Random Forest may not capture.",
    "Random Forest is easier to inspect but unsuitable for generative extrapolation.",
    "Comparisons are valid only where objectives, constraints, units, and samples align.",
    "Results from this dataset may not generalize to other formulation systems.",
    "The observed proliferation target is binary, not a continuous experimental rate.",
    "Fifty negative formulations are synthetic poison records, creating possible construction bias.",
]


def _markdown_table(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame.empty:
        return "No applicable results were generated."
    shown = frame.head(max_rows).copy()
    columns = [str(column) for column in shown.columns]

    def clean(value: Any) -> str:
        if pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(clean(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def generate_paper_outputs(
    paper_dir: Path,
    metadata: dict[str, Any],
    config: dict[str, Any],
    target_summary: pd.DataFrame,
    cv_summary: pd.DataFrame,
    test_metrics: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    run_summary: pd.DataFrame,
    best_candidates: pd.DataFrame,
    robustness: pd.DataFrame,
    model_comparison: pd.DataFrame,
    comparison_validity: pd.DataFrame,
    statistical_comparison: pd.DataFrame,
) -> None:
    """Populate every required manuscript-support file from actual outputs."""
    paper_dir.mkdir(parents=True, exist_ok=True)
    split = metadata.get("split_counts", {})
    methods = f"""# Random Forest surrogate-assisted formulation optimization: Methods

The sole primary dataset was `{metadata['dataset_path']}` (SHA-256
`{metadata['dataset_sha256']}`). It contained {metadata['sample_count']} JSON
records; {metadata['modeling_sample_count']} records with at least one component
and an observed proliferation label were eligible. Ingredient identities were
pivoted to {metadata['raw_feature_count']} sparse concentration columns.
Product, cell-system flag, publication source, component vectors, MVRRAE
predictions, latent variables, and generated CSV outputs were excluded from
predictors.

The observed formulation-level `proliferation` field was the only supervised
outcome. It is a dimensionless binary label but was modeled continuously by
`RandomForestRegressor` to support surrogate-based inverse design. Missing
concentrations for present ingredients were retained as missing and median
imputed inside each training fold. Absent ingredients were encoded as zero.
Constant features were removed inside each fitted pipeline. Numeric
standardization was not applied to Random Forest.

The primary partition was a deterministic group-aware replacement split because
the recoverable MVRRAE `random_split` (seed 42) did not preserve publication
groups and had no validation partition. Samples sharing a source publication or
identical composition were kept together. Partition sizes were train={split.get('train')},
validation={split.get('validation')}, test={split.get('test')}; excluded={split.get('excluded')}.
The untouched test set was never used for preprocessing, tuning, or selection.

Random Forest hyperparameters were selected using randomized search with nested
group cross-validation ({metadata['cross_validation_strategy']}). The search
included tree count, depth, split and leaf minima, feature subsampling,
bootstrap, bootstrap sample fraction, and criterion, while disallowing
`max_samples` when bootstrap was false. Selection used
`{metadata['primary_selection_metric']}`. Mean and median dummy regressors and
Ridge were evaluated with the same raw features, partitions, and train-only
preprocessing.

For each target prediction, tree-level dispersion and 2.5th/97.5th tree
quantiles were reported as heuristic uncertainty, not calibrated confidence
intervals. The applicability domain used nearest-neighbor distance in robust
scaled log1p-concentration space fitted on development observations, with its
threshold fixed at the configured training-distance quantile.

The primary optimizer was NSGA-II (pymoo {metadata['environment']['packages'].get('pymoo')})
with population {config['optimization']['population_size']}, {config['optimization']['generations']}
generations, SBX crossover probability {config['optimization']['crossover_probability']}
and distribution index {config['optimization']['crossover_distribution_index']},
and polynomial mutation distribution index {config['optimization']['mutation_distribution_index']}.
There were {config['optimization']['replicates']} independent seeds per base
formulation. The three minimization objectives were absolute RF proliferation
target error to 1.0, mean log1p concentration burden, and mean squared log1p
deviation from the base recipe. This Pareto formulation exposes the trade-off
instead of selecting post-hoc scalar weights.

Component identities were fixed to each Kuo, Sharma, or Wu base recipe.
Concentrations were nonnegative and bounded by per-ingredient maxima observed in
the primary JSON. These are explicitly data-supported interpolation bounds, not
physical limits. No fixed-total, sum-to-one, or sum-to-100 constraint was found
in the MVRRAE source. Small numerical violations were deterministically repaired
and repair magnitude recorded. Candidate selection used equal-axis distance to
the within-base ideal point; per-objective and diverse alternatives were also
retained.

Robustness used ±{100 * config['robustness']['relative_perturbation_tolerance']:.3g}%
independent ingredient perturbations. This configurable tolerance is an
assumption because no manufacturing tolerance was documented. Statistical
testing used paired errors only for methods predicting the same RF test
observations; Pareto candidates were never treated as independent replicates.
"""
    (paper_dir / "methods_random_forest_optimizer.md").write_text(methods, encoding="utf-8")

    results = f"""# Random Forest surrogate-assisted formulation optimization: Results

## Dataset and target

{_markdown_table(target_summary)}

## Nested cross-validation

{_markdown_table(cv_summary)}

## Untouched test performance

{_markdown_table(test_metrics)}

## Required baseline comparison

{_markdown_table(baseline_comparison)}

## Optimization runs

{_markdown_table(run_summary)}

## Representative computational candidates

{_markdown_table(best_candidates[[c for c in best_candidates.columns if not c.startswith('ingredient::')]], 12)}

## Perturbation robustness

{_markdown_table(robustness)}

All improvements are surrogate-estimated. No optimized formulation in this
study has been experimentally validated.
"""
    (paper_dir / "results_random_forest_optimizer.md").write_text(results, encoding="utf-8")

    comparison = f"""# Comparison with MVRRAE

## Validity assessment

{_markdown_table(comparison_validity)}

## Descriptive optimization-output alignment

{_markdown_table(model_comparison)}

## Valid paired statistical tests

{_markdown_table(statistical_comparison)}

Direct surrogate-prediction comparison is not valid because no MVRRAE
proliferation predictions mapped to the same group-aware test observations were
found. Kuo/Sharma/Wu CSV outputs were inspected only after independent RF
optimization and were used descriptively, never as RF features or labels.
Equivalent repeated MVRRAE optimization runs were unavailable, so repeated-run
inferential testing was not manufactured. Neither method is claimed to be
universally superior.
"""
    (paper_dir / "comparison_with_mvrrae.md").write_text(comparison, encoding="utf-8")

    (paper_dir / "objective_definitions.md").write_text(
        """# Objective definitions

1. `proliferation_target_error`: minimize `abs(RF prediction - 1.0)`, dimensionless.
2. `concentration_burden`: minimize the mean log1p concentration in mg/L across quantified fixed-base ingredients.
3. `base_recipe_deviation`: minimize mean squared log1p-concentration deviation from the base recipe.

All three are retained as Pareto objectives; no outcome-dependent weights are selected.
""",
        encoding="utf-8",
    )
    (paper_dir / "constraint_definitions.md").write_text(
        """# Constraint definitions

- Ingredient identities and the component set are fixed to the selected base recipe.
- Quantified concentrations are continuous and nonnegative.
- Per-ingredient upper bounds are observed maxima from the primary JSON and are labeled interpolation bounds.
- No fixed-total, simplex, percentage, mutual-exclusion, or minimum-inclusion constraint was evidenced.
- Missing source concentrations are not invented; they remain unquantified and are flagged.
- Small floating-point violations are clipped deterministically; excessive repair is rejected.
""",
        encoding="utf-8",
    )
    write_json(metadata.get("selected_parameters", {}), paper_dir / "model_configuration.json")
    write_json(config["optimization"], paper_dir / "optimization_configuration.json")
    (paper_dir / "metric_definitions.md").write_text(
        """# Metric definitions

MAE, MSE, RMSE, median absolute error, R², explained variance, Pearson and
Spearman correlations are target-specific. NMAE and NRMSE divide error by the
development-target standard deviation. Bootstrap intervals are percentile 95%
intervals. Hypervolume uses the predeclared normalized reference point from the
configuration. Tree dispersion is heuristic uncertainty, not calibrated
coverage.
""",
        encoding="utf-8",
    )
    (paper_dir / "statistical_analysis.md").write_text(
        """# Statistical analysis

Paired test errors were compared using Wilcoxon signed-rank and paired
permutation tests, with standardized paired effect sizes and
Benjamini-Hochberg correction. Optimization candidates within a run were not
treated as independent replicates. No RF versus MVRRAE inferential test was conducted
because common prediction targets/test samples and equivalent repeated
optimization seeds were unavailable.
""",
        encoding="utf-8",
    )
    (paper_dir / "reproducibility_checklist.md").write_text(
        "\n".join(
            [
                "# Reproducibility checklist",
                "",
                "- [x] Primary dataset path and SHA-256 recorded.",
                "- [x] Source-code checksums recorded.",
                "- [x] Deterministic seeds recorded.",
                "- [x] Group-aware assignments saved.",
                "- [x] Train-only preprocessing used.",
                "- [x] Nested-CV folds and failures saved.",
                "- [x] Final model and selected parameters saved.",
                "- [x] Optimization settings, seeds, candidates, and convergence saved.",
                "- [x] Environment and warnings recorded.",
                "- [x] Computational candidates labeled as unvalidated.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (paper_dir / "limitations.md").write_text(
        "# Limitations\n\n" + "\n".join(f"- {item}" for item in LIMITATIONS) + "\n",
        encoding="utf-8",
    )
    (paper_dir / "figure_captions.md").write_text(
        """# Figure captions

1. Dataset outcome distribution and ingredient prevalence.
2. Data-supported ingredient concentration ranges.
3. Untouched-test parity for the proliferation surrogate.
4. Untouched-test residuals.
5. Nested group-CV error distribution.
6. Randomized hyperparameter-search performance.
7. Permutation importance; associations are not causal.
8. Two-dimensional Pareto projection.
9. Full three-objective Pareto representation.
10. NSGA-II target-error convergence.
11. Fixed-reference normalized hypervolume.
12. Constraint-violation rate.
13. Candidate applicability domain.
14. Tree-dispersion candidate uncertainty.
15. Surrogate-estimated improvement versus training distance.
16. Robustness under an explicitly assumed perturbation tolerance.
17. Shared-ingredient RF/MVRRAE composition comparison.
18. RF/MVRRAE log-change from a common original composition.
""",
        encoding="utf-8",
    )
    (paper_dir / "table_captions.md").write_text(
        """# Table captions

1. JSON schema and dataset quality audit.
2. Ingredient and outcome definitions with units and empirical ranges.
3. Leakage-safe split assignments.
4. Nested group-CV and untouched-test predictive performance.
5. Required dummy and Ridge baseline comparisons.
6. Random Forest feature importance.
7. Repeated NSGA-II run summaries and convergence.
8. Complete, feasible, and ranked Pareto candidates.
9. Representative computational candidate formulations.
10. Applicability, uncertainty, and perturbation robustness.
11. Descriptive MVRRAE alignment and valid paired statistical tests.
""",
        encoding="utf-8",
    )
