# Random Forest surrogate-assisted formulation optimization: Methods

The sole primary dataset was `D:\msc\msc-project\database_preprocessed.json` (SHA-256
`5ea4db293aee4e6f2d95c5f7b998d4ccc67c16e5ba20d980dfbf953fc4942326`). It contained 165 JSON
records; 157 records with at least one component
and an observed proliferation label were eligible. Ingredient identities were
pivoted to 181 sparse concentration columns.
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
identical composition were kept together. Partition sizes were train=103,
validation=22, test=32; excluded=8.
The untouched test set was never used for preprocessing, tuning, or selection.

Random Forest hyperparameters were selected using randomized search with nested
group cross-validation (nested GroupKFold outer=5, inner=5). The search
included tree count, depth, split and leaf minima, feature subsampling,
bootstrap, bootstrap sample fraction, and criterion, while disallowing
`max_samples` when bootstrap was false. Selection used
`neg_root_mean_squared_error`. Mean and median dummy regressors and
Ridge were evaluated with the same raw features, partitions, and train-only
preprocessing.

For each target prediction, tree-level dispersion and 2.5th/97.5th tree
quantiles were reported as heuristic uncertainty, not calibrated confidence
intervals. The applicability domain used nearest-neighbor distance in robust
scaled log1p-concentration space fitted on development observations, with its
threshold fixed at the configured training-distance quantile.

The primary optimizer was NSGA-II (pymoo 0.6.1.5)
with population 64, 75
generations, SBX crossover probability 0.9
and distribution index 15,
and polynomial mutation distribution index 20.
There were 10 independent seeds per base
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

Robustness used ±1%
independent ingredient perturbations. This configurable tolerance is an
assumption because no manufacturing tolerance was documented. Statistical
testing used paired errors only for methods predicting the same RF test
observations; Pareto candidates were never treated as independent replicates.
