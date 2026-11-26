# Limitations

- Random Forest cannot extrapolate reliably beyond the training domain.
- Surrogate quality determines optimizer reliability, and optimization can exploit surrogate errors.
- Random Forest predictions are piecewise constant and can be discontinuous across the decision space.
- Tree-level dispersion is not a calibrated confidence interval.
- Independent target models would not directly model dependencies among multiple observed outcomes, and this dataset exposes only one observed outcome.
- Feature importance is associational and does not imply causality.
- Pareto-optimality is conditional on the fitted surrogate, empirical bounds, and encoded constraints.
- Computational optimization does not replace experimental validation.
- Sparse and imbalanced formulation regions can have lower predictive accuracy.
- Empirical interpolation bounds are not established physical limits.
- The MVRRAE and Random Forest have different inductive biases.
- MVRRAE can model latent ingredient relationships that an independent Random Forest may not capture.
- Random Forest is easier to inspect but unsuitable for generative extrapolation.
- Comparisons are valid only where objectives, constraints, units, and samples align.
- Results from this dataset may not generalize to other formulation systems.
- The observed proliferation target is binary, not a continuous experimental rate.
- Fifty negative formulations are synthetic poison records, creating possible construction bias.
