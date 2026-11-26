# Objective definitions

1. `proliferation_target_error`: minimize `abs(RF prediction - 1.0)`, dimensionless.
2. `concentration_burden`: minimize the mean log1p concentration in mg/L across quantified fixed-base ingredients.
3. `base_recipe_deviation`: minimize mean squared log1p-concentration deviation from the base recipe.

All three are retained as Pareto objectives; no outcome-dependent weights are selected.
