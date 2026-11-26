# Constraint definitions

- Ingredient identities and the component set are fixed to the selected base recipe.
- Quantified concentrations are continuous and nonnegative.
- Per-ingredient upper bounds are observed maxima from the primary JSON and are labeled interpolation bounds.
- No fixed-total, simplex, percentage, mutual-exclusion, or minimum-inclusion constraint was evidenced.
- Missing source concentrations are not invented; they remain unquantified and are flagged.
- Small floating-point violations are clipped deterministically; excessive repair is rejected.
