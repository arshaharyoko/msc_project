# Comparison with MVRRAE

## Validity assessment

| comparison_level | status | reason | statistical_test_status |
| --- | --- | --- | --- |
| surrogate_predictive_performance | not_valid | No MVRRAE proliferation predictions mapped to the same group-aware RF test samples were found. | not_performed |
| optimization_outputs | descriptive_only | Kuo/Sharma/Wu generated CSVs can be aligned by ingredient identity, but equivalent repeated MVRRAE runs are unavailable. | not_performed_on_pareto_candidates |

## Descriptive optimization-output alignment

| base_formulation | comparison_status | shared_ingredient_count | rf_total_concentration_mg_L | mvrrae_total_concentration_mg_L | original_total_concentration_mg_L | rf_mean_log10_change | mvrrae_mean_log10_change | rf_vs_mvrrae_log10_mae | direct_predictive_comparison_valid | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kuo | descriptive_only | 37 | 519.8402933399756 | 1235.7368999999999 | 1176.8519999999999 | -0.43731213694267135 | 0.00979715236645606 | 0.7468637745341901 | False | MVRRAE CSVs contain optimized ingredient concentrations, not paired proliferation predictions on the RF test samples. |
| Sharma | descriptive_only | 35 | 870.4384183988003 | 943.9081 | 1838.1933 | -0.41722015252305616 | -0.015624256533943262 | 0.7413936712830662 | False | MVRRAE CSVs contain optimized ingredient concentrations, not paired proliferation predictions on the RF test samples. |
| Wu | descriptive_only | 45 | 10082.087997676032 | 1512.6954 | 15760.853000000001 | -0.6128667006462629 | -0.21470957060999246 | 0.9232449663887773 | False | MVRRAE CSVs contain optimized ingredient concentrations, not paired proliferation predictions on the RF test samples. |

## Valid paired statistical tests

| target | comparison | paired_n | mean_absolute_error_difference_rf_minus_comparison | median_absolute_error_difference | paired_effect_size_mean_over_sd | wilcoxon_p | paired_permutation_p | interpretation_scope | wilcoxon_p_bh | paired_permutation_p_bh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| proliferation | random_forest_vs_dummy_mean | 32 | -0.4070625 | -0.304 | -2.3031522746396016 | 7.246617407825787e-07 | 0.0002 | same untouched RF test observations | 2.173985222347736e-06 | 0.0003 |
| proliferation | random_forest_vs_dummy_median | 32 | -0.3310625 | 0.0 | -0.6996763813897349 | 0.0202544899241045 | 0.0006 | same untouched RF test observations | 0.0202544899241045 | 0.0006 |
| proliferation | random_forest_vs_ridge | 32 | -0.5189052977377712 | -0.1015988453081681 | -0.3725893529210256 | 2.3782626506964943e-05 | 0.0002 | same untouched RF test observations | 3.5673939760447414e-05 | 0.0003 |

Direct surrogate-prediction comparison is not valid because no MVRRAE
proliferation predictions mapped to the same group-aware test observations were
found. Kuo/Sharma/Wu CSV outputs were inspected only after independent RF
optimization and were used descriptively, never as RF features or labels.
Equivalent repeated MVRRAE optimization runs were unavailable, so repeated-run
inferential testing was not manufactured. Neither method is claimed to be
universally superior.
