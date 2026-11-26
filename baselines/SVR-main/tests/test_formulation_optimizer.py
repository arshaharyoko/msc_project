import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.formulation_optimizer import (
    CandidateFeatureMap,
    build_feature_matrix,
    discover_modalities,
    feature_names,
    formulation_table,
    optimize_concentrations,
)


def _record(concentrations, proliferation):
    components = []
    for index, concentration in enumerate(concentrations):
        components.append(
            {
                "component": f"ingredient-{index}",
                "component_source": "pubchem",
                "component_vec": [float(index + 1), float((index + 1) ** 2)],
                "concentration": float(concentration),
                "unit": "mg/L",
            }
        )
    return {
        "product": f"formula-{proliferation}-{concentrations}",
        "source": None,
        "proliferation": proliferation,
        "components": components,
    }


def test_features_change_with_candidate_concentrations_and_exclude_counts():
    records = [_record([1.0, 2.0], 0), _record([2.0, 4.0], 1)]
    modalities = discover_modalities(records)
    mapping = CandidateFeatureMap.from_record(records[0], modalities)
    original = mapping.transform_original()
    changed = mapping.transform_log_concentrations(np.log1p([2.0, 2.0]))

    assert original.shape == changed.shape
    assert not np.allclose(original, changed)
    assert all("count" not in name for name in feature_names(modalities))


def test_build_matrix_uses_one_row_per_formula():
    records = [_record([1.0, 2.0], 0), _record([2.0, 4.0], 1)]
    modalities = discover_modalities(records)
    X, y, names = build_feature_matrix(records, modalities)

    assert X.shape == (2, len(names))
    assert y.tolist() == [0.0, 1.0]


def test_optimizer_returns_nonnegative_formula_and_nonworse_objective():
    records = [
        _record([0.2, 0.4], 0),
        _record([0.4, 0.8], 0),
        _record([2.0, 4.0], 1),
        _record([4.0, 8.0], 1),
    ]
    modalities = discover_modalities(records)
    X, y, _ = build_feature_matrix(records, modalities)
    model = Pipeline([("svr", SVR(kernel="rbf", C=10.0, epsilon=0.01))])
    model.fit(X, y)
    mapping = CandidateFeatureMap.from_record(records[-1], modalities)

    result = optimize_concentrations(
        model,
        mapping,
        max_iterations=30,
        restarts=1,
        seed=7,
    )
    table = formulation_table(records[-1], result.optimized_concentrations)

    assert np.all(result.optimized_concentrations >= 0)
    assert result.optimized_objective <= result.original_objective + 1e-8
    assert len(table) == 2
