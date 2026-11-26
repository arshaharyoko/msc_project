from __future__ import annotations

import numpy as np
import pandas as pd

from src.optimizer import OBJECTIVE_COLUMNS, optimize_base_recipe
from src.surrogate_models import random_forest_pipeline
from src.uncertainty import ApplicabilityDomain


def test_same_nsga2_seed_reproduces_objectives():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [2.0, 1.0, 0.0]}, index=["x", "y", "z"])
    y = pd.Series([0.0, 0.5, 1.0], index=X.index)
    model = random_forest_pipeline(5, 1).set_params(model__n_estimators=10).fit(X, y)
    summary = pd.DataFrame({"ingredient_name": ["a", "b"], "maximum_observed": [2.0, 2.0]})
    config = {
        "project": {"desired_target": 1.0},
        "optimization": {
            "max_repair_fraction": 0.05,
            "enforce_applicability_as_hard_constraint": False,
            "population_size": 8,
            "generations": 2,
            "crossover_probability": 0.9,
            "crossover_distribution_index": 15,
            "mutation_probability": None,
            "mutation_distribution_index": 20,
            "hypervolume_reference_normalized": [1.1, 1.1, 1.1],
            "seeds": [11],
        },
    }
    domain = ApplicabilityDomain.fit(X)
    args = ("toy", "y", pd.Series({"a": 1.0, "b": 1.0}), summary, model, list(X.columns), domain, config)
    first = optimize_base_recipe(*args).candidates[OBJECTIVE_COLUMNS].sort_values(OBJECTIVE_COLUMNS).to_numpy()
    second = optimize_base_recipe(*args).candidates[OBJECTIVE_COLUMNS].sort_values(OBJECTIVE_COLUMNS).to_numpy()
    assert np.allclose(first, second)
