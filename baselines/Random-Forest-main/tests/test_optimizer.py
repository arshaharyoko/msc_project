from __future__ import annotations

import numpy as np
import pandas as pd

from src.optimizer import optimize_base_recipe
from src.surrogate_models import random_forest_pipeline
from src.uncertainty import ApplicabilityDomain


def _optimization_inputs():
    X = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0, 0.0]},
        index=[f"s{i}" for i in range(4)],
    )
    y = pd.Series([0.0, 0.4, 0.8, 1.0], index=X.index)
    model = random_forest_pipeline(7, 1).set_params(model__n_estimators=20).fit(X, y)
    summary = pd.DataFrame(
        {
            "ingredient_name": ["a", "b"],
            "maximum_observed": [3.0, 3.0],
        }
    )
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
            "seeds": [7],
        },
    }
    return X, model, summary, config


def test_tiny_nsga2_run_produces_feasible_candidates():
    X, model, summary, config = _optimization_inputs()
    domain = ApplicabilityDomain.fit(X)
    output = optimize_base_recipe(
        "toy", "s2", pd.Series({"a": 2.0, "b": 1.0}), summary, model, list(X.columns), domain, config
    )
    assert not output.candidates.empty
    assert output.candidates["constraint_status"].eq("feasible").all()
    assert set(output.candidates["pareto_rank"]) == {0}
