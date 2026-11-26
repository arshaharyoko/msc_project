from __future__ import annotations

import numpy as np

from src.objective_functions import (
    base_recipe_deviation,
    concentration_burden,
    proliferation_target_error,
)


def test_objectives_have_correct_minimization_semantics():
    assert proliferation_target_error(np.array([1.0, 0.25])).tolist() == [0.0, 0.75]
    values = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert concentration_burden(values)[1] > concentration_burden(values)[0]
    assert base_recipe_deviation(values[:1], np.array([1.0, 2.0]))[0] == 0.0
