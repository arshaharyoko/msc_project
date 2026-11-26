from __future__ import annotations

import numpy as np

from src.constraints import FormulationConstraints


def test_constraint_repair_and_validation_are_auditable():
    constraints = FormulationConstraints(
        ["a", "b"],
        np.array([0.0, 0.0]),
        np.array([10.0, 5.0]),
        "test bounds",
        max_repair_fraction=0.2,
    )
    result = constraints.repair(np.array([-1e-10, 5.0 + 1e-10]))
    assert np.allclose(result.repaired, [0.0, 5.0])
    assert result.repair_magnitude > 0
    assert constraints.validate(result.repaired)["constraint_status"] == "feasible"
