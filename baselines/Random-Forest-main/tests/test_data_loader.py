from __future__ import annotations

import numpy as np

from src.data_loader import load_formulation_data


def test_loader_distinguishes_absent_and_present_missing(toy_json):
    data = load_formulation_data(toy_json)
    assert data.X.shape == (3, 2)
    assert data.X.iloc[0]["ingredient-b"] == 0.0
    assert np.isnan(data.X.iloc[1]["ingredient-b"])
    assert list(data.y["proliferation"]) == [1.0, 0.0, 1.0]


def test_loader_never_adds_component_vectors_as_features(toy_json):
    data = load_formulation_data(toy_json)
    assert "component_vec" not in data.X.columns
    assert set(data.X.columns) == {"ingredient-a", "ingredient-b"}
