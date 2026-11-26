from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import numeric_preprocessor


def test_rf_preprocessor_has_no_scaler_and_removes_constant():
    frame = pd.DataFrame({"variable": [1.0, np.nan, 3.0], "constant": [0.0, 0.0, 0.0]})
    pipeline = numeric_preprocessor(scale=False).fit(frame)
    transformed = pipeline.transform(frame)
    assert "scaler" not in pipeline.named_steps
    assert transformed.shape[1] == 1
