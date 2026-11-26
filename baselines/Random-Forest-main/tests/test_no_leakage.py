from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import numeric_preprocessor
from src.splitting import assert_no_group_leakage


def test_imputer_statistics_are_fit_on_training_only():
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0], "vary": [0.0, 1.0, 2.0]})
    test = pd.DataFrame({"x": [1000.0], "vary": [3.0]})
    pipeline = numeric_preprocessor().fit(train)
    assert pipeline.named_steps["imputer"].statistics_[0] == 2.0
    pipeline.transform(test)
    assert pipeline.named_steps["imputer"].statistics_[0] == 2.0


def test_group_leakage_assertion_accepts_disjoint_groups():
    assignments = pd.DataFrame(
        {
            "group_id": ["a", "b", "c"],
            "split": ["train", "validation", "test"],
        }
    )
    assert_no_group_leakage(assignments)
