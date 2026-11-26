"""Random Forest and required sanity-check baseline model factories."""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .preprocessing import numeric_preprocessor


def random_forest_pipeline(seed: int, n_jobs: int = -1) -> Pipeline:
    """Construct the primary unscaled RandomForestRegressor pipeline."""
    return Pipeline(
        [
            ("preprocessor", numeric_preprocessor(scale=False)),
            (
                "model",
                RandomForestRegressor(
                    random_state=seed,
                    n_jobs=n_jobs,
                    n_estimators=300,
                ),
            ),
        ]
    )


def baseline_pipelines(seed: int) -> dict[str, Pipeline]:
    """Return required mean, median, and Ridge baselines."""
    del seed
    return {
        "dummy_mean": Pipeline(
            [
                ("preprocessor", numeric_preprocessor(scale=False)),
                ("model", DummyRegressor(strategy="mean")),
            ]
        ),
        "dummy_median": Pipeline(
            [
                ("preprocessor", numeric_preprocessor(scale=False)),
                ("model", DummyRegressor(strategy="median")),
            ]
        ),
        "ridge": Pipeline(
            [
                ("preprocessor", numeric_preprocessor(scale=True)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
    }
