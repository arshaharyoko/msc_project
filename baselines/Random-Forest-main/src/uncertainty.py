"""Random Forest tree dispersion and applicability-domain utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline


def tree_predictions(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return shape (n_samples, n_trees) predictions from a fitted RF pipeline."""
    transformed = model.named_steps["preprocessor"].transform(X)
    forest = model.named_steps["model"]
    return np.column_stack([tree.predict(transformed) for tree in forest.estimators_])


def prediction_uncertainty(
    model: Pipeline,
    X: pd.DataFrame,
    lower_quantile: float = 0.025,
    upper_quantile: float = 0.975,
) -> pd.DataFrame:
    """Summarize tree-level dispersion without calling it calibrated."""
    predictions = tree_predictions(model, X)
    return pd.DataFrame(
        {
            "prediction_mean_across_trees": predictions.mean(axis=1),
            "prediction_standard_deviation_across_trees": predictions.std(axis=1, ddof=1),
            "lower_prediction_bound": np.quantile(predictions, lower_quantile, axis=1),
            "upper_prediction_bound": np.quantile(predictions, upper_quantile, axis=1),
        },
        index=X.index,
    )


@dataclass
class ApplicabilityDomain:
    """Nearest-neighbor domain in robust-scaled log-concentration space."""

    columns: list[str]
    median: np.ndarray
    scale: np.ndarray
    threshold: float
    neighbor_model: NearestNeighbors
    train_ids: list[str]

    @classmethod
    def fit(
        cls, X_train: pd.DataFrame, quantile: float = 0.95
    ) -> "ApplicabilityDomain":
        values = np.log1p(X_train.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float))
        median = np.median(values, axis=0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        scale = q75 - q25
        scale[scale <= 1e-12] = 1.0
        transformed = (values - median) / scale
        neighbors = NearestNeighbors(n_neighbors=min(2, len(X_train))).fit(transformed)
        distances, _ = neighbors.kneighbors(transformed)
        leave_one_out = distances[:, -1]
        threshold = float(np.quantile(leave_one_out, quantile))
        threshold = max(threshold, 1e-12)
        return cls(
            columns=list(X_train.columns),
            median=median,
            scale=scale,
            threshold=threshold,
            neighbor_model=neighbors,
            train_ids=list(X_train.index),
        )

    def assess(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return distances, nearest samples, scores, and range flags."""
        aligned = X.reindex(columns=self.columns)
        values = aligned.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
        transformed = (np.log1p(values) - self.median) / self.scale
        distances, indices = self.neighbor_model.kneighbors(transformed, n_neighbors=1)
        distance = distances[:, 0]
        in_range = ((values >= 0.0) & np.isfinite(values)).all(axis=1)
        return pd.DataFrame(
            {
                "within_feature_ranges": in_range,
                "nearest_training_distance": distance,
                "nearest_training_sample": [self.train_ids[index] for index in indices[:, 0]],
                "applicability_score": np.exp(-distance / self.threshold),
                "extrapolation_flag": distance > self.threshold,
                "applicability_threshold": self.threshold,
            },
            index=X.index,
        )
