"""Leakage-safe scikit-learn preprocessing pipelines."""

from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def numeric_preprocessor(scale: bool = False) -> Pipeline:
    """Impute and remove constants using fit data only.

    Random Forest paths deliberately omit scaling. Ridge adds scaling after
    the same imputation and constant-feature removal.
    """
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("constant_filter", VarianceThreshold(threshold=0.0)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def transformed_feature_names(preprocessor: Pipeline, raw_names: list[str]) -> list[str]:
    """Return names retained by the fitted variance filter."""
    support = preprocessor.named_steps["constant_filter"].get_support()
    return [name for name, keep in zip(raw_names, support, strict=True) if keep]
