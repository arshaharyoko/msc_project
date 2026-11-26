"""Load the nested formulation JSON without using generated MVRRAE CSVs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import sample_id


@dataclass
class FormulationData:
    """Tabular views of the immutable source JSON."""

    records: list[dict[str, Any]]
    X: pd.DataFrame
    y: pd.DataFrame
    metadata: pd.DataFrame
    component_catalog: pd.DataFrame
    raw_components: pd.DataFrame

    @property
    def ingredient_columns(self) -> list[str]:
        """Return the complete ingredient decision-feature list."""
        return list(self.X.columns)


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate the primary JSON array."""
    if not path.is_file():
        raise FileNotFoundError(f"Primary dataset not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("database_preprocessed.json must contain a top-level array")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Every top-level JSON record must be an object")
    return records


def _numeric_or_nan(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return numeric if np.isfinite(numeric) else float("nan")


def load_formulation_data(path: Path) -> FormulationData:
    """Create sparse-wide ingredient features and observed outcome targets.

    Ingredient absence is encoded as zero. A present ingredient whose source
    concentration is null remains NaN so train-only imputation can handle it
    and the quality report can preserve the distinction.
    """
    records = load_records(path)
    component_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    concentration_by_sample: dict[str, dict[str, float]] = {}
    component_meta: dict[str, dict[str, set[str]]] = {}

    for index, record in enumerate(records):
        sid = sample_id(index, record)
        components = record.get("components", [])
        if not isinstance(components, list):
            components = []
        metadata_rows.append(
            {
                "sample_id": sid,
                "record_index": index,
                "product": record.get("product"),
                "flag": record.get("flag"),
                "dataset_source": record.get("source"),
                "group_id": record.get("source"),
                "component_count": len(components),
                "proliferation": _numeric_or_nan(record.get("proliferation")),
            }
        )
        sample_values: dict[str, list[float]] = {}
        for position, component in enumerate(components):
            if not isinstance(component, dict):
                continue
            name = str(component.get("component", "")).strip()
            concentration = _numeric_or_nan(component.get("concentration"))
            source = str(component.get("component_source", "")).strip()
            unit = str(component.get("unit", "")).strip()
            component_rows.append(
                {
                    "sample_id": sid,
                    "record_index": index,
                    "component_position": position,
                    "ingredient_name": name,
                    "concentration": concentration,
                    "unit": unit,
                    "component_source": source,
                    "vector_length": len(component.get("component_vec", []))
                    if isinstance(component.get("component_vec"), list)
                    else np.nan,
                }
            )
            if name:
                sample_values.setdefault(name, []).append(concentration)
                meta = component_meta.setdefault(name, {"units": set(), "sources": set()})
                meta["units"].add(unit)
                meta["sources"].add(source)
        aggregated: dict[str, float] = {}
        for name, values in sample_values.items():
            finite = [value for value in values if np.isfinite(value)]
            aggregated[name] = float(sum(finite)) if finite else float("nan")
        concentration_by_sample[sid] = aggregated

    metadata = pd.DataFrame(metadata_rows)
    raw_components = pd.DataFrame(component_rows)
    ingredient_names = sorted(component_meta)
    matrix = pd.DataFrame(
        0.0, index=metadata["sample_id"], columns=ingredient_names, dtype=float
    )
    for sid, values in concentration_by_sample.items():
        for name, value in values.items():
            matrix.loc[sid, name] = value
    matrix.index.name = "sample_id"
    y = metadata.set_index("sample_id")[["proliferation"]].copy()
    catalog_rows = []
    for name in ingredient_names:
        meta = component_meta[name]
        catalog_rows.append(
            {
                "ingredient_name": name,
                "units": "|".join(sorted(meta["units"])),
                "component_sources": "|".join(sorted(meta["sources"])),
            }
        )
    return FormulationData(
        records=records,
        X=matrix,
        y=y,
        metadata=metadata,
        component_catalog=pd.DataFrame(catalog_rows),
        raw_components=raw_components,
    )
