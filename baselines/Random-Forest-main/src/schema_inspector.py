"""Machine-readable JSON schema, data-quality, and task inspection."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_loader import FormulationData, load_formulation_data
from .utils import stable_json_hash, write_csv, write_json


def _walk(value: Any, path: str, accumulator: dict[str, dict[str, Any]]) -> None:
    entry = accumulator.setdefault(
        path, {"types": Counter(), "count": 0, "examples": [], "children": set()}
    )
    type_name = "null" if value is None else type(value).__name__
    entry["types"][type_name] += 1
    entry["count"] += 1
    if len(entry["examples"]) < 3 and not isinstance(value, (dict, list)):
        entry["examples"].append(value)
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            entry["children"].add(child_path)
            _walk(child, child_path, accumulator)
    elif isinstance(value, list):
        child_path = f"{path}[]" if path else "[]"
        entry["children"].add(child_path)
        for child in value:
            _walk(child, child_path, accumulator)


def _schema_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    accumulator: dict[str, dict[str, Any]] = {}
    _walk(records, "$", accumulator)
    rows = []
    for path, value in sorted(accumulator.items()):
        rows.append(
            {
                "json_path": path,
                "observed_types": "|".join(sorted(value["types"])),
                "occurrences": value["count"],
                "null_occurrences": value["types"].get("null", 0),
                "child_paths": "|".join(sorted(value["children"])),
                "examples": "|".join(map(str, value["examples"])),
            }
        )
    return pd.DataFrame(rows)


def _quality_rows(data: FormulationData) -> tuple[pd.DataFrame, pd.DataFrame]:
    issues: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = [
        {
            "sample_id": "*",
            "field": "product",
            "issue_type": "identifier_or_metadata",
            "action": "excluded_from_predictors",
            "reason": "Product names are identifiers and may encode outcome/source.",
        },
        {
            "sample_id": "*",
            "field": "flag",
            "issue_type": "metadata_and_possible_target_proxy",
            "action": "excluded_from_predictors",
            "reason": "Cell-system labels can leak outcome/source and are not ingredients.",
        },
        {
            "sample_id": "*",
            "field": "source",
            "issue_type": "dataset_source_identifier",
            "action": "excluded_from_predictors; retained_for_grouping",
            "reason": "Publication source is used for group separation, never prediction.",
        },
        {
            "sample_id": "*",
            "field": "component_vec",
            "issue_type": "mvrrae_derived_representation",
            "action": "excluded_from_primary_baseline",
            "reason": "Primary RF uses ingredient identity/concentration only.",
        },
    ]

    metadata = data.metadata.set_index("sample_id")
    for sid, row in metadata.iterrows():
        if row["component_count"] == 0:
            issue = {
                "sample_id": sid,
                "field": "components",
                "issue_type": "empty_formulation",
                "severity": "error",
                "action": "exclude_from_modeling",
                "reason": "No ingredient input exists for supervised learning.",
            }
            issues.append(issue)
            exclusions.append({key: issue[key] for key in ["sample_id", "field", "issue_type", "action", "reason"]})
        if not np.isfinite(row["proliferation"]):
            issue = {
                "sample_id": sid,
                "field": "proliferation",
                "issue_type": "missing_or_nonfinite_target",
                "severity": "error",
                "action": "exclude_from_modeling",
                "reason": "Random Forest regression requires an observed target.",
            }
            issues.append(issue)
            exclusions.append({key: issue[key] for key in ["sample_id", "field", "issue_type", "action", "reason"]})

    components = data.raw_components
    if not components.empty:
        for row in components.loc[components["ingredient_name"].eq("")].itertuples():
            issues.append(
                {
                    "sample_id": row.sample_id,
                    "field": "components.component",
                    "issue_type": "missing_ingredient_name",
                    "severity": "error",
                    "action": "component_ignored",
                    "reason": "Unnamed components cannot define decision variables.",
                }
            )
        for row in components.loc[components["concentration"].isna()].itertuples():
            issues.append(
                {
                    "sample_id": row.sample_id,
                    "field": row.ingredient_name,
                    "issue_type": "missing_concentration",
                    "severity": "warning",
                    "action": "retain_as_nan_for_train_only_imputation",
                    "reason": "Ingredient is present but its amount is not reported.",
                }
            )
        for row in components.loc[components["concentration"].lt(0)].itertuples():
            issues.append(
                {
                    "sample_id": row.sample_id,
                    "field": row.ingredient_name,
                    "issue_type": "negative_concentration",
                    "severity": "error",
                    "action": "exclude_from_modeling",
                    "reason": "Negative ingredient amounts are invalid.",
                }
            )
        for row in components.loc[components["unit"].eq("")].itertuples():
            issues.append(
                {
                    "sample_id": row.sample_id,
                    "field": row.ingredient_name,
                    "issue_type": "missing_unit",
                    "severity": "warning",
                    "action": "retain_and_flag",
                    "reason": "No unit is reported; units are not imputed.",
                }
            )

    raw_hashes: dict[str, list[str]] = defaultdict(list)
    composition_hashes: dict[str, list[str]] = defaultdict(list)
    for index, record in enumerate(data.records):
        sid = data.metadata.iloc[index]["sample_id"]
        raw_hashes[stable_json_hash(record)].append(sid)
        values = data.X.loc[sid]
        canonical = {
            key: None if pd.isna(value) else float(value)
            for key, value in values.items()
            if pd.isna(value) or float(value) != 0.0
        }
        composition_hashes[stable_json_hash(canonical)].append(sid)

    for members in raw_hashes.values():
        if len(members) > 1:
            for sid in members:
                issues.append(
                    {
                        "sample_id": sid,
                        "field": "*",
                        "issue_type": "duplicate_record",
                        "severity": "warning",
                        "action": "retain_and_group_for_review",
                        "reason": f"Exact duplicate set: {'|'.join(members)}",
                    }
                )
    target = data.y["proliferation"]
    for members in composition_hashes.values():
        if len(members) > 1:
            outcomes = target.loc[members].dropna().unique()
            issue_type = (
                "duplicate_composition_conflicting_outcome"
                if len(outcomes) > 1
                else "duplicate_composition"
            )
            for sid in members:
                issues.append(
                    {
                        "sample_id": sid,
                        "field": "components",
                        "issue_type": issue_type,
                        "severity": "error" if len(outcomes) > 1 else "warning",
                        "action": "retain_with_common_group",
                        "reason": f"Composition duplicate set: {'|'.join(members)}",
                    }
                )

    issues.extend(
        [
            {
                "sample_id": "*",
                "field": "product",
                "issue_type": "possible_target_leakage",
                "severity": "warning",
                "action": "excluded_from_predictors",
                "reason": "Synthetic negative records use product names beginning with 'poison'.",
            },
            {
                "sample_id": "*",
                "field": "source",
                "issue_type": "possible_source_leakage",
                "severity": "warning",
                "action": "group-aware_split",
                "reason": "Multiple records share publication sources.",
            },
        ]
    )
    columns = ["sample_id", "field", "issue_type", "severity", "action", "reason"]
    return pd.DataFrame(issues, columns=columns), pd.DataFrame(exclusions)


def _feature_summary(data: FormulationData) -> pd.DataFrame:
    rows = []
    catalog = data.component_catalog.set_index("ingredient_name")
    for ingredient in data.X.columns:
        series = data.X[ingredient]
        finite = series[np.isfinite(series)]
        nonzero = finite[finite != 0]
        q1 = nonzero.quantile(0.25) if len(nonzero) else np.nan
        q3 = nonzero.quantile(0.75) if len(nonzero) else np.nan
        iqr = q3 - q1 if np.isfinite(q1) and np.isfinite(q3) else np.nan
        outliers = (
            int(((nonzero < q1 - 1.5 * iqr) | (nonzero > q3 + 1.5 * iqr)).sum())
            if np.isfinite(iqr)
            else 0
        )
        rows.append(
            {
                "ingredient_name": ingredient,
                "unit": catalog.loc[ingredient, "units"],
                "component_source": catalog.loc[ingredient, "component_sources"],
                "dtype": str(series.dtype),
                "missing_present_concentrations": int(series.isna().sum()),
                "records_present": int((series.fillna(1.0) != 0).sum()),
                "records_positive": int((series > 0).sum()),
                "zero_or_absent_records": int((series == 0).sum()),
                "minimum_observed": float(nonzero.min()) if len(nonzero) else np.nan,
                "maximum_observed": float(nonzero.max()) if len(nonzero) else np.nan,
                "median_observed": float(nonzero.median()) if len(nonzero) else np.nan,
                "mean_observed": float(nonzero.mean()) if len(nonzero) else np.nan,
                "standard_deviation_observed": float(nonzero.std()) if len(nonzero) > 1 else np.nan,
                "constant_full_column": bool(series.nunique(dropna=False) <= 1),
                "near_constant_zero_fraction_ge_0_99": bool((series == 0).mean() >= 0.99),
                "iqr_outlier_count_nonzero": outliers,
                "lower_bound": 0.0,
                "upper_bound": float(nonzero.max()) if len(nonzero) else np.nan,
                "bound_basis": "data-supported interpolation bounds",
                "variable_type": "continuous",
                "allowed_precision": "not documented",
                "required_or_optional": "optional",
            }
        )
    return pd.DataFrame(rows)


def inspect_dataset(data_path: Path, tables_dir: Path) -> dict[str, Any]:
    """Inspect the JSON and emit every pre-model machine-readable report."""
    data = load_formulation_data(data_path)
    schema = _schema_frame(data.records)
    features = _feature_summary(data)
    quality, exclusions = _quality_rows(data)

    target = data.y["proliferation"]
    target_summary = pd.DataFrame(
        [
            {
                "target": "proliferation",
                "role": "experimentally recorded formulation outcome",
                "dtype": str(target.dtype),
                "unit": "dimensionless binary label",
                "count": int(target.notna().sum()),
                "missing": int(target.isna().sum()),
                "minimum": float(target.min()),
                "maximum": float(target.max()),
                "mean": float(target.mean()),
                "standard_deviation": float(target.std()),
                "unique_values": "|".join(map(str, sorted(target.dropna().unique()))),
                "direction": "target_value",
                "desired_target": 1.0,
                "direction_evidence": "MVRRAE node_targets uses record proliferation; positive recipe target is [1,1,0].",
            }
        ]
    )
    valid_mask = (data.metadata["component_count"] > 0) & target.reset_index(drop=True).notna()
    summary = pd.DataFrame(
        [
            {"metric": "record_count", "value": len(data.records)},
            {"metric": "valid_modeling_records", "value": int(valid_mask.sum())},
            {"metric": "top_level_fields", "value": len({key for row in data.records for key in row})},
            {"metric": "ingredient_variables", "value": data.X.shape[1]},
            {"metric": "raw_component_rows", "value": len(data.raw_components)},
            {"metric": "unique_dataset_sources", "value": data.metadata["dataset_source"].nunique(dropna=True)},
            {"metric": "positive_proliferation_records", "value": int((target == 1).sum())},
            {"metric": "negative_proliferation_records", "value": int((target == 0).sum())},
            {"metric": "duplicate_sample_ids", "value": int(data.metadata["sample_id"].duplicated().sum())},
            {"metric": "empty_formulations", "value": int((data.metadata["component_count"] == 0).sum())},
            {"metric": "missing_component_concentrations", "value": int(data.raw_components["concentration"].isna().sum())},
            {"metric": "nonfinite_numeric_values", "value": int(np.isinf(data.X.to_numpy(dtype=float)).sum())},
        ]
    )
    ingredient_definitions = features[
        [
            "ingredient_name",
            "unit",
            "lower_bound",
            "upper_bound",
            "bound_basis",
            "variable_type",
            "allowed_precision",
            "required_or_optional",
        ]
    ].copy()
    ingredient_definitions["default_value"] = 0.0
    ingredient_definitions["group"] = features["component_source"]
    objective_definitions = pd.DataFrame(
        [
            {
                "objective_name": "proliferation_target_error",
                "surrogate_target": "proliferation",
                "direction": "minimize absolute distance to target",
                "unit": "dimensionless",
                "transformation": "abs(predicted_proliferation - 1.0)",
                "acceptable_range": "not documented",
                "priority": "Pareto objective; no post-hoc weight",
            },
            {
                "objective_name": "concentration_burden",
                "surrogate_target": "analytic from ingredient decision variables",
                "direction": "minimize",
                "unit": "mean log1p(mg/L) over fixed base ingredients",
                "transformation": "mean(log1p(concentration))",
                "acceptable_range": "data-supported interpolation domain",
                "priority": "Pareto objective; mirrors MVRRAE sparsity term",
            },
            {
                "objective_name": "base_recipe_deviation",
                "surrogate_target": "analytic from ingredient decision variables",
                "direction": "minimize",
                "unit": "mean squared log1p concentration difference",
                "transformation": "mean((log1p(candidate)-log1p(base))^2)",
                "acceptable_range": "not documented",
                "priority": "Pareto objective; mirrors MVRRAE concentration anchor",
            },
        ]
    )
    constraint_definitions = pd.DataFrame(
        [
            {
                "constraint": "ingredient_nonnegativity",
                "type": "hard",
                "definition": "concentration >= 0",
                "evidence": "MVRRAE output applies max(expm1(decoded), 0).",
            },
            {
                "constraint": "fixed_base_component_identity",
                "type": "hard",
                "definition": "only ingredients present in the selected base recipe are varied",
                "evidence": "MVRRAE optimizes fixed decoded sequence lengths with an identity anchor.",
            },
            {
                "constraint": "ingredient_upper_bounds",
                "type": "hard_provisional",
                "definition": "per-ingredient observed maximum in primary JSON",
                "evidence": "No physical limits found; explicitly labeled interpolation bounds.",
            },
            {
                "constraint": "ingredient_sum",
                "type": "not_applicable",
                "definition": "no fixed total, sum-to-one, or sum-to-100 constraint",
                "evidence": "No such constraint appears in inspected MVRRAE source.",
            },
            {
                "constraint": "surrogate_applicability_domain",
                "type": "hard_modeling_validity",
                "definition": "nearest-development distance must not exceed the preconfigured training threshold",
                "evidence": "Required to prevent optimization from exploiting unsupported multivariate ingredient combinations.",
            },
        ]
    )
    task = {
        "supported": True,
        "scientific_task": (
            "Predict the observed formulation-level proliferation label from sparse "
            "ingredient concentrations, then search fixed-identity base-recipe "
            "concentrations for a Pareto trade-off between target proliferation, "
            "concentration burden, and deviation from the source recipe."
        ),
        "primary_training_dataset": str(data_path),
        "feature_count": data.X.shape[1],
        "target_fields": ["proliferation"],
        "target_type": "binary observed label modeled as a continuous RF regression score",
        "optimization_objectives": objective_definitions.to_dict(orient="records"),
        "hard_constraints": constraint_definitions.to_dict(orient="records"),
        "important_limitations": [
            "The target is binary rather than a measured continuous proliferation rate.",
            "Null protein concentrations have no documented unit or value.",
            "The 50 negative records are synthetic poison formulations and may create construction bias.",
            "No physical ingredient bounds or manufacturing tolerances are documented.",
        ],
    }

    write_csv(schema, tables_dir / "json_schema_summary.csv")
    write_csv(summary, tables_dir / "dataset_summary.csv")
    write_csv(features, tables_dir / "feature_summary.csv")
    write_csv(target_summary, tables_dir / "target_summary.csv")
    write_csv(quality, tables_dir / "data_quality_report.csv")
    write_csv(exclusions, tables_dir / "excluded_fields.csv")
    write_csv(ingredient_definitions, tables_dir / "ingredient_definitions.csv")
    write_csv(objective_definitions, tables_dir / "objective_definitions.csv")
    write_csv(constraint_definitions, tables_dir / "constraint_definitions.csv")
    write_json(task, tables_dir / "task_definition.json")
    return task
