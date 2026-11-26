"""Evidence-based inspection of the existing MVRRAE implementation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import sha256_file, write_csv, write_json


TEXT_SUFFIXES = {".py", ".md", ".txt"}
INVENTORY_SUFFIXES = TEXT_SUFFIXES | {".csv", ".json", ".pth", ".pt", ".pkl", ".bin"}


def _line_evidence(path: Path, patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line_number, line in enumerate(text.splitlines(), start=1):
        for label_pattern in patterns:
            label, pattern = label_pattern.split("::", 1)
            if re.search(pattern, line, flags=re.IGNORECASE):
                rows.append(
                    {
                        "evidence_type": label,
                        "file": path.name,
                        "line": line_number,
                        "text": line.strip(),
                    }
                )
                break
    return rows


def inspect_mvrrae_project(project: Path, tables_dir: Path) -> dict[str, Any]:
    """Inventory source files and extract auditable scientific-task evidence."""
    if not project.is_dir():
        raise FileNotFoundError(f"MVRRAE project directory not found: {project}")

    inventory: list[dict[str, Any]] = []
    checksum_rows: list[dict[str, Any]] = []
    for path in sorted(project.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(project)
        if path.suffix.lower() in INVENTORY_SUFFIXES:
            inventory.append(
                {
                    "relative_path": relative.as_posix(),
                    "suffix": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                    "role": "generated_output"
                    if path.suffix.lower() == ".csv"
                    else "source_or_artifact",
                }
            )
        if path.suffix.lower() in TEXT_SUFFIXES or path.name == "database_preprocessed.json":
            checksum_rows.append(
                {
                    "relative_path": relative.as_posix(),
                    "sha256": sha256_file(path),
                }
            )

    evidence: list[dict[str, Any]] = []
    evidence_specs = {
        "dataset.py": [
            r"dataset_loader::json\.load",
            r"outcome_field::proliferation",
            r"ingredient_field::components",
            r"concentration_field::concentration",
        ],
        "init_model.py": [
            r"primary_dataset::database_preprocessed\.json",
            r"possible_secondary_dataset::datapoison_preprocessed\.json",
            r"preprocessing::targ_mean|targ_std|tsvd",
        ],
        "train.py": [
            r"split::random_split",
            r"seed::manual_seed\(42\)",
            r"split_size::n_test",
            r"target_use::real_prob",
            r"preprocessing::log1p",
        ],
        "predict.py": [
            r"objective::recipe-minimisation|sparsity",
            r"constraint::hard constraint|node_targets",
            r"identity_constraint::identity anchor",
            r"concentration_anchor::concentration anchor",
            r"unit::mg/L",
            r"optimization_algorithm::LBFGS",
        ],
        "benchmark_mlr_vrrae.py": [
            r"comparison_protocol::leave-one-formulation-out",
            r"comparison_studies::STUDIES",
            r"comparison_target::optimized concentration",
            r"optimization_objective::objective =",
            r"unit::concentration_mg_L",
        ],
    }
    for filename, patterns in evidence_specs.items():
        path = project / filename
        if path.is_file():
            evidence.extend(_line_evidence(path, patterns))

    conclusions = {
        "model_role": [
            "ingredient-vector reconstruction",
            "latent-space recipe generation",
            "pathway-output prediction for proliferation/survival/differentiation nodes",
            "latent recipe concentration minimization",
        ],
        "primary_dataset": "database_preprocessed.json",
        "primary_supervised_mapping": {
            "inputs": "component identities and concentrations",
            "observed_outcome": "proliferation",
        },
        "mvrrae_split": {
            "strategy": "torch random_split",
            "test_size": "max(5, int(0.1 * n_records))",
            "seed": 42,
            "validation_split": None,
        },
        "optimization": {
            "algorithm": "LBFGS in latent space",
            "scalar_terms": [
                "5.0 * proliferation-pathway binary cross-entropy",
                "component identity reconstruction anchor",
                "concentration anchor to base recipe",
                "0.5 * mean nonnegative log-concentration sparsity",
            ],
            "direction": "minimize scalar loss",
            "desired_nodes_for_positive_recipe": {
                "proliferation": 1.0,
                "survival": 1.0,
                "differentiation": 0.0,
            },
        },
        "constraints_found": [
            "fixed base-recipe component count and identity anchor",
            "nonnegative decoded concentrations at output",
            "concentration anchoring to the base formulation",
            "no fixed-total or sum-to-one constraint found",
            "no explicit physical ingredient bounds found",
        ],
        "units": {
            "documented_concentration": "mg/L",
            "null_unit_components": "present in JSON; must be reported, not guessed",
        },
        "comparison_outputs": [
            "Kuo_OG.csv",
            "Kuo_Optimized.csv",
            "Sharma_OG.csv",
            "Sharma_Optimized.csv",
            "Wu_OG.csv",
            "Wu_Optimized.csv",
            "benchmark_mlr_vrrae/paired_predictions.csv",
            "benchmark_mlr_vrrae/metrics.csv",
        ],
        "comparison_limit": (
            "The CSV benchmark labels optimized ingredient concentrations, not "
            "experimentally observed proliferation for the 165 JSON records."
        ),
    }

    write_csv(pd.DataFrame(inventory), tables_dir / "mvrrae_project_inventory.csv")
    write_csv(pd.DataFrame(checksum_rows), tables_dir / "source_checksums.csv")
    write_csv(pd.DataFrame(evidence), tables_dir / "mvrrae_evidence.csv")
    write_json(conclusions, tables_dir / "mvrrae_inspection.json")
    return conclusions
