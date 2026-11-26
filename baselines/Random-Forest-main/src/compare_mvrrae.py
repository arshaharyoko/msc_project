"""Descriptive-only alignment with MVRRAE-generated concentration outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _load_concentrations(path: Path, output_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"identifier", "concentration_mg_L"}
    if not required.issubset(frame):
        raise ValueError(f"{path.name} lacks required columns {sorted(required)}")
    frame = frame[["identifier", "concentration_mg_L"]].copy()
    frame["identifier"] = frame["identifier"].astype(str).str.strip()
    frame["concentration_mg_L"] = pd.to_numeric(
        frame["concentration_mg_L"], errors="coerce"
    )
    return (
        frame.dropna()
        .groupby("identifier", as_index=False)["concentration_mg_L"]
        .sum()
        .rename(columns={"concentration_mg_L": output_name})
    )


def compare_optimization_outputs(
    mvrrae_project: Path,
    best_candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align shared ingredient identities without treating CSVs as RF labels."""
    detail_parts = []
    summary_rows = []
    for study in ("Kuo", "Sharma", "Wu"):
        original_path = mvrrae_project / f"{study}_OG.csv"
        optimized_path = mvrrae_project / f"{study}_Optimized.csv"
        candidate_rows = best_candidates.loc[
            best_candidates["base_formulation"].eq(study)
        ]
        if not original_path.is_file() or not optimized_path.is_file() or candidate_rows.empty:
            summary_rows.append(
                {
                    "base_formulation": study,
                    "comparison_status": "unavailable",
                    "reason": "Missing MVRRAE CSV or RF representative candidate.",
                }
            )
            continue
        original = _load_concentrations(original_path, "original_concentration_mg_L")
        mvrrae = _load_concentrations(
            optimized_path, "mvrrae_optimized_concentration_mg_L"
        )
        aligned = original.merge(mvrrae, on="identifier", how="inner")
        candidate = candidate_rows.iloc[0]
        aligned["rf_candidate_concentration_mg_L"] = aligned["identifier"].map(
            lambda name: candidate.get(f"ingredient::{name}", np.nan)
        )
        aligned = aligned.dropna(subset=["rf_candidate_concentration_mg_L"])
        aligned.insert(0, "base_formulation", study)
        aligned["rf_log10_change_from_original"] = np.log10(
            np.clip(aligned["rf_candidate_concentration_mg_L"], 1e-12, None)
        ) - np.log10(np.clip(aligned["original_concentration_mg_L"], 1e-12, None))
        aligned["mvrrae_log10_change_from_original"] = np.log10(
            np.clip(aligned["mvrrae_optimized_concentration_mg_L"], 1e-12, None)
        ) - np.log10(np.clip(aligned["original_concentration_mg_L"], 1e-12, None))
        detail_parts.append(aligned)
        summary_rows.append(
            {
                "base_formulation": study,
                "comparison_status": "descriptive_only",
                "shared_ingredient_count": len(aligned),
                "rf_total_concentration_mg_L": float(
                    aligned["rf_candidate_concentration_mg_L"].sum()
                ),
                "mvrrae_total_concentration_mg_L": float(
                    aligned["mvrrae_optimized_concentration_mg_L"].sum()
                ),
                "original_total_concentration_mg_L": float(
                    aligned["original_concentration_mg_L"].sum()
                ),
                "rf_mean_log10_change": float(
                    aligned["rf_log10_change_from_original"].mean()
                ),
                "mvrrae_mean_log10_change": float(
                    aligned["mvrrae_log10_change_from_original"].mean()
                ),
                "rf_vs_mvrrae_log10_mae": float(
                    np.mean(
                        np.abs(
                            np.log10(
                                np.clip(
                                    aligned["rf_candidate_concentration_mg_L"],
                                    1e-12,
                                    None,
                                )
                            )
                            - np.log10(
                                np.clip(
                                    aligned["mvrrae_optimized_concentration_mg_L"],
                                    1e-12,
                                    None,
                                )
                            )
                        )
                    )
                ),
                "direct_predictive_comparison_valid": False,
                "reason": (
                    "MVRRAE CSVs contain optimized ingredient concentrations, not "
                    "paired proliferation predictions on the RF test samples."
                ),
            }
        )
    detail = (
        pd.concat(detail_parts, ignore_index=True)
        if detail_parts
        else pd.DataFrame()
    )
    summary = pd.DataFrame(summary_rows)
    validity = pd.DataFrame(
        [
            {
                "comparison_level": "surrogate_predictive_performance",
                "status": "not_valid",
                "reason": (
                    "No MVRRAE proliferation predictions mapped to the same group-aware "
                    "RF test samples were found."
                ),
                "statistical_test_status": "not_performed",
            },
            {
                "comparison_level": "optimization_outputs",
                "status": "descriptive_only",
                "reason": (
                    "Kuo/Sharma/Wu generated CSVs can be aligned by ingredient identity, "
                    "but equivalent repeated MVRRAE runs are unavailable."
                ),
                "statistical_test_status": "not_performed_on_pareto_candidates",
            },
        ]
    )
    return summary, detail, validity
