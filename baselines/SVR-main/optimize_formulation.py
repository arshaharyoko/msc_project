#!/usr/bin/env python
"""Train an RBF-SVR surrogate and create an optimized formulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.formulation_optimizer import (
    CandidateFeatureMap,
    build_feature_matrix,
    discover_modalities,
    find_base_record,
    formulation_table,
    leakage_groups,
    load_records,
    nonempty_record_indices,
    optimize_concentrations,
    train_surrogate,
)


DEFAULT_WU_SOURCE_MARKER = "Wu, X., Kang, H., Liu, X., Gao, J., Zhao, K."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a concentration-optimized formula by coupling an RBF-SVR "
            "proliferation surrogate to bounded inverse-design optimization."
        )
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("../msc-project/database_preprocessed.json"),
    )
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--base-record-index", type=int)
    selector.add_argument("--base-source-contains", type=str)
    parser.add_argument("--desired-response", type=float, default=1.0)
    parser.add_argument("--outcome-weight", type=float, default=5.0)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--sparsity-weight", type=float, default=0.5)
    parser.add_argument("--upper-multiplier", type=float, default=4.0)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--search-iterations", type=int, default=24)
    parser.add_argument("--optimization-iterations", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/formula_optimization"),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller search and optimization budget for a smoke run.",
    )
    return parser.parse_args()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    database = args.database
    if not database.is_absolute():
        database = (root / database).resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = (root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(database)
    modalities = discover_modalities(records)
    X, y, names = build_feature_matrix(records, modalities)
    retained_indices = nonempty_record_indices(records)
    groups = leakage_groups(records)[retained_indices]

    search_iterations = 6 if args.quick else args.search_iterations
    optimization_iterations = 60 if args.quick else args.optimization_iterations
    restarts = 1 if args.quick else args.restarts
    training = train_surrogate(
        X,
        y,
        groups,
        seed=args.seed,
        folds=args.cv_folds,
        search_iterations=search_iterations,
        n_jobs=args.n_jobs,
    )
    training.cv_predictions["record_index"] = retained_indices

    base_index, base_record = find_base_record(
        records,
        record_index=args.base_record_index,
        source_contains=(
            args.base_source_contains
            if args.base_source_contains is not None
            else DEFAULT_WU_SOURCE_MARKER
        ),
    )
    feature_map = CandidateFeatureMap.from_record(base_record, modalities)
    optimization = optimize_concentrations(
        training.model,
        feature_map,
        desired_response=args.desired_response,
        outcome_weight=args.outcome_weight,
        anchor_weight=args.anchor_weight,
        sparsity_weight=args.sparsity_weight,
        upper_multiplier=args.upper_multiplier,
        max_iterations=optimization_iterations,
        restarts=restarts,
        seed=args.seed,
    )
    formula = formulation_table(
        base_record, optimization.optimized_concentrations
    )

    formula.to_csv(output_dir / "optimized_formulation.csv", index=False)
    training.cv_predictions.to_csv(
        output_dir / "surrogate_cv_predictions.csv", index=False
    )
    training.search_results.to_csv(
        output_dir / "hyperparameter_search.csv", index=False
    )
    joblib.dump(
        {
            "model": training.model,
            "feature_names": names,
            "modalities": modalities,
            "base_record_index": base_index,
        },
        output_dir / "rbf_svr_formula_optimizer.joblib",
    )

    original_total = float(formula["original_concentration_mg_L"].sum())
    optimized_total = float(formula["optimized_concentration_mg_L"].sum())
    summary = {
        "method": "RBF-SVR proliferation surrogate with bounded inverse design",
        "database": str(database),
        "base_record_index": base_index,
        "base_product": base_record.get("product"),
        "base_source": base_record.get("source"),
        "component_count": int(len(formula)),
        "desired_response": args.desired_response,
        "original_predicted_response": optimization.original_prediction,
        "optimized_predicted_response": optimization.optimized_prediction,
        "original_total_concentration_mg_L": original_total,
        "optimized_total_concentration_mg_L": optimized_total,
        "total_concentration_change_fraction": (
            (optimized_total - original_total) / original_total
            if original_total > 0
            else None
        ),
        "original_objective": optimization.original_objective,
        "optimized_objective": optimization.optimized_objective,
        "objective_terms_at_optimum": {
            "unweighted_outcome_loss": optimization.outcome_loss,
            "unweighted_anchor_loss": optimization.anchor_loss,
            "unweighted_sparsity_loss": optimization.sparsity_loss,
        },
        "objective_weights": {
            "outcome": args.outcome_weight,
            "anchor": args.anchor_weight,
            "sparsity": args.sparsity_weight,
        },
        "concentration_upper_multiplier": args.upper_multiplier,
        "solver": {
            "algorithm": "multi-start L-BFGS-B",
            "success": optimization.solver_success,
            "message": optimization.solver_message,
            "iterations_best_restart": optimization.solver_iterations,
            "restarts": optimization.restarts,
        },
        "surrogate": {
            "target": "proliferation treated as continuous 0/1 response",
            "kernel": "rbf",
            "selected_hyperparameters": training.selected_hyperparameters,
            "group_cross_validation_metrics": training.metrics,
            "feature_count": len(names),
            "count_features_excluded": True,
        },
        "interpretation_limit": (
            "This is surrogate-based computational inverse design. Experimental "
            "validation is required; the database's synthetic negative records "
            "create a material domain-bias risk."
        ),
        "components": formula.to_dict(orient="records"),
    }
    (output_dir / "optimization_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_value),
        encoding="utf-8",
    )

    print("RBF-SVR formulation optimization complete")
    print(f"  base record: {base_index} ({base_record.get('product')})")
    print(
        "  predicted response: "
        f"{optimization.original_prediction:.4f} -> "
        f"{optimization.optimized_prediction:.4f} "
        f"(target {args.desired_response:.4f})"
    )
    print(
        "  total concentration: "
        f"{original_total:.4f} -> {optimized_total:.4f} mg/L"
    )
    print(
        "  CV ROC-AUC / balanced accuracy: "
        f"{training.metrics['roc_auc']:.4f} / "
        f"{training.metrics['balanced_accuracy_at_0_5']:.4f}"
    )
    print(f"  output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
