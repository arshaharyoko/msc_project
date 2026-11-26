"""Command-line interface for the complete Random Forest formulation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import run_pipeline
from src.utils import configure_logging, ensure_result_dirs, project_root, resolve_from_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="../msc-project/database_preprocessed.json")
    parser.add_argument("--mvrrae-project", default="../msc-project")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-run", action="store_true")
    mode.add_argument("--quick-test", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--inspect-only", action="store_true")
    stage.add_argument("--train-only", action="store_true")
    stage.add_argument("--optimize-only", action="store_true")
    stage.add_argument("--evaluate-only", action="store_true")
    stage.add_argument("--compare-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = project_root()
    paths = ensure_result_dirs(root)
    configure_logging(paths["logs"] / "pipeline.log")
    mode = "quick" if args.quick_test else "full"
    stage = "all"
    for argument, name in (
        ("inspect_only", "inspect"),
        ("train_only", "train"),
        ("optimize_only", "optimize"),
        ("evaluate_only", "evaluate"),
        ("compare_only", "compare"),
    ):
        if getattr(args, argument):
            stage = name
            break
    metadata = run_pipeline(
        resolve_from_root(args.data, root),
        resolve_from_root(args.mvrrae_project, root),
        resolve_from_root(args.config, root),
        args.seed,
        mode,
        stage,
    )
    print("\nFINAL CONCISE REPORT")
    print(json.dumps(metadata, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
