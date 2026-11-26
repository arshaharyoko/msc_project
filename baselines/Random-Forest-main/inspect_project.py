"""Run the mandatory pre-model inspection stage."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.project_inspector import inspect_mvrrae_project
from src.schema_inspector import inspect_dataset
from src.utils import configure_logging, ensure_result_dirs, project_root, resolve_from_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="../msc-project/database_preprocessed.json")
    parser.add_argument("--mvrrae-project", default="../msc-project")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = project_root()
    paths = ensure_result_dirs(root)
    configure_logging(paths["logs"] / "pipeline.log")
    data_path = resolve_from_root(args.data, root)
    mvrrae_path = resolve_from_root(args.mvrrae_project, root)
    inspect_mvrrae_project(mvrrae_path, paths["tables"])
    task = inspect_dataset(data_path, paths["tables"])
    print(f"Inspection complete: {paths['tables']}")
    print(f"Detected task: {task['scientific_task']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
