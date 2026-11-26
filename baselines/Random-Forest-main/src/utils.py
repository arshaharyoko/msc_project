"""Shared filesystem, serialization, hashing, and reproducibility utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("rf_ingredient_optimizer")


def project_root() -> Path:
    """Return the independent Random Forest project root."""
    return Path(__file__).resolve().parents[1]


def resolve_from_root(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a user path relative to the project root without hardcoded drives."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (root or project_root()) / candidate
    return candidate.resolve()


def ensure_result_dirs(root: Path) -> dict[str, Path]:
    """Create and return the stable output directories required by the study."""
    paths = {
        "results": root / "results",
        "figures": root / "results" / "figures",
        "tables": root / "results" / "tables",
        "models": root / "results" / "models",
        "optimized": root / "results" / "optimized_formulations",
        "logs": root / "results" / "logs",
        "paper": root / "paper_outputs",
        "runs": root / "results" / "runs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def configure_logging(log_path: Path, verbose: bool = True) -> None:
    """Configure structured console and file logging."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a SHA-256 digest without loading a large file at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(value: Any) -> str:
    """Hash a JSON-compatible value using canonical serialization."""
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_id(index: int, record: dict[str, Any]) -> str:
    """Create a stable identifier because the source JSON has no identifier field."""
    identity = {
        "product": record.get("product"),
        "source": record.get("source"),
        "flag": record.get("flag"),
        "index": index,
    }
    return f"record_{index:04d}_{stable_json_hash(identity)[:10]}"


def slugify(value: str) -> str:
    """Return a filesystem- and column-safe name."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_").lower()
    return cleaned or "unnamed"


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for libraries used by this project."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV with stable line endings and no implicit index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def write_json(value: Any, path: Path) -> None:
    """Write human-readable JSON with support for NumPy and pathlib values."""

    def default(item: Any) -> Any:
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating,)):
            return float(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Cannot serialize {type(item)!r}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=default) + "\n",
        encoding="utf-8",
    )


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC execution timestamp."""
    return datetime.now(timezone.utc).isoformat()


def git_commit(path: Path) -> str | None:
    """Return the Git commit containing a path, or None outside a worktree."""
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Collect installed distribution versions without importing heavy packages."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def environment_metadata() -> dict[str, Any]:
    """Return reproducibility-relevant software and hardware metadata."""
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "operating_system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(
            [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "matplotlib",
                "seaborn",
                "joblib",
                "PyYAML",
                "pymoo",
            ]
        ),
    }
