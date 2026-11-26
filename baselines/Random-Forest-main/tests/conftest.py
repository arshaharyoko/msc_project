from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def toy_json() -> Path:
    """Use a checked-in fixture because the host's pytest temp root is inaccessible."""
    return Path(__file__).parent / "fixtures" / "toy_database.json"
