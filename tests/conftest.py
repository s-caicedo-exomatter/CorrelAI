"""Shared pytest fixtures.

Integration tests need the unzipped hackathon packages. Point ``CORRAI_DATA``
at the folder that contains them (default: ``Data/`` in the repo).
"""
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CORRAI_DATA", REPO / "Data"))


def _has(sample_dir: str) -> bool:
    return DATA_ROOT.exists() and any(DATA_ROOT.glob(f"**/data/{sample_dir}"))


requires_data = pytest.mark.skipif(not _has("Brass"), reason="hackathon data not found (set CORRAI_DATA)")


@pytest.fixture(scope="session")
def data_root() -> Path:
    return DATA_ROOT
