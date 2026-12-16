from __future__ import annotations

from pathlib import Path
import pytest


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    src_dir = tmp_path / "ml_pipeline"
    src_dir.mkdir(parents=True, exist_ok=True)
    return src_dir