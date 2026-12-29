"""The batch status script takes its sessions folder from the local paths file."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _hala_ri_batch_status import LOCAL_PATHS, default_parent  # noqa: E402


def test_default_parent_comes_from_local_file(tmp_path: Path) -> None:
    paths = tmp_path / "paths.yaml"
    paths.write_text(f"default_output_root: '{tmp_path / 'sessions'}'\n", encoding="utf-8")
    assert default_parent(paths) == tmp_path / "sessions"


def test_missing_or_unfilled_file_stops(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Local paths file not found"):
        default_parent(tmp_path / "absent.yaml")
    with pytest.raises(SystemExit, match="No absolute default_output_root"):
        default_parent(LOCAL_PATHS.with_name("import_paths.example.yaml"))
