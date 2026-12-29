"""Tests for the stray-headstage repair of existing S3 runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import repair_stray_headstage as repair  # noqa: E402
from import_legacy_sessions import LegacyImportError  # noqa: E402


def _pose() -> pd.DataFrame:
    rows = [
        (frame, track, node, float(frame + track), 1.0, 0.9, 0)
        for frame in range(3)
        for track in (0, 1)
        for node in ("headstage", "neck")
    ]
    columns = ["frame", "track", "node", "x", "y", "point_score", "was_node_blanked"]
    return pd.DataFrame(rows, columns=columns)


def _blank(pose: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    out = pose.copy()
    out.loc[mask, ["x", "y"]] = np.nan
    out.loc[mask, "point_score"] = 0.0
    out.loc[mask, "was_node_blanked"] = 1
    return out


def test_only_stray_headstage_points_may_change(tmp_path: Path) -> None:
    before, after = tmp_path / "before.parquet", tmp_path / "after.parquet"
    pose = _pose()
    pose.to_parquet(before)
    stray = (pose["node"] == "headstage") & (pose["track"] == 1)
    good = _blank(pose, stray)
    good.to_parquet(after)
    assert repair.check_only_stray_headstage_changed(before, after) == 3

    moved = good.copy()
    moved.loc[moved["node"] == "neck", "x"] += 0.1
    moved.to_parquet(after)
    with pytest.raises(LegacyImportError, match="changed other values of x"):
        repair.check_only_stray_headstage_changed(before, after)

    _blank(pose, stray & (pose["frame"] > 0)).to_parquet(after)
    with pytest.raises(LegacyImportError, match="Stray points remain"):
        repair.check_only_stray_headstage_changed(before, after)

    good.iloc[1:].to_parquet(after)
    with pytest.raises(LegacyImportError, match="changed the rows"):
        repair.check_only_stray_headstage_changed(before, after)


def test_copy_is_a_new_unaccepted_run_and_leaves_the_source(tmp_path: Path) -> None:
    source = tmp_path / "profile__20260101T000000"
    source.mkdir()
    for name in ("working_tracked_pose.parquet", "tracked_pose.parquet"):
        _pose().to_parquet(source / name)
    meta = {
        "run_id": source.name,
        "acceptance_state": "accepted",
        "acceptance": {"accepted_at": "then"},
        "outputs": {"working": f"X\\{source.name}\\w", "tracked_pose_parquet": "old"},
    }
    (source / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (source / "settings_used.yaml").write_text("acceptance_state: accepted\n", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    target = repair.copy_s3_run(source, "20260202T000000")

    assert target.name == "profile__20260202T000000"
    assert not (target / "tracked_pose.parquet").exists()
    new = json.loads((target / "run_meta.json").read_text(encoding="utf-8"))
    assert new["run_id"] == target.name
    assert new["acceptance_state"] == "not_accepted"
    assert "acceptance" not in new
    assert new["outputs"] == {"working": f"X\\{target.name}\\w"}
    assert new[repair.RUN_PURPOSE]["reaccepted_from_run_id"] == source.name
    settings = yaml.safe_load((target / "settings_used.yaml").read_text(encoding="utf-8"))
    assert settings["acceptance_state"] == "not_accepted"
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    with pytest.raises(FileExistsError):
        repair.copy_s3_run(source, "20260202T000000")
