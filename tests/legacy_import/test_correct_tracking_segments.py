"""Tests for the approved segment corrections of existing S3 runs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import correct_tracking_segments as correct  # noqa: E402
from import_legacy_sessions import LegacyImportError  # noqa: E402

from tracking_correction.manual_edits import apply_swap_identities, apply_swap_node  # noqa: E402


def _pose() -> pd.DataFrame:
    rows = [
        (frame, track, node, 10.0 * track + frame, 1.0, 10.0 * track + frame, 1.0, 0.9)
        for frame in range(4)
        for track in (0, 1)
        for node in ("headstage", "neck", "nose")
        if not (node == "headstage" and track == 0) and not (node == "nose" and track == 1)
    ]
    columns = ["frame", "track", "node", "x", "y", "x_raw", "y_raw", "point_score"]
    return pd.DataFrame(rows, columns=columns)


def _plan(*edits: dict[str, object]) -> dict[str, object]:
    segments = [
        {"segment": 1, "start": 101, "end": 102, "edits": list(edits)},
        {"segment": 2, "start": 103, "end": 103},
    ]
    return {"raw_minus_prepared": 100, "segments": segments}


def test_plan_matches_the_app_editor() -> None:
    pose = _pose()
    swap = {"action": "swap_identities", "start": 101, "end": 101}
    node = {"action": "swap_node", "node": "nose", "start": 102, "end": 102}
    move = correct.planned_moves(pose, _plan(swap, node))
    after = apply_swap_identities(pose, start_frame=1, end_frame=1)
    after = apply_swap_node(after, node="nose", start_frame=2, end_frame=2)
    # frame 1: both necks, one nose, and the headstage that joins track 0; frame 2: one nose
    assert correct.check_only_planned_moves(pose, after, move) == 5


def test_any_other_change_is_refused() -> None:
    pose = _pose()
    node = {"action": "swap_node", "node": "nose", "start": 102, "end": 102}
    move = correct.planned_moves(pose, _plan(node))
    good = apply_swap_node(pose, node="nose", start_frame=2, end_frame=2)
    with pytest.raises(LegacyImportError, match="differs from the plan"):
        correct.check_only_planned_moves(
            pose, apply_swap_node(good, node="nose", start_frame=3, end_frame=3), move
        )
    shifted = good.copy()
    shifted.loc[0, "point_score"] = 0.1
    with pytest.raises(LegacyImportError, match="differs from the plan"):
        correct.check_only_planned_moves(pose, shifted, move)


def test_edits_must_stay_inside_their_segment_and_not_overlap() -> None:
    pose = _pose()
    node = {"action": "swap_node", "node": "nose", "start": 102, "end": 103}
    with pytest.raises(LegacyImportError, match="outside segment"):
        correct.planned_moves(pose, _plan(node))
    once = {"action": "swap_node", "node": "nose", "start": 101, "end": 101}
    with pytest.raises(LegacyImportError, match="same point"):
        correct.planned_moves(pose, _plan(once, dict(once)))


def _restore(*ranges: tuple[int, int]) -> dict[str, object]:
    return {"raw_minus_prepared": 100, "segments": [], "restored_headstage": list(ranges)}


def _accept(pose: pd.DataFrame) -> pd.DataFrame:
    pose = pose.copy()
    stray = (pose["node"] == "headstage") & (pose["track"] == 1)
    pose.loc[stray, ["x", "y", "point_score"]] = float("nan")
    return pose


def test_restored_headstage_only_fills_the_planned_frames() -> None:
    pose = _pose()
    plan = _restore((101, 102))
    after = apply_swap_node(pose, node="headstage", start_frame=1, end_frame=2)
    move = correct.planned_moves(pose, plan)
    assert correct.check_only_planned_moves(pose, after, move) == 2
    assert correct.check_only_headstage_restored(_accept(pose), _accept(after), plan) == 2
    with pytest.raises(LegacyImportError, match="added points differ"):
        correct.check_only_headstage_restored(_accept(pose), _accept(after), _restore((101, 101)))
    changed = _accept(after)
    changed.loc[(changed["node"] == "nose") & (changed["frame"] == 3), "x"] += 1
    with pytest.raises(LegacyImportError, match="previous run changed"):
        correct.check_only_headstage_restored(_accept(pose), changed, plan)


def test_restored_headstage_never_overwrites_a_point() -> None:
    pose = _pose()
    own = pose[(pose["node"] == "headstage") & (pose["frame"] == 1)].assign(track=0)
    both = pd.concat([pose, own], ignore_index=True)
    with pytest.raises(LegacyImportError, match="overwritten"):
        correct.planned_moves(both, _restore((101, 102)))
    with pytest.raises(LegacyImportError, match="no headstage point to move"):
        correct.planned_moves(_accept(pose), _restore((101, 102)))
