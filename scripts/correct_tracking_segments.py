"""Correct approved identity-swap segments of one accepted S3 run in a new run.

The segments and edits come from a JSON file (raw video frames, inclusive). ``edit``
copies the accepted S3 run, applies the edits with the app's own editor, and requires
that exactly the listed points changed track. ``publish`` accepts that run (which also
clears headstage points left on the non-implanted track), runs S4 and S6-S9 with focal
v1, and exports a checked legacy_framewise_v2 CSV. Existing runs are never changed.

A later plan can start again from the same source run and name the ``previous_s3_run`` it
replaces. Its ``restored_headstage`` edits move headstage points, which acceptance would
clear, to the implanted track. They may only fill frames without an implanted headstage
point, and the result must equal the previous run everywhere else.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from import_legacy_sessions import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    LegacyImportError,
    _require,
    _sha256,
    load_import_config,
)
from repair_stray_headstage import (
    KEYS,
    _latest_s5_used,
    check_only_stray_headstage_changed,
    copy_s3_run,
    publish_downstream,
)

from pose_finalization.accepted_s3 import find_latest_accepted_s3_run, validate_accepted_s3_run
from tracking_correction.review import accept_tracking_result, load_review_session

RUN_PURPOSE = "segment_correction"
REASON = "Correct approved identity-swap segments."
BODY = ("neck", "nose", "spine_base", "tail_base")


def planned_moves(pose: pd.DataFrame, plan: dict[str, Any]) -> pd.Series:
    """Mark the rows of ``pose`` whose track must change."""

    offset = int(plan["raw_minus_prepared"])
    raw = pose["frame"] + offset
    move = pd.Series(False, index=pose.index)
    finite = np.isfinite(pose["x"])
    headstage = pose["node"] == "headstage"
    for segment in plan["segments"]:
        for edit in segment.get("edits", []):
            _require(
                segment["start"] <= edit["start"] <= edit["end"] <= segment["end"],
                f"An edit lies outside segment {segment['segment']}.",
            )
            inside = raw.between(edit["start"], edit["end"])
            if edit["action"] == "swap_identities":
                stray = inside & headstage & finite & (pose["track"] == 1)
                both = set(pose.loc[stray, "frame"]) & set(
                    pose.loc[inside & headstage & finite & (pose["track"] == 0), "frame"]
                )
                _require(not both, "A swapped frame has two headstage points.")
                rows = (inside & pose["node"].isin(BODY)) | stray
            else:
                rows = inside & (pose["node"] == edit["node"])
            _require(not (move & rows).any(), "Two edits touch the same point.")
            move |= rows
    for edit in restored_headstage_edits(plan):
        rows = raw.between(edit["start"], edit["end"]) & headstage
        own = rows & finite & (pose["track"] == 0)
        stray = rows & finite & (pose["track"] == 1)
        _require(not own.any(), "A headstage point would be overwritten.")
        _require(
            int(stray.sum()) == edit["end"] - edit["start"] + 1,
            "A frame has no headstage point to move.",
        )
        _require(not (move & rows).any(), "Two edits touch the same point.")
        move |= rows
    return move


def all_edits(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """List every edit of a plan in the order in which it is applied."""

    edits = [edit for segment in plan["segments"] for edit in segment.get("edits", [])]
    return edits + restored_headstage_edits(plan)


def restored_headstage_edits(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn the ``restored_headstage`` frame ranges of a plan into editor actions."""

    return [
        {"action": "swap_node", "node": "headstage", "start": start, "end": end}
        for start, end in plan.get("restored_headstage", [])
    ]


def check_only_headstage_restored(
    previous: pd.DataFrame, after: pd.DataFrame, plan: dict[str, Any]
) -> int:
    """Require that ``after`` is ``previous`` plus the planned implanted headstage points."""

    old, new = (frame.sort_values(KEYS, ignore_index=True) for frame in (previous, after))
    points = [frame[np.isfinite(frame["x"])].set_index(KEYS) for frame in (old, new)]
    added = points[1].index.difference(points[0].index)
    offset = int(plan["raw_minus_prepared"])
    frames = {
        frame - offset
        for edit in restored_headstage_edits(plan)
        for frame in range(edit["start"], edit["end"] + 1)
    }
    _require(
        set(added) == {(frame, 0, "headstage") for frame in frames},
        "The added points differ from the planned headstage points.",
    )
    _require(
        points[0].equals(points[1].loc[points[0].index, points[0].columns]),
        "A point of the previous run changed.",
    )
    return len(added)


def check_only_planned_moves(before: pd.DataFrame, after: pd.DataFrame, move: pd.Series) -> int:
    """Require that ``after`` is ``before`` with only the marked rows on the other track."""

    expected = before.copy()
    expected.loc[move, "track"] = 1 - expected.loc[move, "track"]
    points = [frame[np.isfinite(frame["x"])] for frame in (expected, after)]
    left, right = (frame.sort_values(KEYS, ignore_index=True) for frame in points)
    _require(not left.duplicated(KEYS).any(), "The plan puts two points in one place.")
    _require(left.equals(right[left.columns]), "The edited pose differs from the plan.")
    order = ["frame", "node", "x_raw", "y_raw", "x", "y"]
    old, new = (
        frame.drop(columns="track").sort_values(order, ignore_index=True)
        for frame in (before, after)
    )
    _require(old.equals(new[old.columns]), "The edit changed something other than tracks.")
    return int((move & np.isfinite(before["x"])).sum())


def edit_session(session_root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Create the corrected, not yet accepted S3 run."""

    latest = find_latest_accepted_s3_run(session_root)
    if latest is None:
        raise LegacyImportError("No accepted S3 run.")
    expected = plan.get("previous_s3_run", plan["source_s3_run"])
    _require(latest.run_id == expected, f"Unexpected S3 run {latest.run_id}.")
    source = session_root / "tracking_correction" / plan["source_s3_run"]
    old_pose = source / "tracked_pose.parquet"
    old_digest = _sha256(old_pose)
    _require(
        _sha256(source / "working_tracked_pose.parquet") == old_digest,
        "The accepted S3 run has unaccepted edits.",
    )
    before = pd.read_parquet(old_pose)
    move = planned_moves(before, plan)
    run = copy_s3_run(source, datetime.now().strftime("%Y%m%dT%H%M%S"), RUN_PURPOSE, REASON)
    session = load_review_session(run)
    offset = int(plan["raw_minus_prepared"])
    for edit in all_edits(plan):
        start, end = edit["start"] - offset, edit["end"] - offset
        if edit["action"] == "swap_identities":
            session.swap_identities(start, end)
        else:
            session.swap_node(edit["node"], start, end)
    session.flush_working_pose_persistence()
    after = pd.read_parquet(run / "working_tracked_pose.parquet")
    moved = check_only_planned_moves(before, after, move)
    meta_path = run / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[RUN_PURPOSE]["segments"] = plan["segments"]
    for key in ("previous_s3_run", "restored_headstage"):
        if key in plan:
            meta[RUN_PURPOSE][key] = plan[key]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _require(_sha256(old_pose) == old_digest, "The old S3 run changed.")
    return {"s3_run_id": run.name, "points_moved": moved}


def publish_session(
    session_root: Path,
    plan: dict[str, Any],
    run: Path,
    registry_root: Path,
    csv_path: Path,
    superseded_dir: Path | None = None,
) -> dict[str, Any]:
    """Accept the corrected S3 run and publish everything that depends on it.

    An existing final CSV is kept in ``superseded_dir``; without it the session stops.
    """

    kept = superseded_dir / csv_path.name if superseded_dir and csv_path.exists() else None
    _require(kept is not None or not csv_path.exists(), f"Final CSV already exists: {csv_path}")
    _require(kept is None or not kept.exists(), f"Superseded CSV already exists: {kept}")
    source = session_root / "tracking_correction" / plan["source_s3_run"]
    before = pd.read_parquet(source / "tracked_pose.parquet")
    working = run / "working_tracked_pose.parquet"
    edited = run / "edited_before_acceptance.parquet"
    moved = check_only_planned_moves(before, pd.read_parquet(working), planned_moves(before, plan))
    s5_run = _latest_s5_used(session_root)
    edited.write_bytes(working.read_bytes())
    try:
        accepted = accept_tracking_result(load_review_session(run))
        blanked = check_only_stray_headstage_changed(edited, run / "tracked_pose.parquet")
    finally:
        edited.unlink()
    _require(blanked == accepted.non_implanted_headstage_blanked, "Blanked counts differ.")
    validate_accepted_s3_run(run)
    latest = find_latest_accepted_s3_run(session_root)
    _require(latest is not None and latest.run_id == run.name, "S4 ignores the new S3 run.")
    counts = {"points_moved": moved, "headstage_points_blanked": blanked}
    if "previous_s3_run" in plan:
        previous = run.with_name(plan["previous_s3_run"]) / "tracked_pose.parquet"
        counts["headstage_points_restored"] = check_only_headstage_restored(
            pd.read_parquet(previous), pd.read_parquet(run / "tracked_pose.parquet"), plan
        )
    if kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(csv_path, kept)
    try:
        report = publish_downstream(session_root, run, s5_run, registry_root, csv_path, RUN_PURPOSE)
    except Exception:
        if kept is not None and not csv_path.exists():
            shutil.move(kept, csv_path)
        raise
    return {**counts, **report}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 1 when the session stopped."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("edit", "publish"))
    parser.add_argument("session")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--s3-run", help="Corrected S3 run id; needed by publish.")
    parser.add_argument("--superseded-dir", type=Path, help="Where to keep a replaced final CSV.")
    parser.add_argument("--registry-root", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args(argv)
    config = load_import_config(DEFAULT_CONFIG)
    root = config.default_output_root.resolve()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))["sessions"][args.session]
    session_root = root / args.session
    try:
        if args.step == "edit":
            report = edit_session(session_root, plan)
        else:
            _require(bool(args.s3_run), "publish needs --s3-run.")
            report = publish_session(
                session_root,
                plan,
                session_root / "tracking_correction" / args.s3_run,
                args.registry_root.resolve(),
                root / config.csv_dirname / f"{args.session}.csv",
                args.superseded_dir,
            )
    except Exception as exc:  # noqa: BLE001 - reported as a stop
        print(f"STOPPED {args.session}: {type(exc).__name__}: {exc}", flush=True)
        return 1
    print(f"DONE {args.session} {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
