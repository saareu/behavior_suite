"""Re-accept existing S3 tracking so that stray headstage points are blanked.

Some sessions were accepted before S3 acceptance started blanking headstage points on
the non-implanted track. Those points make S6 treat the implanted mouse as ambiguous
and drop most headstage features. For each session this copies the accepted S3 run into
a new run folder, accepts it with the app's current acceptance, requires that only the
stray headstage points changed, publishes new S4 and S6-S9 runs (S5 is reused, focal
v1), and exports a checked legacy_framewise_v2 CSV. Existing runs are never changed.

Only use this for sessions whose stray points were checked not to be identity swaps.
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
import yaml
from export_existing_sessions_v2 import export_session, rerun_from_s7
from import_legacy_sessions import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    LegacyImportError,
    _iso_now,
    _require,
    _sha256,
    load_import_config,
)

from combined_features.runner import CombinedFeaturesRequest, run_combined_feature_extraction
from pose_finalization.accepted_s3 import find_latest_accepted_s3_run, validate_accepted_s3_run
from pose_finalization.runner import PoseFinalizationRequest, run_pose_finalization
from tracking_correction.contracts import ACCEPTANCE_NOT_ACCEPTED
from tracking_correction.review import accept_tracking_result, load_review_session

RUN_PURPOSE = "stray_headstage_repair"
COPIED_FILES = (
    "automatic_tracked_pose.parquet",
    "machine_corrections.json",
    "manual_corrections.json",
    "processing_log.txt",
    "working_tracked_pose.parquet",
)
KEYS = ["frame", "track", "node"]
BLANKED_COLUMNS = {"x", "y", "point_score", "score", "was_node_blanked"}


def _replace_text(value: Any, old: str, new: str) -> Any:
    """Replace ``old`` in every string of a nested JSON-like value."""

    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {key: _replace_text(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_text(item, old, new) for item in value]
    return value


def copy_s3_run(
    source: Path,
    timestamp: str,
    purpose: str = RUN_PURPOSE,
    reason: str = "Blank headstage points on the non-implanted track.",
) -> Path:
    """Copy an accepted S3 run into a new, not yet accepted run folder."""

    old_id = source.name
    new_id = f"{old_id.rsplit('__', 1)[0]}__{timestamp}"
    target = source.with_name(new_id)
    target.mkdir(exist_ok=False)
    for name in COPIED_FILES:
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)
    origin = {
        "reaccepted_from_run_id": old_id,
        "source_tracked_pose_sha256": _sha256(source / "tracked_pose.parquet"),
        "reason": reason,
    }
    meta = json.loads((source / "run_meta.json").read_text(encoding="utf-8"))
    settings = yaml.safe_load((source / "settings_used.yaml").read_text(encoding="utf-8"))
    for payload in (meta, settings):
        payload.pop("acceptance", None)
        payload["acceptance_state"] = ACCEPTANCE_NOT_ACCEPTED
    meta = _replace_text(meta, old_id, new_id)
    meta["outputs"].pop("tracked_pose_parquet", None)
    meta["created_at"] = meta["completed_at"] = _iso_now()
    meta["run_purpose"] = purpose
    for payload in (meta, settings):
        payload[purpose] = dict(origin)
    (target / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (target / "settings_used.yaml").write_text(
        yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return target


def check_only_stray_headstage_changed(before: Path, after: Path, implanted: int = 0) -> int:
    """Require that acceptance blanked every stray headstage point and nothing else."""

    old = pd.read_parquet(before).sort_values(KEYS, ignore_index=True)
    new = pd.read_parquet(after).sort_values(KEYS, ignore_index=True)
    _require(not old.duplicated(KEYS).any(), "Tracked pose has repeated points.")
    _require(old[KEYS].equals(new[KEYS]), "Re-acceptance changed the rows of the tracked pose.")
    stray = (old["node"] == "headstage") & (old["track"] != implanted) & np.isfinite(old["x"])
    for column in old.columns:
        _require(column in new.columns, f"Re-acceptance dropped column {column}.")
        same = (old[column] == new[column]) | (old[column].isna() & new[column].isna())
        allowed = stray if column in BLANKED_COLUMNS else np.zeros(len(old), dtype=bool)
        _require(bool((same | allowed).all()), f"Re-acceptance changed other values of {column}.")
    _require(bool(new.loc[stray, ["x", "y"]].isna().all().all()), "Stray points remain.")
    return int(stray.sum())


def _latest_s5_used(session_root: Path) -> Path:
    runs = [p for p in (session_root / "combined_features").iterdir() if "__" in p.name]
    latest = max(runs, key=lambda path: path.name.rsplit("__", 1)[1])
    meta = json.loads((latest / "run_meta.json").read_text(encoding="utf-8"))
    return session_root / "blob_features" / str(meta["source_s5"]["run_id"])


def repair_session(session_root: Path, registry_root: Path, csv_path: Path) -> dict[str, Any]:
    """Publish the repaired run chain of one session and export its CSV."""

    _require(not csv_path.exists(), f"Final CSV already exists: {csv_path}")
    source = find_latest_accepted_s3_run(session_root)
    if source is None:
        raise LegacyImportError("No accepted S3 run.")
    old_pose = source.run_dir / "tracked_pose.parquet"
    old_digest = _sha256(old_pose)
    _require(
        _sha256(source.run_dir / "working_tracked_pose.parquet") == old_digest,
        "The accepted S3 run has unaccepted edits.",
    )
    s5_run = _latest_s5_used(session_root)
    s3_run = copy_s3_run(source.run_dir, datetime.now().strftime("%Y%m%dT%H%M%S"))
    accepted = accept_tracking_result(load_review_session(s3_run))
    validate_accepted_s3_run(s3_run)
    changed = check_only_stray_headstage_changed(old_pose, s3_run / "tracked_pose.parquet")
    _require(changed > 0, "The session has no stray headstage points.")
    _require(changed == accepted.non_implanted_headstage_blanked, "Blanked point counts differ.")
    _require(_sha256(old_pose) == old_digest, "The old S3 run changed.")
    latest = find_latest_accepted_s3_run(session_root)
    _require(latest is not None and latest.run_id == s3_run.name, "S4 ignores the new S3 run.")

    report = publish_downstream(session_root, s3_run, s5_run, registry_root, csv_path, RUN_PURPOSE)
    return {"headstage_points_blanked": changed, **report}


def publish_downstream(
    session_root: Path,
    s3_run: Path,
    s5_run: Path,
    registry_root: Path,
    csv_path: Path,
    purpose: str,
) -> dict[str, Any]:
    """Run S4 and S6-S9 (focal v1) from an accepted S3 run and export the CSV."""

    s4 = run_pose_finalization(
        PoseFinalizationRequest(session_root=session_root, s3_run_dir=s3_run, run_purpose=purpose)
    )
    _require(s4.success, f"S4 failed: {s4.error_message}")
    s6 = run_combined_feature_extraction(
        CombinedFeaturesRequest(
            session_root=session_root,
            s4_run_dir=s4.run_dir,
            s5_run_dir=s5_run,
            run_purpose=purpose,
        )
    )
    _require(s6.success, f"S6 failed: {s6.error_message}")
    package = rerun_from_s7(session_root, registry_root, Path(s6.run_dir), purpose)
    report = export_session(session_root, csv_path, None, package)
    return {
        "s3_run_id": s3_run.name,
        "s4_run_id": Path(s4.run_dir).name,
        "s5_run_id": s5_run.name,
        "s6_run_id": Path(s6.run_dir).name,
        **report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 1 when any session stopped."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Session folder names.")
    parser.add_argument("--sessions-root", type=Path, help="Parent folder of the sessions.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry-root", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args(argv)
    config = load_import_config(args.config)
    root = (args.sessions_root or config.default_output_root).resolve()
    failures = 0
    for name in args.sessions:
        try:
            csv_path = root / config.csv_dirname / f"{name}.csv"
            report = repair_session(root / name, args.registry_root.resolve(), csv_path)
            print(f"DONE {json.dumps(report)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one session must not hide the others
            failures += 1
            print(f"STOPPED {name}: {type(exc).__name__}: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
