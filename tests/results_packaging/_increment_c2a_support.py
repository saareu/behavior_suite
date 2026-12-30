"""Disposable Session E helpers for Increment C.2a S9 export authorization."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from tests.ui._increment_c1_support import (
    copy_production_session,
    hide_file,
    restore_hidden,
    restored,
    same_size_preserved_mtime,
    supersede_s3,
)
from tests.ui.test_increment_b_final_safety import _LAB_SESSION

S3_ID = "current_lab_two_mouse_headstage_v1__20260919T181948"
S4_ID = "pose_finalization__20261025T173206"
S6_ID = "combined_features__20261025T173244"
S8_ID = "behavioral_arbitration__20261028T133953"
S9_ID = "results_package__20261028T181714"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lab_export_sentinels() -> dict[str, str]:
    return {
        "s3": sha256(_LAB_SESSION / "tracking_correction" / S3_ID / "run_meta.json"),
        "s4": sha256(_LAB_SESSION / "pose_finalization" / S4_ID / "final_pose.parquet"),
        "s9": sha256(_LAB_SESSION / "results_package" / S9_ID / "run_meta.json"),
        "s8_states": sha256(
            _LAB_SESSION / "behavioral_arbitration" / S8_ID / "behavior_states.parquet"
        ),
        "sync": sha256(_LAB_SESSION / "preprocess" / "prepared_sync.npz"),
        "video": sha256(_LAB_SESSION / "preprocess" / "prepared_video.mp4"),
    }


def package_dir(session: Path) -> Path:
    return session / "results_package" / S9_ID


def session_export_paths(session: Path) -> dict[str, Path]:
    package = package_dir(session)
    return {
        "package": package,
        "s3_meta": session / "tracking_correction" / S3_ID / "run_meta.json",
        "s3_pose": session / "tracking_correction" / S3_ID / "tracked_pose.parquet",
        "s4_pose": session / "pose_finalization" / S4_ID / "final_pose.parquet",
        "s6_feat": session
        / "combined_features"
        / S6_ID
        / "dyadic_features_full.parquet",
        "s8_states": session
        / "behavioral_arbitration"
        / S8_ID
        / "behavior_states.parquet",
        "s8_bouts": session
        / "behavioral_arbitration"
        / S8_ID
        / "behavior_bouts.parquet",
        "package_bouts": package / "behavior_bouts.parquet",
        "package_sync": package / "sync_index.parquet",
        "package_meta": package / "run_meta.json",
        "prepared_sync": session / "preprocess" / "prepared_sync.npz",
        "prepared_video": session / "preprocess" / "prepared_video.mp4",
    }


def warm_export_discovery(session: Path) -> None:
    from results_packaging.media_csv_export.source import validate_package_for_export
    from results_packaging.publication import is_s9_run_eligible_for_downstream

    package = package_dir(session)
    assert is_s9_run_eligible_for_downstream(package)
    source = validate_package_for_export(
        package, require_video=False, allow_stale_source=False
    )
    assert source.currently_eligible


def export_job_status(job_dir: Path) -> str | None:
    meta_path = job_dir / "run_meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    status = meta.get("status")
    return str(status) if isinstance(status, str) else None


def newly_successful_export(job_dir: Path) -> bool:
    return export_job_status(job_dir) in {"completed", "completed_with_warnings"}


@contextmanager
def mutated(path: Path) -> Iterator[None]:
    with restored(path):
        same_size_preserved_mtime(path)
        yield


__all__ = [
    "S3_ID",
    "S4_ID",
    "S6_ID",
    "S8_ID",
    "S9_ID",
    "copy_production_session",
    "export_job_status",
    "hide_file",
    "lab_export_sentinels",
    "mutated",
    "newly_successful_export",
    "package_dir",
    "restore_hidden",
    "restored",
    "same_size_preserved_mtime",
    "session_export_paths",
    "supersede_s3",
    "warm_export_discovery",
]
