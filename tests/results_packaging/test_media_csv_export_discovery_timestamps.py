"""Regression: mixed naive/aware export created_at sorting in discovery."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from results_packaging.contracts import RUN_META_FILENAME, STATUS_COMPLETED
from results_packaging.media_csv_export.contracts import (
    JOB_KIND_CSV,
    JOB_KIND_MEDIA,
    RESULTS_EXPORTS_DIRNAME,
)
from results_packaging.media_csv_export.discovery import (
    _NAIVE_EXPORT_CREATED_AT_TZ,
    _parse_created_at_for_sort,
    summarize_export_project,
)
from results_packaging.run_discovery import ResultsPackageProjectSummary
from ui.controllers.results_packaging_controller import ResultsPackagingController

# Explicit deterministic zone for assertions (must match discovery policy).
_LAB_TZ = ZoneInfo("Asia/Jerusalem")
assert _LAB_TZ is _NAIVE_EXPORT_CREATED_AT_TZ


def _write_export_job(
    exports_root: Path,
    *,
    export_job_id: str,
    created_at: str | None,
    job_kind: str = JOB_KIND_CSV,
) -> Path:
    job_dir = exports_root / export_job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {
        "export_job_id": export_job_id,
        "job_kind": job_kind,
        "status": STATUS_COMPLETED,
    }
    if created_at is not None:
        meta["created_at"] = created_at
    (job_dir / RUN_META_FILENAME).write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return job_dir


def _session_with_exports(
    tmp_path: Path, jobs: list[tuple[str, str | None, str]]
) -> Path:
    session = tmp_path / "session"
    exports = session / RESULTS_EXPORTS_DIRNAME
    exports.mkdir(parents=True)
    for export_job_id, created_at, job_kind in jobs:
        _write_export_job(
            exports,
            export_job_id=export_job_id,
            created_at=created_at,
            job_kind=job_kind,
        )
    return session


def test_parse_created_at_supports_z_offsets_naive_and_sentinels() -> None:
    assert _parse_created_at_for_sort("2026-11-09T12:00:00Z") == datetime(
        2026, 11, 9, 12, 0, 0, tzinfo=UTC
    )
    assert _parse_created_at_for_sort("2026-11-09T07:00:00-05:00") == datetime(
        2026, 11, 9, 12, 0, 0, tzinfo=UTC
    )
    naive_utc = _parse_created_at_for_sort("2026-11-09T14:00:00")
    expected_naive = datetime(2026, 11, 9, 14, 0, 0, tzinfo=_LAB_TZ).astimezone(UTC)
    assert naive_utc == expected_naive
    assert naive_utc.tzinfo is not None
    assert _parse_created_at_for_sort(None) == datetime.min.replace(tzinfo=UTC)
    assert _parse_created_at_for_sort("") == datetime.min.replace(tzinfo=UTC)
    assert _parse_created_at_for_sort("   ") == datetime.min.replace(tzinfo=UTC)
    assert _parse_created_at_for_sort("not-a-timestamp") == datetime.min.replace(
        tzinfo=UTC
    )


def test_mixed_z_and_naive_timestamps_sort_chronologically_utc(tmp_path: Path) -> None:
    """Naive Asia/Jerusalem wall clock vs Z: strip-tz ordering would reverse."""
    # Naive 13:40 Israel = 11:40 UTC; Z 12:47 UTC is chronologically newer.
    # Wall-clock strip would rank naive (13:40) above Z (12:47) — wrong.
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__naive", "2026-11-09T13:40:24", JOB_KIND_CSV),
            ("csv_export__z", "2026-11-09T12:47:19Z", JOB_KIND_CSV),
        ],
    )
    summary = summarize_export_project(session)
    assert [j.export_job_id for j in summary.jobs] == [
        "csv_export__z",
        "csv_export__naive",
    ]


def test_mixed_explicit_timezone_offsets_sort_by_utc_instant(tmp_path: Path) -> None:
    # Strip-tz would order by wall clock 10:00 then 12:00 (east first when reverse).
    # UTC chronological newest-first: -05:00 10:00 → 15:00 UTC beats +00:00 12:00.
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__east", "2026-11-09T12:00:00+00:00", JOB_KIND_CSV),
            ("csv_export__west", "2026-11-09T10:00:00-05:00", JOB_KIND_CSV),
        ],
    )
    summary = summarize_export_project(session)
    assert [j.export_job_id for j in summary.jobs] == [
        "csv_export__west",
        "csv_export__east",
    ]


def test_missing_empty_and_malformed_timestamps_do_not_raise(tmp_path: Path) -> None:
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__ok", "2026-11-09T12:00:00Z", JOB_KIND_CSV),
            ("csv_export__empty", "", JOB_KIND_CSV),
            ("csv_export__bad", "yesterday", JOB_KIND_CSV),
            ("media_export__none", None, JOB_KIND_MEDIA),
        ],
    )
    # Omit created_at key entirely for media job (None → key not written).
    none_meta = json.loads(
        (
            session
            / RESULTS_EXPORTS_DIRNAME
            / "media_export__none"
            / RUN_META_FILENAME
        ).read_text(encoding="utf-8")
    )
    assert "created_at" not in none_meta

    summary = summarize_export_project(session)
    ids = [j.export_job_id for j in summary.jobs]
    assert ids[0] == "csv_export__ok"
    assert set(ids[1:]) == {
        "csv_export__bad",
        "csv_export__empty",
        "media_export__none",
    }
    # Deterministic tie-break among sentinel timestamps.
    assert ids[1:] == sorted(ids[1:], reverse=True)


def test_deterministic_tie_break_on_equal_timestamps(tmp_path: Path) -> None:
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__b", "2026-11-09T12:00:00Z", JOB_KIND_CSV),
            ("csv_export__a", "2026-11-09T12:00:00Z", JOB_KIND_CSV),
            ("csv_export__c", "2026-11-09T12:00:00Z", JOB_KIND_CSV),
        ],
    )
    summary = summarize_export_project(session)
    assert [j.export_job_id for j in summary.jobs] == [
        "csv_export__c",
        "csv_export__b",
        "csv_export__a",
    ]


def test_mixed_tree_newest_first_matches_jerusalem_policy(tmp_path: Path) -> None:
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__20261102T210102", "2026-11-02T21:01:02Z", JOB_KIND_CSV),
            ("csv_export__20261109T124719", "2026-11-09T12:47:19Z", JOB_KIND_CSV),
            ("csv_export__20261109T134024", "2026-11-09T13:40:24", JOB_KIND_CSV),
            ("csv_export__20261109T170243", "2026-11-09T17:02:43Z", JOB_KIND_CSV),
            (
                "media_export__20261109T134118",
                "2026-11-09T13:41:18",
                JOB_KIND_MEDIA,
            ),
        ],
    )
    summary = summarize_export_project(session)
    assert [j.export_job_id for j in summary.jobs] == [
        "csv_export__20261109T170243",  # 17:02:43Z
        "csv_export__20261109T124719",  # 12:47:19Z
        "media_export__20261109T134118",  # 13:41:18 Asia/Jerusalem → 11:41:18Z
        "csv_export__20261109T134024",  # 13:40:24 Asia/Jerusalem → 11:40:24Z
        "csv_export__20261102T210102",  # 2026-11-02T21:01:02Z
    ]


def test_controller_collect_discovery_snapshot_mixed_export_metadata(
    tmp_path: Path,
) -> None:
    session = _session_with_exports(
        tmp_path,
        [
            ("csv_export__z", "2026-11-09T12:47:19Z", JOB_KIND_CSV),
            ("csv_export__naive", "2026-11-09T13:40:24", JOB_KIND_CSV),
        ],
    )
    empty_s9 = ResultsPackageProjectSummary(
        session_root=session.resolve(),
        results_package_present=False,
        runs=(),
        eligible_s8_available=False,
        no_s8_reason="test stub",
    )
    controller = ResultsPackagingController()
    controller.state.session_root = session.resolve()
    identity = controller.begin_discovery()
    with (
        patch(
            "ui.controllers.results_packaging_controller.summarize_behavioral_arbitration_project",
            return_value=type("S8", (), {"runs": ()})(),
        ),
        patch(
            "ui.controllers.results_packaging_controller.summarize_results_package_project",
            return_value=empty_s9,
        ),
    ):
        snapshot = controller.collect_discovery_snapshot(identity)
    assert snapshot.export_summary is not None
    assert [j.export_job_id for j in snapshot.export_summary.jobs] == [
        "csv_export__z",
        "csv_export__naive",
    ]
