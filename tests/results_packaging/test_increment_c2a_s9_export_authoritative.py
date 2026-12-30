"""Increment C.2a: S9 export and legacy CSV scientific authorization."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from results_packaging.legacy_framewise_csv.contracts import (
    LEGACY_FRAMEWISE_COLUMNS,
    LEGACY_FRAMEWISE_V2_ALIGNMENT_FILENAME,
    LEGACY_FRAMEWISE_V2_CSV_FILENAME,
    LegacyFramewiseEligibilityError,
    LegacyFramewiseSourceError,
)
from results_packaging.legacy_framewise_csv.publication import (
    publish_legacy_framewise_csv,
)
from results_packaging.legacy_framewise_csv.runner import (
    LegacyFramewiseExportRequest,
    run_legacy_framewise_csv_export,
)
from results_packaging.legacy_framewise_csv.source import (
    resolve_automated_legacy_framewise_source,
)
from results_packaging.media_csv_export.config import (
    CsvExportSettings,
    MediaExportSettings,
    SelectionSpec,
)
from results_packaging.media_csv_export.contracts import (
    CSV_EXPORT_FILENAME,
    EXPORT_ELIGIBLE,
    EXPORT_FAILED_OR_INCOMPLETE,
    EXPORT_INCOMPLETE,
    EXPORT_STALE_SOURCE,
    SELECTION_BOUT_ID_LIST,
    ExportSourceError,
)
from results_packaging.media_csv_export.discovery import (
    list_completed_export_jobs,
    reopen_export_job,
    summarize_export_project,
)
from results_packaging.media_csv_export.publication import (
    publish_csv_export,
    publish_media_export,
    retry_media_export_job,
)
from results_packaging.media_csv_export.runner import (
    CsvExportRequest,
    MediaExportRequest,
    retry_media_export,
    run_csv_export,
    run_media_export,
)
from results_packaging.media_csv_export.source import validate_package_for_export
from results_packaging.publication import is_s9_run_eligible_for_downstream
from tests.results_packaging._increment_c2a_support import (
    copy_production_session,
    export_job_status,
    hide_file,
    lab_export_sentinels,
    newly_successful_export,
    package_dir,
    restore_hidden,
    restored,
    same_size_preserved_mtime,
    session_export_paths,
    supersede_s3,
    warm_export_discovery,
)
from tests.ui.test_increment_b_final_safety import _LAB_SESSION

# Baseline scientific hashes captured from the accepted C.1 tree before C.2a
# edits, using the same Session E package and fixed job timestamps.
_BASELINE_BOUTS_SHA = "9f61aef08869ce2cf9d0464c888a07dcf23b202f9c97777857df91360155f1f6"
_BASELINE_V1_SHA = "043d9fc712b76db80f5b8284b95c3fd40fe3ecac2403d7a0f72c66e0611bb345"
_BASELINE_V2_SHA = "a28ef61f5fd8fbd3d5af562d4d79d1894cf4c32e38f8eb6a4af35b76f5aeef8d"
_BASELINE_V2_ALIGN_SHA = "03d2167b8d64c55dc58b10cf843edb8afe61cd0aa2d74f29cb4e7e167c146818"
_MEDIA_BOUT_ID = "behavioral_arbitration__20261028T133953__bout_00000538"


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = lab_export_sentinels()
    dest = tmp_path_factory.mktemp("pq5_c2a_export") / "session"
    copy_production_session(dest)
    yield dest
    assert lab_export_sentinels() == before


@pytest.fixture
def export_root(tmp_path: Path) -> Path:
    root = tmp_path / "exports"
    root.mkdir()
    return root


def _csv_bouts(session: Path, output_root: Path, timestamp: str) -> Any:
    return run_csv_export(
        CsvExportRequest(
            session_root=session,
            package_dir=package_dir(session),
            timestamp=timestamp,
            output_root=output_root,
            settings=CsvExportSettings(format_profile="package_bouts_automated"),
        )
    )


def _legacy(
    session: Path,
    output_root: Path,
    timestamp: str,
    profile: str,
) -> Any:
    return run_legacy_framewise_csv_export(
        LegacyFramewiseExportRequest(
            session_root=session,
            package_dir=package_dir(session),
            behavior_source_kind="automated_s8",
            format_profile=profile,
            timestamp=timestamp,
            output_root=output_root,
        )
    )


def _media(session: Path, output_root: Path, timestamp: str) -> Any:
    return run_media_export(
        MediaExportRequest(
            session_root=session,
            package_dir=package_dir(session),
            timestamp=timestamp,
            output_root=output_root,
            settings=MediaExportSettings(
                selection=SelectionSpec(
                    mode=SELECTION_BOUT_ID_LIST, bout_ids=(_MEDIA_BOUT_ID,)
                )
            ),
        )
    )


def _call_export(fn: Any) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - fail-closed export may raise
        return exc


def _assert_export_rejected(result: Any, job_dir: Path) -> None:
    if not isinstance(result, Exception):
        assert not bool(getattr(result, "success", False))
    assert not newly_successful_export(job_dir)


def test_valid_unchanged_exports_match_baseline_science(
    production_session: Path, export_root: Path
) -> None:
    clear_digest_cache()
    clear_validation_memo()
    warm_export_discovery(production_session)

    bouts = _csv_bouts(production_session, export_root, "20261229T000001")
    assert bouts.success, bouts.error_message
    assert bouts.n_rows == 609
    assert bouts.csv_path is not None
    assert sha256_file(bouts.csv_path) == _BASELINE_BOUTS_SHA
    table = pd.read_csv(bouts.csv_path)
    assert list(table["bout_id"]) == list(pd.read_csv(bouts.csv_path)["bout_id"])
    assert "focal_id" in table.columns
    assert "partner_id" in table.columns

    v1 = _legacy(production_session, export_root, "20261229T000002", "legacy_framewise_v1")
    assert v1.success, v1.error_message
    assert v1.n_rows == 36528
    assert v1.csv_path is not None
    assert sha256_file(v1.csv_path) == _BASELINE_V1_SHA
    v1_table = pd.read_csv(v1.csv_path)
    assert list(v1_table.columns) == list(LEGACY_FRAMEWISE_COLUMNS)

    v2 = _legacy(production_session, export_root, "20261229T000003", "legacy_framewise_v2")
    assert v2.success, v2.error_message
    assert v2.n_rows == 36239
    assert v2.csv_path is not None
    assert v2.csv_path.name == LEGACY_FRAMEWISE_V2_CSV_FILENAME
    assert sha256_file(v2.csv_path) == _BASELINE_V2_SHA
    align = v2.job_dir / LEGACY_FRAMEWISE_V2_ALIGNMENT_FILENAME
    assert sha256_file(align) == _BASELINE_V2_ALIGN_SHA
    v2_table = pd.read_csv(v2.csv_path)
    assert list(v2_table.columns) == list(LEGACY_FRAMEWISE_COLUMNS)

    media = _media(production_session, export_root, "20261229T000004")
    assert media.success, media.error_message
    assert media.n_selected == 1
    assert media.n_succeeded == 1
    clip_index = pd.read_parquet(media.clip_index_path)
    assert int(clip_index.iloc[0]["clip_frame_count"]) > 0
    assert float(clip_index.iloc[0]["clip_duration_sec"]) > 0


def sha256_file(path: Path) -> str:
    from tests.results_packaging._increment_c2a_support import sha256

    return sha256(path)


def test_c0_warm_cache_s3_supersession_fails_closed(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    clear_digest_cache()
    clear_validation_memo()
    warm_export_discovery(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        # Discovery summaries may remain historically warm.
        assert is_s9_run_eligible_for_downstream(paths["package"])
        result = _call_export(
            lambda: _csv_bouts(production_session, export_root, "20261229T000010")
        )
        _assert_export_rejected(
            result, export_root / "csv_export__20261229T000010"
        )
        v2 = _call_export(
            lambda: _legacy(
                production_session, export_root, "20261229T000011", "legacy_framewise_v2"
            )
        )
        _assert_export_rejected(v2, export_root / "csv_export__20261229T000011")
        media = _call_export(
            lambda: _media(production_session, export_root, "20261229T000012")
        )
        _assert_export_rejected(media, export_root / "media_export__20261229T000012")


def test_historical_inspection_still_opens_stale_package(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    completed = _csv_bouts(production_session, export_root, "20261229T000020")
    assert completed.success
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        inspected = validate_package_for_export(
            paths["package"], require_video=False, allow_stale_source=True
        )
        assert inspected.package_run_id
        reopened = reopen_export_job(completed.job_dir)
        assert reopened["status"] == "completed"
        assert completed.csv_path is not None and completed.csv_path.is_file()
        blocked = _call_export(
            lambda: _csv_bouts(production_session, export_root, "20261229T000021")
        )
        _assert_export_rejected(blocked, export_root / "csv_export__20261229T000021")


@pytest.mark.parametrize(
    ("label", "mutator"),
    [
        ("missing_s6", "hide_s6"),
        ("modified_s8_states", "mutate_s8_states"),
        ("changed_package_bouts", "mutate_package_bouts"),
        ("changed_s3_pose", "mutate_s3_pose"),
        ("changed_s4_pose", "mutate_s4_pose"),
        ("prepared_sync", "mutate_sync"),
    ],
)
def test_source_drift_fails_closed(
    production_session: Path,
    export_root: Path,
    label: str,
    mutator: str,
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    timestamp = {
        "missing_s6": "20261229T000030",
        "modified_s8_states": "20261229T000031",
        "changed_package_bouts": "20261229T000032",
        "changed_s3_pose": "20261229T000033",
        "changed_s4_pose": "20261229T000034",
        "prepared_sync": "20261229T000035",
    }[label]
    target_key = {
        "hide_s6": "s6_feat",
        "mutate_s8_states": "s8_states",
        "mutate_package_bouts": "package_bouts",
        "mutate_s3_pose": "s3_pose",
        "mutate_s4_pose": "s4_pose",
        "mutate_sync": "prepared_sync",
    }[mutator]
    target = paths[target_key]
    hidden: Path | None = None
    restore_cm = restored(target) if mutator != "hide_s6" else None
    try:
        if restore_cm is not None:
            restore_cm.__enter__()
        if mutator == "hide_s6":
            hidden = hide_file(target)
        else:
            same_size_preserved_mtime(target)
        bouts = _call_export(
            lambda: _csv_bouts(production_session, export_root, timestamp)
        )
        if mutator != "mutate_s4_pose":
            _assert_export_rejected(
                bouts, export_root / f"csv_export__{timestamp}"
            )
        if mutator in {"mutate_s3_pose", "hide_s6", "mutate_sync", "mutate_s8_states"}:
            v2 = _call_export(
                lambda: _legacy(
                    production_session,
                    export_root,
                    timestamp.replace("00003", "00013"),
                    "legacy_framewise_v2",
                )
            )
            _assert_export_rejected(
                v2, export_root / f"csv_export__{timestamp.replace('00003', '00013')}"
            )
        if mutator == "mutate_s4_pose":
            v1 = _call_export(
                lambda: _legacy(
                    production_session,
                    export_root,
                    timestamp.replace("00003", "00023"),
                    "legacy_framewise_v1",
                )
            )
            _assert_export_rejected(
                v1, export_root / f"csv_export__{timestamp.replace('00003', '00023')}"
            )
    finally:
        if hidden is not None:
            restore_hidden(target, hidden)
        if restore_cm is not None:
            restore_cm.__exit__(None, None, None)


def test_same_size_preserved_mtime_package_table_fails_closed(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    with restored(paths["package_bouts"]):
        same_size_preserved_mtime(paths["package_bouts"])
        result = _call_export(
            lambda: _csv_bouts(production_session, export_root, "20261229T000040")
        )
        _assert_export_rejected(result, export_root / "csv_export__20261229T000040")


def test_replacement_between_hash_and_parse_does_not_publish_sibling_science(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    original = paths["package_bouts"].read_bytes()
    swapped = {"done": False}

    real_validate = validate_package_for_export

    def _swap_after_validate(*args: Any, **kwargs: Any) -> Any:
        source = real_validate(*args, **kwargs)
        if not swapped["done"]:
            payload = bytearray(original)
            payload[-1] ^= 0x01
            paths["package_bouts"].write_bytes(bytes(payload))
            swapped["done"] = True
        return source

    with patch(
        "results_packaging.media_csv_export.runner.validate_package_for_export",
        side_effect=_swap_after_validate,
    ):
        result = _call_export(
            lambda: _csv_bouts(production_session, export_root, "20261229T000050")
        )
    paths["package_bouts"].write_bytes(original)
    assert swapped["done"]
    _assert_export_rejected(result, export_root / "csv_export__20261229T000050")


def test_replacement_followed_by_restoration_can_complete(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    original = paths["package_bouts"].read_bytes()
    stat = paths["package_bouts"].stat()

    from results_packaging.media_csv_export.csv_writer import (
        write_automated_bout_csv as real_write,
    )

    def _write_then_restore(path: Path | str, table: pd.DataFrame) -> Path:
        payload = bytearray(original)
        payload[-1] ^= 0x01
        paths["package_bouts"].write_bytes(bytes(payload))
        written = real_write(path, table)
        paths["package_bouts"].write_bytes(original)
        os.utime(
            paths["package_bouts"], ns=(stat.st_atime_ns, stat.st_mtime_ns)
        )
        return written

    with patch(
        "results_packaging.media_csv_export.publication.write_automated_bout_csv",
        side_effect=_write_then_restore,
    ):
        result = _csv_bouts(production_session, export_root, "20261229T000051")
    assert result.success, result.error_message
    assert result.csv_path is not None
    assert sha256_file(result.csv_path) != ""


def test_mutation_during_artifact_writing_fails_closed(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    from results_packaging.media_csv_export.csv_writer import (
        write_automated_bout_csv as real_write,
    )

    def _write_and_mutate(path: Path | str, table: pd.DataFrame) -> Path:
        written = real_write(path, table)
        same_size_preserved_mtime(paths["package_bouts"])
        return written

    with restored(paths["package_bouts"]):
        with patch(
            "results_packaging.media_csv_export.publication.write_automated_bout_csv",
            side_effect=_write_and_mutate,
        ):
            result = _call_export(
                lambda: _csv_bouts(production_session, export_root, "20261229T000052")
            )
        _assert_export_rejected(result, export_root / "csv_export__20261229T000052")
        status = export_job_status(export_root / "csv_export__20261229T000052")
        assert status in {None, "failed"}
        csv_path = export_root / "csv_export__20261229T000052" / CSV_EXPORT_FILENAME
        assert not csv_path.exists()


def test_mutation_immediately_before_completion_seal_fails_closed(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    from results_packaging.media_csv_export.source import (
        assert_source_unchanged as real_assert,
    )

    def _mutate_then_assert(*args: Any, **kwargs: Any) -> None:
        same_size_preserved_mtime(paths["package_meta"])
        return real_assert(*args, **kwargs)

    with restored(paths["package_meta"]):
        with patch(
            "results_packaging.media_csv_export.publication.assert_source_unchanged",
            side_effect=_mutate_then_assert,
        ):
            result = _call_export(
                lambda: _csv_bouts(production_session, export_root, "20261229T000053")
            )
        _assert_export_rejected(result, export_root / "csv_export__20261229T000053")


def test_supersession_during_export_fails_closed(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    from results_packaging.media_csv_export.csv_writer import (
        write_automated_bout_csv as real_write,
    )

    def _write_and_supersede(path: Path | str, table: pd.DataFrame) -> Path:
        written = real_write(path, table)
        supersede_s3(paths["s3_meta"])
        return written

    with restored(paths["s3_meta"]):
        with patch(
            "results_packaging.media_csv_export.publication.write_automated_bout_csv",
            side_effect=_write_and_supersede,
        ):
            result = _call_export(
                lambda: _csv_bouts(production_session, export_root, "20261229T000054")
            )
        _assert_export_rejected(result, export_root / "csv_export__20261229T000054")


def test_failure_cleanup_and_retry(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    warm_export_discovery(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        failed = _call_export(
            lambda: _csv_bouts(production_session, export_root, "20261229T000060")
        )
        _assert_export_rejected(failed, export_root / "csv_export__20261229T000060")
        failed_dir = export_root / "csv_export__20261229T000060"
        assert export_job_status(failed_dir) in {None, "failed"}
        csv_path = failed_dir / CSV_EXPORT_FILENAME
        assert not csv_path.exists()
    retry = _csv_bouts(production_session, export_root, "20261229T000061")
    assert retry.success, retry.error_message
    historical = export_root / "csv_export__20261229T000020"
    if historical.exists():
        assert export_job_status(historical) == "completed"


def test_direct_runner_and_headless_legacy_profiles(
    production_session: Path, export_root: Path
) -> None:
    warm_export_discovery(production_session)
    headless = run_csv_export(
        CsvExportRequest(
            session_root=production_session,
            package_dir=package_dir(production_session),
            timestamp="20261229T000070",
            output_root=export_root,
            settings=CsvExportSettings(format_profile="legacy_framewise_v2"),
        )
    )
    assert headless.success, headless.error_message
    assert headless.n_rows == 36239
    v1 = _legacy(
        production_session, export_root, "20261229T000071", "legacy_framewise_v1"
    )
    assert v1.success, v1.error_message


def test_export_performance_and_authoritative_cost(
    production_session: Path, export_root: Path
) -> None:
    from project.validation_policy import authoritative_validation_scope

    clear_digest_cache()
    clear_validation_memo()
    t0 = time.perf_counter()
    warm_export_discovery(production_session)
    warm_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    with authoritative_validation_scope():
        validate_package_for_export(
            package_dir(production_session),
            require_video=False,
            allow_stale_source=False,
        )
    auth_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = _csv_bouts(production_session, export_root, "20261229T000080")
    export_s = time.perf_counter() - t0
    assert result.success, result.error_message
    assert warm_s >= 0 and auth_s >= 0 and export_s >= 0
    evidence = {
        "warm_discovery_s": round(warm_s, 3),
        "authoritative_validation_s": round(auth_s, 3),
        "package_bouts_export_s": round(export_s, 3),
    }
    (export_root / "c2a_perf.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


# --- Final stale-source export policy -------------------------------------

_BOUTS = "package_bouts_automated"
_V1 = "legacy_framewise_v1"
_V2 = "legacy_framewise_v2"
_INELIGIBLE = "not currently eligible"
_REFUSED = "cannot authorize a new scientific export"
_MEDIA_PUB = "results_packaging.media_csv_export.publication"
_LEGACY_PUB = "results_packaging.legacy_framewise_csv.publication"


def _cold() -> None:
    clear_digest_cache()
    clear_validation_memo()


def _media_settings() -> MediaExportSettings:
    return MediaExportSettings(
        selection=SelectionSpec(mode=SELECTION_BOUT_ID_LIST, bout_ids=(_MEDIA_BOUT_ID,))
    )


def _override_request(
    kind: str, session: Path, output_root: Path, timestamp: str
) -> Any:
    common: dict[str, Any] = {
        "session_root": session,
        "package_dir": package_dir(session),
        "timestamp": timestamp,
        "output_root": output_root,
        "allow_stale_source": True,
    }
    if kind == "media":
        return lambda: run_media_export(
            MediaExportRequest(**common, settings=_media_settings())
        )
    if kind.startswith("csv:"):
        settings = CsvExportSettings(format_profile=kind.removeprefix("csv:"))
        return lambda: run_csv_export(CsvExportRequest(**common, settings=settings))
    return lambda: run_legacy_framewise_csv_export(
        LegacyFramewiseExportRequest(
            **common, behavior_source_kind="automated_s8", format_profile=kind
        )
    )


def _discovery_view(tmp_path: Path, *job_dirs: Path) -> Path:
    """Expose selected jobs to discovery without scanning every lab export."""

    view = tmp_path / "discovery_view"
    for job_dir in job_dirs:
        shutil.copytree(job_dir, view / "results_exports" / job_dir.name)
    return view


def _assert_not_classified_successful(tmp_path: Path, result: Any) -> None:
    assert not result.success
    assert result.status in {"failed", "incomplete"}
    for name in ("run_meta.json", "export_job_manifest.json", "qc.json"):
        payload = json.loads((result.job_dir / name).read_text(encoding="utf-8"))
        assert payload["status"] == result.status
    view = _discovery_view(tmp_path, result.job_dir)
    (job,) = summarize_export_project(view).jobs
    assert job.classification in {EXPORT_INCOMPLETE, EXPORT_FAILED_OR_INCOMPLETE}
    assert list_completed_export_jobs(view) == ()


def test_explicit_override_cannot_create_export_from_invalid_lineage(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    _cold()
    warm_export_discovery(production_session)
    kinds = ("media", f"csv:{_BOUTS}", f"csv:{_V1}", f"csv:{_V2}", _V1, _V2)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        for index, kind in enumerate(kinds):
            call = _override_request(
                kind, production_session, export_root, f"20261230T0001{index:02d}"
            )
            with pytest.raises(ExportSourceError, match=_INELIGIBLE) as caught:
                call()
            assert _REFUSED in str(caught.value)
    assert list(export_root.iterdir()) == []


def test_override_flag_on_eligible_source_keeps_seal_strict(
    production_session: Path, export_root: Path, tmp_path: Path
) -> None:
    paths = session_export_paths(production_session)

    def _supersede_while_writing(progress: Any) -> None:
        if progress.phase == "export":
            supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        result = run_csv_export(
            CsvExportRequest(
                session_root=production_session,
                package_dir=paths["package"],
                timestamp="20261230T000200",
                output_root=export_root,
                settings=CsvExportSettings(format_profile=_BOUTS),
                allow_stale_source=True,
            ),
            progress_callback=_supersede_while_writing,
        )
        assert _INELIGIBLE in str(result.error_message)
        assert result.csv_path is None and result.n_rows == 0
        assert not (result.job_dir / CSV_EXPORT_FILENAME).exists()
        _assert_not_classified_successful(tmp_path, result)


def test_direct_publication_rejects_inspection_and_outdated_snapshots(
    production_session: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    package = paths["package"]
    _cold()
    warm_export_discovery(production_session)
    outdated = validate_package_for_export(package, require_video=True)
    outdated_legacy = resolve_automated_legacy_framewise_source(
        session_root=production_session, package_dir=package, format_profile=_V1
    )
    common: dict[str, Any] = {
        "session_root": production_session,
        "timestamp": "20261230T000300",
        "output_root": export_root,
    }
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        _cold()
        inspected = validate_package_for_export(
            package, require_video=True, allow_stale_source=True
        )
        assert not inspected.currently_eligible
        forged = replace(
            inspected,
            currently_eligible=True,
            stale_warning=None,
            allow_stale_source=False,
        )
        for source in (inspected, forged, outdated):
            for profile in (_BOUTS, _V1, _V2):
                with pytest.raises(ExportSourceError, match=_INELIGIBLE):
                    publish_csv_export(
                        **common,
                        source=source,
                        settings=CsvExportSettings(format_profile=profile),
                    )
            with pytest.raises(ExportSourceError, match=_INELIGIBLE):
                publish_media_export(**common, source=source, settings=_media_settings())
        with pytest.raises(ExportSourceError, match=_INELIGIBLE):
            publish_legacy_framewise_csv(
                source=outdated_legacy,
                settings_snapshot={},
                format_profile=_V1,
                timestamp="20261230T000301",
                output_root=export_root,
            )

    # Missing S8 bouts invalidate the package while leaving pose resolvable.
    hidden = hide_file(paths["s8_bouts"])
    try:
        _cold()
        inspected_legacy = resolve_automated_legacy_framewise_source(
            session_root=production_session,
            package_dir=package,
            allow_stale_source=True,
            format_profile=_V1,
        )
        assert inspected_legacy.warnings
        with pytest.raises(ExportSourceError, match=_INELIGIBLE):
            publish_legacy_framewise_csv(
                source=inspected_legacy,
                settings_snapshot={},
                format_profile=_V1,
                timestamp="20261230T000301",
                output_root=export_root,
            )
    finally:
        restore_hidden(paths["s8_bouts"], hidden)
    assert list(export_root.iterdir()) == []

    # A snapshot opened while stale stays unusable after eligibility returns.
    with pytest.raises(ExportSourceError, match=_INELIGIBLE):
        publish_csv_export(
            **common,
            source=inspected,
            settings=CsvExportSettings(format_profile=_BOUTS),
        )


def test_direct_publication_consumes_authorized_inputs(
    production_session: Path, export_root: Path
) -> None:
    package = package_dir(production_session)
    source = validate_package_for_export(
        package, require_video=False, allow_stale_source=True
    )
    tampered = replace(source, behavior_bouts=source.behavior_bouts.iloc[:1])
    bouts = publish_csv_export(
        session_root=production_session,
        source=tampered,
        settings=CsvExportSettings(format_profile=_BOUTS),
        timestamp="20261229T000001",
        output_root=export_root,
    )
    assert bouts.success, bouts.error_message
    assert bouts.csv_path is not None
    assert sha256_file(bouts.csv_path) == _BASELINE_BOUTS_SHA

    legacy = resolve_automated_legacy_framewise_source(
        session_root=production_session, package_dir=package, format_profile=_V1
    )
    v1 = publish_legacy_framewise_csv(
        source=replace(legacy, behavior_states=legacy.behavior_states.iloc[:0]),
        settings_snapshot={},
        format_profile=_V1,
        timestamp="20261229T000002",
        output_root=export_root,
    )
    assert v1.success, v1.error_message
    assert v1.csv_path is not None
    assert sha256_file(v1.csv_path) == _BASELINE_V1_SHA


def test_historical_discovery_lists_and_reopens_stale_jobs(
    production_session: Path, export_root: Path, tmp_path: Path
) -> None:
    paths = session_export_paths(production_session)
    csv = _csv_bouts(production_session, export_root, "20261230T000400")
    media = _media(production_session, export_root, "20261230T000401")
    assert csv.success and media.success
    view = _discovery_view(tmp_path, csv.job_dir, media.job_dir)
    before = {p: p.read_bytes() for p in view.rglob("*") if p.is_file()}
    assert {j.classification for j in summarize_export_project(view).jobs} == {
        EXPORT_ELIGIBLE
    }
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        _cold()
        jobs = list_completed_export_jobs(view)
        assert {j.export_job_id for j in jobs} == {csv.export_job_id, media.export_job_id}
        for job in jobs:
            assert job.status == "completed"
            assert job.classification == EXPORT_STALE_SOURCE
            assert "upstream stale" in job.staleness_reasons
            reopened = reopen_export_job(job.job_dir)
            assert reopened["status"] == "completed"
            assert reopened["currently_source_ok"] is False
            assert reopened["source"].currently_eligible is False
            assert "csv_path" in reopened or "clip_index" in reopened
    assert {p: p.read_bytes() for p in view.rglob("*") if p.is_file()} == before


def test_media_retry_requires_current_authoritative_eligibility(
    production_session: Path, export_root: Path, tmp_path: Path
) -> None:
    from results_packaging.media_csv_export.video import encode_mp4_clip

    paths = session_export_paths(production_session)

    def _encode_and_supersede(**kwargs: Any) -> Any:
        encoded = encode_mp4_clip(**kwargs)
        supersede_s3(paths["s3_meta"])
        return encoded

    _cold()
    warm_export_discovery(production_session)
    outdated = validate_package_for_export(paths["package"], require_video=True)
    with restored(paths["s3_meta"]):
        with patch(f"{_MEDIA_PUB}.encode_mp4_clip", side_effect=_encode_and_supersede):
            incomplete = _media(production_session, export_root, "20261230T000500")
        assert incomplete.status == "incomplete"
        assert _INELIGIBLE in str(incomplete.error_message)
        _assert_not_classified_successful(tmp_path, incomplete)

        recorded = (incomplete.job_dir / "run_meta.json").read_bytes()
        for retry in (retry_media_export, retry_media_export_job):
            with pytest.raises(ExportSourceError, match=_INELIGIBLE):
                retry(incomplete.job_dir)
        with pytest.raises(ExportSourceError, match=_INELIGIBLE):
            publish_media_export(
                session_root=production_session,
                source=outdated,
                settings=_media_settings(),
                resume_job_dir=incomplete.job_dir,
            )
        assert (incomplete.job_dir / "run_meta.json").read_bytes() == recorded

    def _abort(progress: Any) -> None:
        if progress.phase == "encode":
            raise RuntimeError("batch aborted before revalidation")

    aborted = retry_media_export(incomplete.job_dir, progress_callback=_abort)
    assert not aborted.success
    assert aborted.status == "incomplete"
    assert export_job_status(incomplete.job_dir) == "incomplete"

    retried = retry_media_export(incomplete.job_dir)
    assert retried.success, retried.error_message
    assert retried.export_job_id == incomplete.export_job_id


@pytest.mark.parametrize("profile", [_V1, _V2])
def test_legacy_supersession_before_seal_is_failed(
    production_session: Path, export_root: Path, tmp_path: Path, profile: str
) -> None:
    from results_packaging.legacy_framewise_csv.writer import write_legacy_framewise_csv

    paths = session_export_paths(production_session)
    phases: list[str] = []

    def _write_and_supersede(path: Path | str, table: pd.DataFrame) -> Path:
        written = write_legacy_framewise_csv(path, table)
        supersede_s3(paths["s3_meta"])
        return written

    with restored(paths["s3_meta"]):
        with patch(
            f"{_LEGACY_PUB}.write_legacy_framewise_csv", side_effect=_write_and_supersede
        ):
            result = run_legacy_framewise_csv_export(
                LegacyFramewiseExportRequest(
                    session_root=production_session,
                    package_dir=paths["package"],
                    format_profile=profile,
                    timestamp="20261230T000600",
                    output_root=export_root,
                    allow_stale_source=True,
                ),
                progress_callback=lambda progress: phases.append(progress.phase),
            )
        assert result.status == "failed"
        assert _INELIGIBLE in str(result.error_message)
        assert "complete" not in phases
        assert not list(result.job_dir.glob("*.csv"))
        assert not list(result.job_dir.glob("*.parquet"))
        _assert_not_classified_successful(tmp_path, result)


@pytest.fixture(scope="module")
def published_review(production_session: Path) -> Iterator[Path]:
    """Publish a controlled S10 review inside the disposable session."""

    from behavioral_review.contracts import STATUS_ACCEPTED
    from behavioral_review.editing import open_editing_session

    package = package_dir(production_session)
    bouts = pd.read_parquet(package / "behavior_bouts.parquet")
    bout = bouts[bouts["channel"] == "exclusive"].iloc[0]
    editing = open_editing_session(package, require_video=False, require_s8_states=True)
    editing.enter_editing_mode("c2a_controlled_tester")
    editing.create_draft(
        review_root=production_session / "behavioral_review",
        review_run_id="behavioral_review__20261230T000700",
    )
    editing.set_bout_review_status(
        target_bout_id=str(bout["source_s8_bout_id"]), status=STATUS_ACCEPTED
    )
    result = editing.publish_reviewed_run(
        settings={"note": "Controlled C.2a test review; not biological annotations."}
    )
    assert result.success, result.error_message
    run_dir = Path(result.review_run_dir)
    yield run_dir
    shutil.rmtree(run_dir, ignore_errors=True)


def _reviewed(
    session: Path, review: Path, output_root: Path, timestamp: str, **extra: Any
) -> Any:
    return run_legacy_framewise_csv_export(
        LegacyFramewiseExportRequest(
            session_root=session,
            review_run_dir=review,
            behavior_source_kind="published_s10",
            format_profile=extra.pop("format_profile", _V2),
            timestamp=timestamp,
            output_root=output_root,
            **extra,
        )
    )


def _edit_json(path: Path, **updates: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(updates)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_published_s10_export_records_parent_and_review_identity(
    production_session: Path, published_review: Path, export_root: Path
) -> None:
    states = published_review / "reviewed_behavior_states.parquet"
    for index, profile in enumerate((_V1, _V2)):
        result = _reviewed(
            production_session,
            published_review,
            export_root,
            f"20261230T00071{index}",
            format_profile=profile,
            package_dir=package_dir(production_session),
        )
        assert result.success, result.error_message
        manifest = json.loads(
            (result.job_dir / "export_job_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["behavior_source_kind"] == "published_s10"
        assert manifest["source_package_run_id"] == package_dir(production_session).name
        assert manifest["source_review_run_id"] == published_review.name
        assert Path(manifest["behavior_states"]["path"]) == states.resolve()
        assert manifest["behavior_states"]["sha256"] == sha256_file(states)


def test_published_s10_export_rejects_invalid_parent_or_review(
    production_session: Path, published_review: Path, export_root: Path
) -> None:
    paths = session_export_paths(production_session)
    manifest = published_review / "review_manifest.json"
    states = published_review / "reviewed_behavior_states.parquet"
    other_package = next(
        p
        for p in sorted(paths["package"].parent.iterdir())
        if p.is_dir() and p != paths["package"]
    )
    draft = production_session / "behavioral_review" / "behavioral_review__20261029T194225"

    def _attempt(review: Path = published_review, **extra: Any) -> Any:
        return _reviewed(
            production_session,
            review,
            export_root,
            "20261230T000720",
            allow_stale_source=True,
            **extra,
        )

    if draft.is_dir():
        with pytest.raises(LegacyFramewiseEligibilityError, match="not completed"):
            _attempt(draft)
    with pytest.raises(LegacyFramewiseSourceError, match="parent package"):
        _attempt(package_dir=other_package)

    cases: list[tuple[Path, Any, str]] = [
        (paths["s3_meta"], supersede_s3, "Parent S9 package"),
        (
            manifest,
            lambda p: _edit_json(p, parent_package_manifest_sha256="0" * 64),
            "parent_package_manifest_sha256",
        ),
        (
            manifest,
            lambda p: _edit_json(p, parent_sync_index_sha256="0" * 64),
            "parent_sync_index_sha256",
        ),
        (
            manifest,
            lambda p: _edit_json(p, parent_behavior_bouts_sha256="0" * 64),
            "parent_behavior_bouts_sha256",
        ),
        (
            manifest,
            lambda p: _edit_json(p, parent_package_run_id=other_package.name),
            "parent_package_run_id",
        ),
        (states, same_size_preserved_mtime, "reviewed_behavior_states"),
    ]
    for target, mutate, reason in cases:
        _cold()
        warm_export_discovery(production_session)
        with restored(target):
            mutate(target)
            with pytest.raises(LegacyFramewiseEligibilityError, match=reason):
                _attempt()
    assert list(export_root.iterdir()) == []


def test_published_s10_review_change_before_seal_fails_closed(
    production_session: Path, published_review: Path, export_root: Path
) -> None:
    meta = published_review / "run_meta.json"

    def _rename_review(progress: Any) -> None:
        if progress.phase == "write_alignment":
            _edit_json(meta, review_run_id="behavioral_review__other")

    with restored(meta):
        result = run_legacy_framewise_csv_export(
            LegacyFramewiseExportRequest(
                session_root=production_session,
                review_run_dir=published_review,
                behavior_source_kind="published_s10",
                format_profile=_V2,
                timestamp="20261230T000730",
                output_root=export_root,
            ),
            progress_callback=_rename_review,
        )
    assert not result.success
    assert result.status == "failed"
    assert "S10 review identity changed" in str(result.error_message)
    assert not list(result.job_dir.glob("*.csv"))
