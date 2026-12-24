"""Increment B.1: authoritative S9 execution/publication validation."""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication
from tests.ui._responsiveness_support import wait_until
from tests.ui.test_increment_b_final_safety import (
    _LAB_SESSION,
    _S7_ID,
    _S8_ID,
    _rewrite_session_paths,
    _sha256,
)

from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from project.validation_policy import authoritative_validation_scope
from results_packaging.contracts import (
    STATUS_COMPLETED,
    STATUS_COMPLETED_WITH_WARNINGS,
    IntakeError,
)
from results_packaging.publication import (
    is_s9_run_eligible_for_downstream,
    run_results_packaging_publication,
)
from results_packaging.runner import ResultsPackagingRequest
from ui.controllers.results_packaging_controller import (
    PACKAGING_VALIDATED,
    ResultsPackagingController,
    ResultsPackagingUiError,
)
from ui.pages.results_packaging_page import ResultsPackagingPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])

_S6_ID = "combined_features__20261025T173244"
_S4_ID = "pose_finalization__20261025T173206"
_S3_ID = "current_lab_two_mouse_headstage_v1__20260919T181948"


def _lab_sentinels() -> dict[str, str]:
    paths = {
        "s7": _LAB_SESSION / "behavioral_inference" / _S7_ID / "predictions.parquet",
        "s6": _LAB_SESSION
        / "combined_features"
        / _S6_ID
        / "dyadic_features_full.parquet",
        "s4": _LAB_SESSION / "pose_finalization" / _S4_ID / "final_pose.parquet",
        "s3": _LAB_SESSION / "tracking_correction" / _S3_ID / "run_meta.json",
        "s8_states": _LAB_SESSION
        / "behavioral_arbitration"
        / _S8_ID
        / "behavior_states.parquet",
        "s8_meta": _LAB_SESSION / "behavioral_arbitration" / _S8_ID / "run_meta.json",
    }
    return {name: _sha256(path) for name, path in paths.items()}


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = _lab_sentinels()
    dest = tmp_path_factory.mktemp("pq5_incb1_prod") / "session"
    shutil.copytree(_LAB_SESSION, dest)
    _rewrite_session_paths(dest, _LAB_SESSION)
    yield dest
    assert _lab_sentinels() == before


def _paths(session: Path) -> dict[str, Path]:
    return {
        "s7_pred": session / "behavioral_inference" / _S7_ID / "predictions.parquet",
        "s6_feat": session
        / "combined_features"
        / _S6_ID
        / "dyadic_features_full.parquet",
        "s4_pose": session / "pose_finalization" / _S4_ID / "final_pose.parquet",
        "s3_meta": session / "tracking_correction" / _S3_ID / "run_meta.json",
        "s8_states": session
        / "behavioral_arbitration"
        / _S8_ID
        / "behavior_states.parquet",
        "s8_bouts": session
        / "behavioral_arbitration"
        / _S8_ID
        / "behavior_bouts.parquet",
        "s8_meta": session / "behavioral_arbitration" / _S8_ID / "run_meta.json",
    }


def _ready_controller(session: Path, *, cold: bool) -> ResultsPackagingController:
    if cold:
        clear_validation_memo()
        clear_digest_cache()
    controller = ResultsPackagingController()
    controller.set_session(session)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.run_id == _S8_ID
    assert selected.s9_ready
    assert selected.packaging_validation == PACKAGING_VALIDATED
    assert controller.can_run_packaging()
    controller.select_s8_source(_S8_ID, manual=True)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.run_id == _S8_ID
    assert selected.s9_ready
    return controller


def _package_dir(session: Path, timestamp: str) -> Path:
    return session / "results_package" / f"results_package__{timestamp}"


def _eligible_published(session: Path, timestamp: str) -> bool:
    run_dir = _package_dir(session, timestamp)
    if not run_dir.is_dir():
        return False
    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    status = meta.get("status")
    if status not in (STATUS_COMPLETED, STATUS_COMPLETED_WITH_WARNINGS):
        return False
    return is_s9_run_eligible_for_downstream(run_dir)


def _assert_execute_rejected(
    controller: ResultsPackagingController, session: Path, timestamp: str
) -> None:
    identity = controller.begin_packaging_launch(timestamp=timestamp)
    with pytest.raises(ResultsPackagingUiError):
        controller.execute_packaging_launch(identity)
    assert not _eligible_published(session, timestamp)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.run_id == _S8_ID
    controller.state.task_running = False
    published = _package_dir(session, timestamp)
    if published.exists():
        shutil.rmtree(published, ignore_errors=True)


@contextmanager
def _restored(path: Path) -> Iterator[None]:
    original = path.read_bytes()
    stat = path.stat()
    try:
        yield
    finally:
        path.write_bytes(original)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def _append_byte(path: Path) -> None:
    path.write_bytes(path.read_bytes() + b"\x00")


def _same_size_preserved_mtime(path: Path) -> None:
    original = bytearray(path.read_bytes())
    stat = path.stat()
    original[-1] = original[-1] ^ 0x01
    path.write_bytes(bytes(original))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def _supersede_s3(path: Path) -> None:
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["acceptance_state"] = "superseded"
    path.write_text(json.dumps(meta), encoding="utf-8")


def _corrupt_provenance(path: Path) -> None:
    meta = json.loads(path.read_text(encoding="utf-8"))
    digest = str(meta["source_s7"]["predictions_sha256"])
    meta["source_s7"]["predictions_sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]
    path.write_text(json.dumps(meta), encoding="utf-8")


_MUTATIONS: tuple[tuple[str, str, Callable[[Path], None]], ...] = (
    ("ordinary_s7", "s7_pred", _append_byte),
    ("ordinary_s6", "s6_feat", _append_byte),
    ("ordinary_s8_states", "s8_states", _append_byte),
    ("ordinary_s8_bouts", "s8_bouts", _append_byte),
    ("same_size_s7", "s7_pred", _same_size_preserved_mtime),
    ("same_size_s6", "s6_feat", _same_size_preserved_mtime),
    ("same_size_s8_states", "s8_states", _same_size_preserved_mtime),
    ("provenance", "s8_meta", _corrupt_provenance),
    ("superseded_s3", "s3_meta", _supersede_s3),
)


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("case_id,key,mutator", _MUTATIONS)
def test_invalid_lineage_cannot_authorize_packaging(
    production_session: Path,
    cold: bool,
    case_id: str,
    key: str,
    mutator: Callable[[Path], None],
) -> None:
    paths = _paths(production_session)
    target = paths[key]
    with _restored(target):
        controller = _ready_controller(production_session, cold=cold)
        mutator(target)
        stamp = f"20991221T1{abs(hash((case_id, cold, 'skip'))) % 100000:05d}"
        _assert_execute_rejected(controller, production_session, stamp)

        controller.refresh_discovery()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == _S8_ID
        assert not selected.s9_ready
        assert selected.reasons
        assert not controller.can_run_packaging()
        assert any(opt.run_id == _S8_ID for opt in controller.state.s8_options)
        stamp_refresh = f"20991221T2{abs(hash((case_id, cold, 'refresh'))) % 100000:05d}"
        if controller.can_run_packaging():
            _assert_execute_rejected(controller, production_session, stamp_refresh)
        assert not _eligible_published(production_session, stamp_refresh)


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize(
    "case_id,key",
    (("missing_s7", "s7_pred"), ("missing_s4", "s4_pose")),
)
def test_missing_upstream_cannot_authorize_packaging(
    production_session: Path, cold: bool, case_id: str, key: str
) -> None:
    target = _paths(production_session)[key]
    hidden = target.with_suffix(target.suffix + ".hidden")
    controller = _ready_controller(production_session, cold=cold)
    target.replace(hidden)
    try:
        stamp = f"20991221T3{abs(hash((case_id, cold))) % 100000:05d}"
        _assert_execute_rejected(controller, production_session, stamp)
        controller.refresh_discovery()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == _S8_ID
        assert not selected.s9_ready
        assert not controller.can_run_packaging()
        assert any(opt.run_id == _S8_ID for opt in controller.state.s8_options)
    finally:
        if hidden.exists() and not target.exists():
            hidden.replace(target)
        elif hidden.exists():
            hidden.unlink()


@pytest.mark.parametrize("cold", [False, True])
def test_corrupt_s4_pose_fails_closed_and_allows_retry(
    production_session: Path, cold: bool
) -> None:
    pose = _paths(production_session)["s4_pose"]
    with _restored(pose):
        controller = _ready_controller(production_session, cold=cold)
        pose.write_bytes(b"not-a-parquet")
        stamp = f"20991221T4{abs(hash(('corrupt', cold))) % 100000:05d}"
        _assert_execute_rejected(controller, production_session, stamp)
        controller.refresh_discovery()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == _S8_ID
        assert not selected.s9_ready
        assert selected.reasons
        assert not controller.can_run_packaging()
        assert controller.state.discovery_running is False
        assert any(opt.run_id == _S8_ID for opt in controller.state.s8_options)
    controller.refresh_discovery()
    repaired = controller.selected_s8_source()
    assert repaired is not None
    assert repaired.run_id == _S8_ID
    assert repaired.s9_ready
    assert controller.can_run_packaging()


def test_direct_publication_and_runner_reject_stale_s7(
    production_session: Path,
) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        _ready_controller(production_session, cold=False)
        pred.write_bytes(pred.read_bytes() + b"\x00")
        request = ResultsPackagingRequest(
            session_root=production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            timestamp="20991221T500001",
            build_package_tables=True,
        )
        with pytest.raises(IntakeError):
            run_results_packaging_publication(request)
        assert not _eligible_published(production_session, "20991221T500001")
        published = _package_dir(production_session, "20991221T500001")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_mutation_between_execution_preflight_and_publication(
    production_session: Path,
) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        _ready_controller(production_session, cold=False)
        from results_packaging.runner import run_results_packaging_sprint2 as real

        def mutating(request: Any, *args: Any, **kwargs: Any) -> Any:
            pred.write_bytes(pred.read_bytes() + b"\x00")
            return real(request, *args, **kwargs)

        request = ResultsPackagingRequest(
            session_root=production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            timestamp="20991221T500002",
            build_package_tables=True,
        )
        with patch(
            "results_packaging.runner.run_results_packaging_sprint2",
            side_effect=mutating,
        ):
            try:
                result = run_results_packaging_publication(request)
            except Exception:
                result = None
        if result is not None:
            assert not result.success
            assert result.status not in (
                STATUS_COMPLETED,
                STATUS_COMPLETED_WITH_WARNINGS,
            )
        assert not _eligible_published(production_session, "20991221T500002")
        published = _package_dir(production_session, "20991221T500002")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_valid_unchanged_source_packages_and_publishes(
    production_session: Path,
) -> None:
    controller = _ready_controller(production_session, cold=True)
    stamp = "20991221T500003"
    identity = controller.begin_packaging_launch(timestamp=stamp)
    result = controller.execute_packaging_launch(identity)
    try:
        assert result.success
        assert result.status in (STATUS_COMPLETED, STATUS_COMPLETED_WITH_WARNINGS)
        assert _package_dir(production_session, stamp).is_dir()
        assert is_s9_run_eligible_for_downstream(result.run_dir)
    finally:
        published = _package_dir(production_session, stamp)
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)
        controller.state.task_running = False


def test_concurrent_discovery_does_not_observe_authoritative_cache_clear(
    production_session: Path,
) -> None:
    clear_validation_memo()
    clear_digest_cache()
    controller = ResultsPackagingController()
    controller.set_session(production_session)
    pred = _paths(production_session)["s7_pred"]
    errors: list[BaseException] = []
    discovery_ok = {"value": False}

    def discover() -> None:
        try:
            other = ResultsPackagingController()
            other.prepare_session(production_session)
            identity = other.begin_discovery()
            snapshot = other.collect_discovery_snapshot(identity)
            discovery_ok["value"] = bool(snapshot.s8_options)
        except BaseException as exc:  # noqa: BLE001 — capture worker failure
            errors.append(exc)

    with _restored(pred):
        pred.write_bytes(pred.read_bytes() + b"\x00")
        worker = threading.Thread(target=discover)
        worker.start()
        with authoritative_validation_scope(), pytest.raises(IntakeError):
            from results_packaging.eligibility import validate_s8_source_for_packaging

            validate_s8_source_for_packaging(
                production_session,
                s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            )
        worker.join(timeout=120)
        assert not worker.is_alive()
        assert errors == []
        assert discovery_ok["value"] is True


def test_gui_corrupt_s4_refresh_restores_controls(production_session: Path) -> None:
    pose = _paths(production_session)["s4_pose"]
    page = ResultsPackagingPage()
    page.show()
    try:
        page.set_session(production_session)
        wait_until(lambda: not page.has_running_task, timeout_sec=180.0)
        assert page.controller.can_run_packaging()
        with _restored(pose):
            pose.write_bytes(b"not-a-parquet")
            with patch(
                "ui.pages.results_packaging_page.QMessageBox.warning",
                return_value=None,
            ):
                page._refresh_discovery()
                wait_until(lambda: not page.has_running_task, timeout_sec=180.0)
            assert page.controller.state.discovery_running is False
            assert page.refresh_button.isEnabled()
            assert not page.controller.can_run_packaging()
            selected = page.controller.selected_s8_source()
            assert selected is None or selected.run_id == _S8_ID
        with patch(
            "ui.pages.results_packaging_page.QMessageBox.warning",
            return_value=None,
        ):
            page._refresh_discovery()
            wait_until(lambda: not page.has_running_task, timeout_sec=180.0)
        repaired = page.controller.selected_s8_source()
        assert repaired is not None
        assert repaired.s9_ready
        assert page.controller.can_run_packaging()
        assert page.refresh_button.isEnabled()
    finally:
        wait_until(lambda: not page.has_running_task, timeout_sec=180.0)
        page.close()
        page.deleteLater()
        _APPLICATION.processEvents()


def test_refresh_does_not_silently_substitute_after_s3_supersede(
    production_session: Path,
) -> None:
    meta = _paths(production_session)["s3_meta"]
    with _restored(meta):
        controller = _ready_controller(production_session, cold=False)
        controller.select_s8_source(_S8_ID, manual=True)
        _supersede_s3(meta)
        controller.refresh_discovery()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == _S8_ID
        assert not selected.s9_ready
        assert not controller.can_run_packaging()
        assert selected.reasons
