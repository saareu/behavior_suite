"""Increment B final safety: production cache boundary and selected-source lifecycle."""

from __future__ import annotations

import hashlib
import os
import shutil
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication
from tests.results_packaging._fixtures import build_packaging_session
from tests.ui._responsiveness_support import Gate, wait_until
from tests.ui.test_increment_b_s9_discovery import _clone_s8_run, _eligible_patches

from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from ui.controllers.results_packaging_controller import (
    PACKAGING_VALIDATED,
    ResultsPackagingController,
    ResultsPackagingUiError,
)
from ui.pages.results_packaging_page import ResultsPackagingPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])

_LAB_SESSION = Path(__file__).resolve().parents[2] / "test_cases" / "E_full_session_integration"
_S8_ID = "behavioral_arbitration__20261028T164423"
_S7_ID = "behavioral_inference__20261026T163224"

_TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".txt", ".csv", ".md", ".log", ".ini"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rewrite_session_paths(session: Path, source: Path) -> None:
    replacements = [
        (str(source).replace("\\", "\\\\"), str(session).replace("\\", "\\\\")),
        (str(source).replace("\\", "/"), str(session).replace("\\", "/")),
        (str(source), str(session)),
        (
            r"\\192.114.21.31\Engelhard-Lab-Nas\Others\Saar\bsuite\test_cases\E_full_session_integration",
            str(session),
        ),
        (
            r"\\\\192.114.21.31\\Engelhard-Lab-Nas\\Others\\Saar\\bsuite\\test_cases\\E_full_session_integration",
            str(session).replace("\\", "\\\\"),
        ),
    ]
    for path in session.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        updated = text
        for old, new in replacements:
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated, encoding="utf-8")


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    lab_pred = (
        _LAB_SESSION / "behavioral_inference" / _S7_ID / "predictions.parquet"
    )
    lab_sha = _sha256(lab_pred)
    dest = tmp_path_factory.mktemp("pq5_incb_prod") / "session"
    shutil.copytree(_LAB_SESSION, dest)
    _rewrite_session_paths(dest, _LAB_SESSION)
    yield dest
    assert _sha256(lab_pred) == lab_sha


def test_stale_s7_lineage_cannot_authorize_packaging_or_publication(
    production_session: Path,
) -> None:
    """Production execution must reject packaging after S7 predictions change.

    Warm listing and selected-source validation, mutate the linked S7
    predictions artifact, skip refresh, and require the normal execution path
    to refuse publication. This is the Increment B cache-exposure regression.
    """

    clear_validation_memo()
    clear_digest_cache()
    controller = ResultsPackagingController()
    controller.set_session(production_session)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.run_id == _S8_ID
    assert selected.s9_ready
    assert selected.packaging_validation == PACKAGING_VALIDATED
    assert controller.can_run_packaging()

    pred = production_session / "behavioral_inference" / _S7_ID / "predictions.parquet"
    original = pred.read_bytes()
    pred.write_bytes(original + b"\x00")
    try:
        identity = controller.begin_packaging_launch(timestamp="20991221T000099")
        with pytest.raises(ResultsPackagingUiError):
            controller.execute_packaging_launch(identity)
        assert not (
            production_session / "results_package" / "results_package__20991221T000099"
        ).exists()
    finally:
        pred.write_bytes(original)
        published = production_session / "results_package" / "results_package__20991221T000099"
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)
        controller.state.task_running = False


def _ready_page(tmp_path: Path) -> tuple[ResultsPackagingPage, dict[str, Any], ExitStack]:
    info = build_packaging_session(tmp_path)
    other = _clone_s8_run(
        info,
        "behavioral_arbitration__other",
        completed_at="2000-01-01T00:00:00",
    )
    stack = ExitStack()
    for item in _eligible_patches(info):
        stack.enter_context(item)
    page = ResultsPackagingPage()
    page.show()
    page.set_session(info["session_root"])
    wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
    info["other_s8"] = other
    return page, info, stack


def _close_page(page: ResultsPackagingPage, stack: ExitStack) -> None:
    wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
    page.close()
    page.deleteLater()
    _APPLICATION.processEvents()
    stack.close()


def test_rapid_selection_aba_only_latest_identity_authorizes(tmp_path: Path) -> None:
    page, info, stack = _ready_page(tmp_path)
    gate = Gate()
    real = page.controller.collect_selected_packaging_validation

    def gated(identity):
        with gate.section(identity.s8_run_id):
            return real(identity)

    try:
        with patch.object(
            page.controller, "collect_selected_packaging_validation", side_effect=gated
        ):
            gate.hold()
            page.controller.select_s8_source(
                "behavioral_arbitration__other", manual=True, validate=False
            )
            page._start_selected_packaging_validation()
            wait_until(gate.entered.is_set)
            first = page.controller.state.active_packaging_validation_identity
            assert first is not None
            assert not page.controller.can_run_packaging()

            gate.hold()
            gate.entered.clear()
            page.controller.select_s8_source(info["s8_run_id"], manual=True, validate=False)
            # Previous worker still running; finished handler relaunches latest.
            gate.release()
            wait_until(lambda: page.controller.state.selected_s8_run_id == info["s8_run_id"])
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            selected = page.controller.selected_s8_source()
            assert selected is not None
            assert selected.run_id == info["s8_run_id"]
            assert selected.s9_ready
            assert page.controller.can_run_packaging()
            assert first.s8_run_id == "behavioral_arbitration__other"
            other = next(
                opt
                for opt in page.controller.state.s8_options
                if opt.run_id == "behavioral_arbitration__other"
            )
            assert not other.s9_ready
    finally:
        gate.release()
        _close_page(page, stack)


def test_session_switch_during_selected_validation_rejects_stale(
    tmp_path: Path,
) -> None:
    page, info, stack = _ready_page(tmp_path)
    other_root = tmp_path / "other_session"
    other_root.mkdir()
    gate = Gate()
    real = page.controller.collect_selected_packaging_validation

    def gated(identity):
        with gate.section(identity.session_root):
            return real(identity)

    try:
        with patch.object(
            page.controller, "collect_selected_packaging_validation", side_effect=gated
        ):
            gate.hold()
            page.controller.select_s8_source(
                "behavioral_arbitration__other", manual=True, validate=False
            )
            page._start_selected_packaging_validation()
            wait_until(gate.entered.is_set)
            assert not page.controller.can_run_packaging()
            page.set_session(other_root)
            gate.release()
            wait_until(lambda: not page.controller.state.packaging_validation_running)
            wait_until(lambda: not page.discovery_runner.is_running, timeout_sec=20.0)
            assert page.controller.state.session_root == other_root.resolve()
            assert not page.controller.can_run_packaging()
    finally:
        gate.release()
        _close_page(page, stack)


def test_refresh_during_selected_validation_rejects_stale(tmp_path: Path) -> None:
    page, info, stack = _ready_page(tmp_path)
    gate = Gate()
    real = page.controller.collect_selected_packaging_validation

    def gated(identity):
        with gate.section(identity.request_id):
            return real(identity)

    try:
        with patch.object(
            page.controller, "collect_selected_packaging_validation", side_effect=gated
        ):
            gate.hold()
            page.controller.select_s8_source(
                "behavioral_arbitration__other", manual=True, validate=False
            )
            page._start_selected_packaging_validation()
            wait_until(gate.entered.is_set)
            stale_id = page.controller.state.active_packaging_validation_identity
            assert stale_id is not None
            page._refresh_discovery()
            gate.release()
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            selected = page.controller.selected_s8_source()
            assert selected is not None
            current = page.controller.state.active_packaging_validation_identity
            assert current is None or current.request_id != stale_id.request_id
            assert selected.s9_ready
            assert page.controller.can_run_packaging()
    finally:
        gate.release()
        _close_page(page, stack)


def test_failed_selected_validation_repair_and_retry(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    states = Path(info["states_path"])
    original = states.read_bytes()
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        page = ResultsPackagingPage()
        page.show()
        try:
            states.write_bytes(b"broken")
            page.set_session(info["session_root"])
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            failed = page.controller.selected_s8_source()
            assert failed is not None
            assert not failed.s9_ready
            assert not page.controller.can_run_packaging()
            states.write_bytes(original)
            page._refresh_discovery()
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            repaired = page.controller.selected_s8_source()
            assert repaired is not None
            assert repaired.s9_ready
            assert page.controller.can_run_packaging()
        finally:
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            page.close()
            page.deleteLater()
            _APPLICATION.processEvents()


def test_require_prepared_video_change_during_validation_invalidates(
    tmp_path: Path,
) -> None:
    page, info, stack = _ready_page(tmp_path)
    gate = Gate()
    real = page.controller.collect_selected_packaging_validation

    def gated(identity):
        with gate.section(identity.require_prepared_video):
            return real(identity)

    try:
        with patch.object(
            page.controller, "collect_selected_packaging_validation", side_effect=gated
        ):
            gate.hold()
            page.controller.select_s8_source(
                "behavioral_arbitration__other", manual=True, validate=False
            )
            page._start_selected_packaging_validation()
            wait_until(gate.entered.is_set)
            stale = page.controller.state.active_packaging_validation_identity
            assert stale is not None
            assert stale.require_prepared_video is True
            assert not page.controller.can_run_packaging()
            page.controller.update_settings(
                replace(
                    page.controller.state.working_settings,
                    require_prepared_video=False,
                ),
                validate=False,
            )
            latest = page.controller.state.active_packaging_validation_identity
            assert latest is not None
            assert latest.request_id != stale.request_id
            assert latest.require_prepared_video is False
            gate.release()
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            current = page.controller.selected_s8_source()
            assert current is not None
            assert current.run_id == "behavioral_arbitration__other"
            assert page.controller.state.working_settings.require_prepared_video is False
            # Stale True-video result must not authorize the new identity.
            if current.s9_ready:
                assert (
                    page.controller.state.active_packaging_validation_identity is None
                )
                assert current.packaging_validation == PACKAGING_VALIDATED
                assert page.controller.can_run_packaging()
            else:
                assert not page.controller.can_run_packaging()
    finally:
        gate.release()
        _close_page(page, stack)


def test_navigate_away_during_selected_validation_keeps_identity_gate(
    tmp_path: Path,
) -> None:
    from ui.main_window import GROUP_FEATURE_PROCESSING, MainWindow

    info = build_packaging_session(tmp_path)
    other = tmp_path / "nav_other"
    other.mkdir()
    gate = Gate()
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        from ui.controllers.preprocess_setup_controller import PreprocessSetupController

        window = MainWindow(PreprocessSetupController())
        page = window.results_packaging_page
        real = page.controller.collect_selected_packaging_validation

        def gated(identity):
            with gate.section(identity.session_root):
                return real(identity)

        try:
            with patch.object(
                page.controller,
                "collect_selected_packaging_validation",
                side_effect=gated,
            ):
                window.show()
                gate.hold()
                page.set_session(info["session_root"])
                wait_until(lambda: bool(page.controller.state.s8_options), timeout_sec=15.0)
                wait_until(gate.entered.is_set, timeout_sec=15.0)
                stale = page.controller.state.active_packaging_validation_identity
                assert stale is not None
                assert not page.controller.can_run_packaging()
                window.set_application_group(GROUP_FEATURE_PROCESSING)
                page.set_session(other)
                gate.release()
                wait_until(
                    lambda: not page.source_validation_runner.is_running,
                    timeout_sec=20.0,
                )
                wait_until(lambda: not page.discovery_runner.is_running, timeout_sec=20.0)
                assert page.controller.state.session_root == other.resolve()
                assert not page.controller.can_run_packaging()
                assert (
                    page.controller.state.active_packaging_validation_identity is None
                    or page.controller.state.active_packaging_validation_identity.request_id
                    != stale.request_id
                )
        finally:
            gate.release()
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            window.close()
            window.deleteLater()
            _APPLICATION.processEvents()


def test_close_during_selected_validation_cannot_authorize(tmp_path: Path) -> None:
    page, info, stack = _ready_page(tmp_path)
    gate = Gate()
    real = page.controller.collect_selected_packaging_validation

    def gated(identity):
        with gate.section(identity.s8_run_id):
            return real(identity)

    try:
        with patch.object(
            page.controller, "collect_selected_packaging_validation", side_effect=gated
        ):
            gate.hold()
            page.controller.select_s8_source(
                "behavioral_arbitration__other", manual=True, validate=False
            )
            page._start_selected_packaging_validation()
            wait_until(gate.entered.is_set)
            stale = page.controller.state.active_packaging_validation_identity
            assert stale is not None
            assert stale.s8_run_id == "behavioral_arbitration__other"
            assert not page.controller.can_run_packaging()
            page.close()
            gate.release()
            wait_until(
                lambda: not page.source_validation_runner.is_running,
                timeout_sec=20.0,
            )
            # Closing does not invent a new identity. A completed in-flight
            # result may apply only if session, selection, and settings still
            # match that identity; a closed page must not launch packaging.
            selected = page.controller.selected_s8_source()
            if page.controller.can_run_packaging():
                assert selected is not None
                assert selected.run_id == stale.s8_run_id
                assert selected.s9_ready
                assert (
                    page.controller.state.working_settings.require_prepared_video
                    == stale.require_prepared_video
                )
            current = page.controller.state.active_packaging_validation_identity
            assert current is None or current.request_id == stale.request_id
    finally:
        gate.release()
        wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
        page.deleteLater()
        _APPLICATION.processEvents()
        stack.close()


def test_run_packaging_does_not_revalidate_on_gui_thread(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    gate = Gate()
    gui_hits: list[bool] = []
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        from tests.ui._responsiveness_support import on_gui_thread

        from ui.controllers import results_packaging_controller as controller_mod

        real = controller_mod.validate_s8_source_for_packaging

        def wrapped(*args: Any, **kwargs: Any):
            gui_hits.append(on_gui_thread())
            with gate.section("validate"):
                return real(*args, **kwargs)

        stack.enter_context(
            patch.object(
                controller_mod, "validate_s8_source_for_packaging", side_effect=wrapped
            )
        )
        page = ResultsPackagingPage()
        page.show()
        try:
            page.set_session(info["session_root"])
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            assert page.controller.can_run_packaging()
            gate.hold()
            gui_hits.clear()
            page.require_video_check.setChecked(False)
            page._run_packaging()
            # A GUI-thread validation would block here until the gate timeout.
            assert not any(gui_hits)
            if page.source_validation_runner.is_running:
                gate.release()
                wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            else:
                gate.release()
        finally:
            gate.release()
            wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
            page.close()
            page.deleteLater()
            _APPLICATION.processEvents()
