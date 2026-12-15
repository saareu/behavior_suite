"""Product Quality Sprint 4 Increment A — Continue navigation S4→S10."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from ui.continuity.continue_handoff import CONTINUE_BUTTON_LABELS, continue_enabled
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_GALLERY,
    VIEW_MODE_TIMELINE,
)
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.main_window import (
    GROUP_BEHAVIORAL_INFERENCE,
    GROUP_DATA_PREPARATION,
    GROUP_FEATURE_PROCESSING,
    GROUP_RESULTS_REVIEW,
    MainWindow,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])

E_SESSION = (
    Path(__file__).resolve().parents[2] / "test_cases" / "E_full_session_integration"
)


@pytest.fixture(autouse=True)
def _no_blocking_qt_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: 0))


def _prep(tmp_path: Path, name: str = "SessionA") -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "preprocess").mkdir()
    return root.resolve()


def _wait_until(predicate, *, timeout_sec: float = 8.0) -> None:
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        _APPLICATION.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


def _wait_page_idle(page, *, timeout_sec: float = 8.0) -> None:
    _wait_until(lambda: not page.has_running_task, timeout_sec=timeout_sec)


def _spy_science_launchers(window: MainWindow) -> dict[str, MagicMock]:
    """Replace science launch hooks with mocks; discovery remains real."""

    def _boom(label: str) -> MagicMock:
        return MagicMock(side_effect=AssertionError(f"{label} must not start from Continue"))

    spies = {
        "s4_build": _boom("S4 finalization"),
        "s4_exec": _boom("S4 finalization execute"),
        "s5_build": _boom("S5 extraction"),
        "s5_exec": _boom("S5 extraction execute"),
        "s6_build": _boom("S6 extraction"),
        "s6_exec": _boom("S6 extraction execute"),
        "s7_build": _boom("S7 inference"),
        "s7_exec": _boom("S7 inference execute"),
        "s8": _boom("S8 arbitration"),
        "s9": _boom("S9 packaging"),
        "s10_auto": _boom("S10 automated open"),
        "s10_draft": _boom("S10 draft open"),
    }
    window.finalization_page.controller.build_request = spies["s4_build"]  # type: ignore[method-assign]
    window.finalization_page.controller.execute_request = spies["s4_exec"]  # type: ignore[method-assign]
    window.blob_features_page.controller.build_request = spies["s5_build"]  # type: ignore[method-assign]
    window.blob_features_page.controller.execute_request = spies["s5_exec"]  # type: ignore[method-assign]
    window.combined_features_page.controller.build_request = spies["s6_build"]  # type: ignore[method-assign]
    window.combined_features_page.controller.execute_request = spies["s6_exec"]  # type: ignore[method-assign]
    window.behavioral_inference_page.controller.build_request = spies["s7_build"]  # type: ignore[method-assign]
    window.behavioral_inference_page.controller.execute_request = spies["s7_exec"]  # type: ignore[method-assign]
    window.behavioral_arbitration_page.controller.begin_arbitration_launch = spies["s8"]  # type: ignore[method-assign]
    window.results_packaging_page.controller.begin_packaging_launch = spies["s9"]  # type: ignore[method-assign]
    window.behavioral_review_controller.begin_open_automated = spies["s10_auto"]  # type: ignore[method-assign]
    window.behavioral_review_controller.begin_open_draft = spies["s10_draft"]  # type: ignore[method-assign]
    return spies


def test_continue_enabled_helper_requires_session_and_idle() -> None:
    assert continue_enabled(session_root=None, page_busy=False) is False
    assert continue_enabled(session_root=Path("x"), page_busy=True) is False
    assert continue_enabled(session_root=Path("x"), page_busy=False) is True


def test_s4_to_s5_continue_without_completed_s4(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)

    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    assert window.finalization_page.controller.state.session_root == session
    assert window.finalization_page.continue_next_button.isEnabled() is True
    assert (
        window.finalization_page.continue_next_button.text()
        == CONTINUE_BUTTON_LABELS["s4"]
    )

    window.finalization_page.continue_next_button.click()
    _APPLICATION.processEvents()
    _wait_page_idle(window.blob_features_page)

    assert window.pages.currentWidget() is window.blob_features_page
    assert window._active_group == GROUP_FEATURE_PROCESSING
    assert window.blob_features_page.controller.state.session_root == session
    assert window.workspace.discovery_root == session
    spies["s5_build"].assert_not_called()
    spies["s5_exec"].assert_not_called()
    window.close()


def test_all_six_continues_preserve_session_and_groups(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)

    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)

    transitions = [
        (
            window.finalization_page,
            window._continue_s4_to_s5,
            window.blob_features_page,
            GROUP_FEATURE_PROCESSING,
        ),
        (
            window.blob_features_page,
            window._continue_s5_to_s6,
            window.combined_features_page,
            GROUP_FEATURE_PROCESSING,
        ),
        (
            window.combined_features_page,
            window._continue_s6_to_s7,
            window.behavioral_inference_page,
            GROUP_BEHAVIORAL_INFERENCE,
        ),
        (
            window.behavioral_inference_page,
            window._continue_s7_to_s8,
            window.behavioral_arbitration_page,
            GROUP_BEHAVIORAL_INFERENCE,
        ),
        (
            window.behavioral_arbitration_page,
            window._continue_s8_to_s9,
            window.results_packaging_page,
            GROUP_RESULTS_REVIEW,
        ),
        (
            window.results_packaging_page,
            window._continue_s9_to_s10,
            window.behavioral_review_page,
            GROUP_RESULTS_REVIEW,
        ),
    ]
    for source, handler, destination, group in transitions:
        _wait_page_idle(source)
        assert source.continue_next_button.isEnabled() is True
        handler()
        _APPLICATION.processEvents()
        _wait_page_idle(destination)
        assert window.pages.currentWidget() is destination or (
            destination is window.behavioral_review_page
            and window.pages.currentWidget() is window.behavioral_review_page
        )
        assert window._active_group == group
        assert destination.controller.state.session_root == session
        assert window.workspace.discovery_root == session
        assert window._session_root == session

    review = window.behavioral_review_controller.state
    assert review.draft_open is False
    assert review.editing_session is None
    assert review.view_mode == VIEW_MODE_TIMELINE
    assert window.behavioral_review_page.timeline_mode_radio.isChecked() is True
    assert window.behavioral_review_controller.has_blocking_mutation() is False
    for spy in spies.values():
        spy.assert_not_called()
    window.close()


def test_repeated_continues_do_not_lose_context(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    _spy_science_launchers(window)

    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    for _ in range(3):
        window._continue_s4_to_s5()
        _wait_page_idle(window.blob_features_page)
        assert window.blob_features_page.controller.state.session_root == session
        window.open_pose_finalization(session)
        _wait_page_idle(window.finalization_page)
        assert window.finalization_page.controller.state.session_root == session
        assert window.workspace.discovery_root == session
    window.close()


def test_s6_continue_with_missing_prerequisites_stays_safe(tmp_path: Path) -> None:
    session = _prep(tmp_path, "NoPair")
    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)

    window.open_combined_features(session)
    _wait_page_idle(window.combined_features_page)
    assert window.combined_features_page.controller.can_run_extraction() is False

    window._continue_s6_to_s7()
    _wait_page_idle(window.behavioral_inference_page)
    assert window.pages.currentWidget() is window.behavioral_inference_page
    assert window.behavioral_inference_page.controller.state.session_root == session
    assert window.behavioral_inference_page.controller.can_run_inference() is False
    spies["s7_build"].assert_not_called()
    spies["s7_exec"].assert_not_called()
    window.close()


def test_busy_source_disables_and_refuses_continue(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    window.open_blob_features(session)
    _wait_page_idle(window.blob_features_page)

    window.blob_features_page.controller.state.task_running = True
    window.blob_features_page.refresh_from_state()
    assert window.blob_features_page.continue_next_button.isEnabled() is False

    before = window.pages.currentWidget()
    window._continue_s5_to_s6()
    _APPLICATION.processEvents()
    assert window.pages.currentWidget() is before
    assert window.combined_features_page.controller.state.session_root is None

    window.blob_features_page.controller.state.task_running = False
    window.blob_features_page.refresh_from_state()
    window.close()


def test_s4_hard_busy_blocks_continue_navigation(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)

    window.finalization_page.controller.state.task_running = True
    window.finalization_page.refresh_from_state()
    assert window.finalization_page.continue_next_button.isEnabled() is False
    window._continue_s4_to_s5()
    _APPLICATION.processEvents()
    assert window.pages.currentWidget() is window.s4_shell
    window.finalization_page.controller.state.task_running = False
    window.finalization_page.refresh_from_state()
    window.close()


def test_s10_timeline_landing_without_draft_acquisition(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)

    window.open_results_packaging(session)
    _wait_page_idle(window.results_packaging_page)
    # Simulate a prior non-timeline visit, then Continue must force Timeline.
    window.open_behavioral_review(session)
    _wait_page_idle(window.behavioral_review_page)
    window.behavioral_review_controller.set_view_mode(VIEW_MODE_GALLERY)
    window.behavioral_review_page.refresh_from_state()
    assert window.behavioral_review_controller.state.view_mode == VIEW_MODE_GALLERY

    window.open_results_packaging(session)
    _wait_page_idle(window.results_packaging_page)
    window._continue_s9_to_s10()
    _wait_page_idle(window.behavioral_review_page)

    state = window.behavioral_review_controller.state
    assert state.session_root == session
    assert state.view_mode == VIEW_MODE_TIMELINE
    assert state.draft_open is False
    assert state.editing_session is None
    assert window.behavioral_review_page.timeline_mode_radio.isChecked() is True
    spies["s10_auto"].assert_not_called()
    spies["s10_draft"].assert_not_called()
    window.close()


def test_canceled_or_failed_upstream_does_not_auto_run_on_continue(
    tmp_path: Path,
) -> None:
    session = _prep(tmp_path, "Canceled")
    # Placeholder canceled/failed markers must not become Continue science.
    (session / "pose_finalization").mkdir()
    (session / "pose_finalization" / "canceled_run").mkdir()
    (session / "blob_features").mkdir()
    (session / "blob_features" / "failed_run").mkdir()

    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)
    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    window._continue_s4_to_s5()
    _wait_page_idle(window.blob_features_page)
    window._continue_s5_to_s6()
    _wait_page_idle(window.combined_features_page)

    assert window.combined_features_page.controller.can_run_extraction() is False
    spies["s5_build"].assert_not_called()
    spies["s6_build"].assert_not_called()
    window.close()


def test_existing_s1_to_s4_continue_paths_unchanged(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window = MainWindow(PreprocessSetupController())

    # S3 shell Continue remains wired to open_pose_finalization (navigation only).
    window._remember_session(session)
    window.open_tracking_review()
    assert window.s3_continue_s4_button.isEnabled() is True
    window.s3_continue_s4_button.click()
    _APPLICATION.processEvents()
    _wait_page_idle(window.finalization_page)
    assert window.pages.currentWidget() is window.s4_shell
    assert window._active_group == GROUP_DATA_PREPARATION
    assert window.finalization_page.controller.state.session_root == session

    # S1→S2 completion handoff still opens pose inference without S2 science start.
    window.wizard.preprocessing_completed.emit(session)
    _APPLICATION.processEvents()
    _wait_page_idle(window.pose_page)
    assert window.pages.currentWidget() is window.pose_page
    assert window.pose_controller.state.session_root == session
    window.close()


@pytest.mark.skipif(not E_SESSION.is_dir(), reason="Session E laboratory artifacts absent")
def test_session_e_continue_traversal_smoke() -> None:
    """Eligible Session E: Continue S4→S10 using existing artifacts only."""

    session = E_SESSION.resolve()
    window = MainWindow(PreprocessSetupController())
    spies = _spy_science_launchers(window)

    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page, timeout_sec=60.0)
    window._continue_s4_to_s5()
    _wait_page_idle(window.blob_features_page, timeout_sec=60.0)
    window._continue_s5_to_s6()
    _wait_page_idle(window.combined_features_page, timeout_sec=60.0)
    window._continue_s6_to_s7()
    _wait_page_idle(window.behavioral_inference_page, timeout_sec=60.0)
    window._continue_s7_to_s8()
    _wait_page_idle(window.behavioral_arbitration_page, timeout_sec=60.0)
    window._continue_s8_to_s9()
    _wait_page_idle(window.results_packaging_page, timeout_sec=60.0)
    window._continue_s9_to_s10()
    _wait_page_idle(window.behavioral_review_page, timeout_sec=60.0)

    assert window.workspace.discovery_root == session
    assert window.behavioral_review_controller.state.session_root == session
    assert window.behavioral_review_controller.state.draft_open is False
    assert window.behavioral_review_controller.state.view_mode == VIEW_MODE_TIMELINE
    for spy in spies.values():
        spy.assert_not_called()
    window.close()
