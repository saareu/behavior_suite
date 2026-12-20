"""Increment A: GUI-thread isolation for session open, handoff, and PI refresh."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from tests.ui._responsiveness_support import (
    APPLICATION,
    SCHEDULE_BUDGET_SEC,
    Gate,
    count_event_loop_ticks,
    destroy_page,
    on_gui_thread,
    silence_modal_dialogs,
    wait_until,
)
from tests.ui.test_pose_inference_page import _run, _summary, _write_s1

from pose_inference.run_discovery import PoseInferenceProjectSummary
from project.service import ProjectService
from ui.controllers.pi_report_controller import PiReportController
from ui.controllers.pose_finalization_controller import (
    FinalizationRequestIdentity,
    PoseFinalizationController,
)
from ui.controllers.pose_inference_controller import PoseInferenceController
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.controllers.tracking_review_controller import TrackingReviewController
from ui.pages.behavioral_review_page import BehavioralReviewPage
from ui.pages.pose_finalization_page import PoseFinalizationPage
from ui.pages.pose_inference_page import PoseInferencePage
from ui.pages.project_page import ProjectPage
from ui.pages.tracking_review_page import TrackingReviewPage

_ = APPLICATION


@pytest.fixture(autouse=True)
def _no_blocking_qt_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    silence_modal_dialogs(monkeypatch)


def test_s2_handoff_validation_runs_outside_gui_thread(tmp_path: Path) -> None:
    _write_s1(tmp_path)
    run = _run(tmp_path, "review-run")
    gate = Gate(blocking=False)
    threads: list[int] = []
    gui_flags: list[bool] = []

    def validator(path: Path) -> Path:
        threads.append(threading.get_ident())
        gui_flags.append(on_gui_thread())
        with gate.section(path):
            return Path(path).resolve(strict=False)

    controller = PoseInferenceController(
        discovery=lambda _root: _summary(tmp_path, (run,)),
        s3_validator=validator,
        s3_finder=lambda _root, _run_dir: None,
    )
    page = PoseInferencePage(controller)
    page.set_session(tmp_path)
    wait_until(lambda: not page.has_running_task)

    assert threads
    assert not any(gui_flags)
    assert controller.selected_run_can_feed_s3() is True
    destroy_page(page)


def test_s2_gui_stays_responsive_during_slow_handoff(tmp_path: Path) -> None:
    _write_s1(tmp_path)
    run = _run(tmp_path, "review-run")
    gate = Gate()

    def validator(path: Path) -> Path:
        with gate.section(path):
            return Path(path).resolve(strict=False)

    controller = PoseInferenceController(
        discovery=lambda _root: _summary(tmp_path, (run,)),
        s3_validator=validator,
        s3_finder=lambda _root, _run_dir: None,
    )
    page = PoseInferencePage(controller)
    page.show()
    page.set_session(tmp_path)
    wait_until(lambda: controller.state.discovery_running is False)
    wait_until(gate.entered.is_set)
    assert controller.state.s3_handoff_running is True
    assert page.continue_s3_button.isEnabled() is False
    assert count_event_loop_ticks() >= 3
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert page.continue_s3_button.isEnabled() is True
    destroy_page(page)


def test_s2_stale_handoff_rejected_after_session_change(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_s1(first)
    _write_s1(second)
    first_run = _run(first, "first-run")
    second_run = _run(second, "second-run")
    gate = Gate()

    def discover(root: Path | str) -> PoseInferenceProjectSummary:
        path = Path(root)
        run = first_run if path.resolve() == first.resolve() else second_run
        return _summary(path, (run,))

    def validator(path: Path) -> Path:
        with gate.section(path):
            return Path(path).resolve(strict=False)

    controller = PoseInferenceController(
        discovery=discover,
        s3_validator=validator,
        s3_finder=lambda _root, _run_dir: None,
    )
    page = PoseInferencePage(controller)
    page.set_session(first)
    wait_until(gate.entered.is_set)
    first_identity = controller.state.active_s3_handoff_identity
    assert first_identity is not None

    gate.hold()
    page.set_session(second)
    wait_until(lambda: controller.state.session_root == second.resolve())
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.selected_run_id == "second-run"
    assert controller.state.session_root == second.resolve()
    destroy_page(page)


def test_s1_page_open_returns_before_validation_finishes(tmp_path: Path) -> None:
    project = ProjectService().create_project(tmp_path, "OpenAsync")
    gate = Gate()
    controller = PreprocessSetupController()
    real_open = controller._project_service.open_project

    def gated_open(project_dir: Path):
        with gate.section(project_dir):
            return real_open(project_dir)

    controller._project_service.open_project = gated_open  # type: ignore[method-assign]
    page = ProjectPage(controller)
    page.existing_directory.setText(str(project.root_dir))
    started = time.perf_counter()
    page._open_project()
    assert time.perf_counter() - started < SCHEDULE_BUDGET_SEC
    assert page.has_running_task is True
    wait_until(gate.entered.is_set)
    assert controller.state.project is None
    assert count_event_loop_ticks() >= 3
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is not None
    assert page.is_valid() is True
    destroy_page(page)


def test_s1_stale_open_rejected_after_newer_request(tmp_path: Path) -> None:
    first = ProjectService().create_project(tmp_path, "FirstOpen")
    second = ProjectService().create_project(tmp_path, "SecondOpen")
    gate = Gate()
    controller = PreprocessSetupController()
    real_open = controller._project_service.open_project

    def gated_open(project_dir: Path):
        with gate.section(project_dir):
            return real_open(project_dir)

    controller._project_service.open_project = gated_open  # type: ignore[method-assign]
    page = ProjectPage(controller)
    page.existing_directory.setText(str(first.root_dir))
    page._open_project()
    wait_until(gate.entered.is_set)
    gate.hold()
    page.existing_directory.setText(str(second.root_dir))
    page._open_project()
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is not None
    assert controller.state.project.root_dir.resolve() == second.root_dir.resolve()
    destroy_page(page)


def test_s3_open_project_schedules_work_off_gui_thread(tmp_path: Path) -> None:
    session = tmp_path / "s3session"
    (session / "tracking_correction").mkdir(parents=True)
    controller = TrackingReviewController()
    page = TrackingReviewPage(controller)
    started = time.perf_counter()
    page.open_project(session)
    assert time.perf_counter() - started < SCHEDULE_BUDGET_SEC
    assert page.has_running_task is True
    wait_until(lambda: not page.has_running_task)
    assert controller.project is not None
    assert controller.project.session_root.resolve() == session.resolve()
    destroy_page(page)


def test_s3_stale_open_rejected_after_newer_request(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    (first / "tracking_correction").mkdir(parents=True)
    (second / "tracking_correction").mkdir(parents=True)
    gate = Gate()
    controller = TrackingReviewController()
    real_collect = controller.collect_open_snapshot

    def gated_collect(identity):
        with gate.section(identity.target):
            return real_collect(identity)

    controller.collect_open_snapshot = gated_collect  # type: ignore[method-assign]
    page = TrackingReviewPage(controller)
    page.open_project(first)
    wait_until(gate.entered.is_set)
    gate.hold()
    page.open_project(second)
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.project is not None
    assert controller.project.session_root.resolve() == second.resolve()
    destroy_page(page)


def test_s4_failure_rediscovery_runs_off_gui_thread(tmp_path: Path) -> None:
    session = tmp_path / "s4"
    session.mkdir()
    controller = PoseFinalizationController()
    page = PoseFinalizationPage(controller)
    page.set_session(session)
    wait_until(lambda: not page.has_running_task)

    threads: list[int] = []
    gui_flags: list[bool] = []
    real_collect = controller.collect_discovery_snapshot

    def recording_collect(identity):
        threads.append(threading.get_ident())
        gui_flags.append(on_gui_thread())
        return real_collect(identity)

    controller.collect_discovery_snapshot = recording_collect  # type: ignore[method-assign]
    identity = FinalizationRequestIdentity(
        request_id="fail-1",
        session_root=session.resolve(),
        s3_run_id="s3",
        s3_run_dir=session / "s3",
    )
    controller.state.active_finalization_identity = identity
    controller.state.task_running = True
    from pose_finalization import PoseFinalizationError

    page._on_run_error(PoseFinalizationError("simulated failure"), identity)
    wait_until(lambda: not page.has_running_task)
    assert threads
    assert not any(gui_flags)
    destroy_page(page)


def test_s10_refresh_from_state_skips_redundant_pi_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "s10"
    session.mkdir()
    calls = {"n": 0}
    import ui.controllers.pi_report_controller as module

    real = module.summarize_pi_report_project

    def counting(root):
        calls["n"] += 1
        return real(root)

    monkeypatch.setattr(module, "summarize_pi_report_project", counting)
    page = BehavioralReviewPage(pi_report_controller=PiReportController())
    page.controller.state.session_root = session
    page.refresh_from_state()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    first = calls["n"]
    assert first >= 1
    page.refresh_from_state()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first
    page._refresh_pi_reports()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first + 1
    destroy_page(page)
