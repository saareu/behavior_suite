"""Increment A final verification: concurrency, identity, and lifecycle."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtGui import QCloseEvent
from tests.combined_features.helpers import write_joint_session
from tests.tracking_correction.test_review import _completed_s3
from tests.ui._responsiveness_support import (
    APPLICATION,
    Gate,
    destroy_page,
    on_gui_thread,
    silence_modal_dialogs,
    wait_until,
)
from tests.ui.test_blob_features_gui import _write_eligible_s1
from tests.ui.test_combined_features_gui import _patch_upstream_eligible
from tests.ui.test_pose_finalization_gui import _write_accepted_session
from tests.ui.test_pose_inference_page import _run, _summary, _write_s1
from tests.ui.test_s2_s3_handoff import (
    _close_main_window,
    _completed_s2,
    _summary_for_s2,
)

from behavioral_review.pi_report import PI_SOURCE_AUTOMATED, PiReportResult
from behavioral_review.pi_report.discovery import PiReportProjectSummary, PiReportSummary
from blob_features import BlobFeaturesCancelledError, BlobFeaturesError
from combined_features import CombinedFeaturesCancelledError, CombinedFeaturesError
from pose_finalization import PoseFinalizationCancelledError, PoseFinalizationError
from pose_inference.run_discovery import PoseInferenceProjectSummary
from project.service import ProjectService
from tracking_correction.contracts import (
    TrackingCorrectionError,
    TrackingCorrectionRequest,
    TrackingCorrectionResult,
)
from tracking_correction.runner import run_tracking_correction
from ui.controllers.blob_features_controller import BlobFeaturesController
from ui.controllers.combined_features_controller import CombinedFeaturesController
from ui.controllers.pi_report_controller import PiReportController
from ui.controllers.pi_report_support import PiReportRequestIdentity, PiReportUiSettings
from ui.controllers.pose_finalization_controller import PoseFinalizationController
from ui.controllers.pose_inference_controller import PoseInferenceController
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.controllers.tracking_review_controller import TrackingReviewController
from ui.main_window import GROUP_FEATURE_PROCESSING, MainWindow
from ui.pages.behavioral_review_page import BehavioralReviewPage
from ui.pages.blob_features_page import BlobFeaturesPage
from ui.pages.combined_features_page import CombinedFeaturesPage
from ui.pages.pose_finalization_page import PoseFinalizationPage
from ui.pages.pose_inference_page import PoseInferencePage
from ui.pages.project_page import ProjectPage
from ui.pages.tracking_review_page import TrackingReviewPage
from ui.preprocess_wizard import PreprocessWizard

_ = APPLICATION


@pytest.fixture(autouse=True)
def _no_blocking_qt_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    silence_modal_dialogs(monkeypatch)


def _record_gui_thread(page: object, method_name: str, flags: list[bool]) -> None:
    original = getattr(page, method_name)

    def wrapped(*args: object, **kwargs: object) -> object:
        flags.append(on_gui_thread())
        return original(*args, **kwargs)

    setattr(page, method_name, wrapped)


def _two_run_summary(root: Path, first, second) -> PoseInferenceProjectSummary:
    return _summary(root, (first, second))


def test_s2_stale_handoff_cannot_authorize_continue_after_run_change(
    tmp_path: Path,
) -> None:
    _write_s1(tmp_path)
    eligible = _run(tmp_path, "eligible-run")
    ineligible = _run(tmp_path, "ineligible-run")
    gate = Gate()
    apply_threads: list[bool] = []

    def validator(path: Path) -> Path:
        with gate.section(path):
            if Path(path).name == "ineligible-run":
                raise TrackingCorrectionError("ineligible selected run")
            return Path(path).resolve(strict=False)

    controller = PoseInferenceController(
        discovery=lambda _root: _two_run_summary(tmp_path, eligible, ineligible),
        s3_validator=validator,
        s3_finder=lambda _root, _run_dir: None,
    )
    page = PoseInferencePage(controller)
    _record_gui_thread(page, "refresh_from_state", apply_threads)
    page.set_session(tmp_path)
    wait_until(lambda: controller.state.discovery_running is False)
    wait_until(gate.entered.is_set)
    assert controller.state.s3_handoff_running is True
    assert page.continue_s3_button.isEnabled() is False

    first_identity = controller.state.active_s3_handoff_identity
    assert first_identity is not None
    other_id = (
        "ineligible-run"
        if controller.state.selected_run_id == "eligible-run"
        else "eligible-run"
    )
    gate.hold()
    page.runs_table.setEnabled(True)
    if other_id == "eligible-run":
        page.runs_table.selectRow(0)
    else:
        page.runs_table.selectRow(1)
    wait_until(lambda: controller.state.selected_run_id == other_id)
    assert page.continue_s3_button.isEnabled() is False
    assert controller.selected_run_can_feed_s3() is False

    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.selected_run_id == other_id
    if other_id == "ineligible-run":
        assert controller.selected_run_can_feed_s3() is False
        assert page.continue_s3_button.isEnabled() is False
        assert "ineligible" in (controller.selected_run_s3_unavailable_reason() or "")
    else:
        assert controller.selected_run_can_feed_s3() is True
        assert page.continue_s3_button.isEnabled() is True
    assert apply_threads
    assert all(apply_threads)
    destroy_page(page)


def test_s2_stale_success_cannot_enable_continue_for_later_invalid_run(
    tmp_path: Path,
) -> None:
    _write_s1(tmp_path)
    first = _run(tmp_path, "run-a")
    second = _run(tmp_path, "run-b")
    gate = Gate()
    seen: list[str] = []

    def validator(path: Path) -> Path:
        seen.append(Path(path).name)
        with gate.section(path):
            if Path(path).name == "run-b":
                raise TrackingCorrectionError("run-b is not eligible")
            return Path(path).resolve(strict=False)

    controller = PoseInferenceController(
        discovery=lambda _root: _two_run_summary(tmp_path, first, second),
        s3_validator=validator,
        s3_finder=lambda _root, _run_dir: None,
    )
    page = PoseInferencePage(controller)
    page.set_session(tmp_path)
    wait_until(lambda: not controller.state.discovery_running)
    wait_until(gate.entered.is_set)
    controller.select_run("run-a")
    page.refresh_from_state()
    wait_until(gate.entered.is_set)
    gate.hold()
    controller.select_run("run-b")
    page._ensure_s3_handoff_validation()
    page._render_selected_run()
    page._update_enabled()
    assert controller.state.selected_run_id == "run-b"
    assert page.continue_s3_button.isEnabled() is False

    gate.release()
    wait_until(lambda: "run-b" in seen)
    wait_until(lambda: not page.has_running_task)
    assert controller.state.selected_run_id == "run-b"
    assert controller.selected_run_can_feed_s3() is False
    assert page.continue_s3_button.isEnabled() is False
    destroy_page(page)


def test_s2_post_run_s3_navigation_still_lands_on_review(tmp_path: Path) -> None:
    s2_run, s1 = _completed_s2(tmp_path)
    session_root = s1["session_root"]
    release = threading.Event()

    def slow_runner(request: TrackingCorrectionRequest) -> TrackingCorrectionResult:
        release.wait(timeout=8)
        return run_tracking_correction(
            TrackingCorrectionRequest(
                s2_run_dir=request.s2_run_dir,
                dry_run=False,
                timestamp="20260301T160000",
                run_purpose=request.run_purpose,
            )
        )

    pose_controller = PoseInferenceController(
        discovery=lambda _root: _summary_for_s2(s2_run, session_root),
        s3_runner=slow_runner,
    )
    window = MainWindow(
        PreprocessSetupController(),
        pose_controller=pose_controller,
        review_controller=TrackingReviewController(),
    )
    window.show()
    window.open_pose_inference(session_root)
    wait_until(lambda: not window.pose_page.has_running_task)
    pose_controller.select_run(s2_run.name)
    window.pose_page.refresh_from_state()
    wait_until(lambda: not window.pose_page.has_running_task)
    assert window.pose_page.continue_s3_button.isEnabled() is True

    window.pose_page.continue_s3_button.click()
    wait_until(lambda: window.pose_page.task_runner.is_running)
    release.set()
    wait_until(lambda: not window.pose_page.task_runner.is_running, timeout_sec=30)
    wait_until(lambda: window.pages.currentWidget() is window.s3_shell)
    wait_until(lambda: window.review_page.controller.session is not None)
    assert window.review_page.controller.session is not None
    assert window.review_page.controller.session.run_dir.name.endswith("20260301T160000")
    _close_main_window(window)


def test_s1_stale_worker_cannot_mutate_live_project_before_reject(
    tmp_path: Path,
) -> None:
    live = ProjectService().create_project(tmp_path, "LiveOpen")
    stale = ProjectService().create_project(tmp_path, "StaleOpen")
    newer = ProjectService().create_project(tmp_path, "NewerOpen")
    controller = PreprocessSetupController()
    page = ProjectPage(controller)
    gui_flags: list[bool] = []
    _record_gui_thread(page, "refresh_from_state", gui_flags)
    page.existing_directory.setText(str(live.root_dir))
    page._open_project()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is not None
    live_root = controller.state.project.root_dir.resolve()

    gate = Gate()
    real_open = controller._project_service.open_project

    def gated_open(project_dir: Path):
        with gate.section(project_dir):
            return real_open(project_dir)

    controller._project_service.open_project = gated_open  # type: ignore[method-assign]
    page.existing_directory.setText(str(stale.root_dir))
    page._open_project()
    wait_until(gate.entered.is_set)
    assert controller.state.project is not None
    assert controller.state.project.root_dir.resolve() == live_root
    gate.hold()
    page.existing_directory.setText(str(newer.root_dir))
    page._open_project()
    assert controller.state.project.root_dir.resolve() == live_root
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is not None
    assert controller.state.project.root_dir.resolve() == newer.root_dir.resolve()
    assert gui_flags
    assert all(gui_flags)
    destroy_page(page)


def test_s1_failed_open_retry_and_close_during_inflight_open(tmp_path: Path) -> None:
    project = ProjectService().create_project(tmp_path, "RetryOpen")
    controller = PreprocessSetupController()
    wizard = PreprocessWizard(controller)
    page = wizard.project_page
    missing = tmp_path / "missing-project"
    page.existing_directory.setText(str(missing))
    page._open_project()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is None
    assert page.is_valid() is False

    gate = Gate()
    real_open = controller._project_service.open_project

    def gated_open(project_dir: Path):
        with gate.section(project_dir):
            return real_open(project_dir)

    controller._project_service.open_project = gated_open  # type: ignore[method-assign]
    page.existing_directory.setText(str(project.root_dir))
    page._open_project()
    wait_until(gate.entered.is_set)
    assert wizard.has_running_tasks() is True
    assert controller.state.project is None
    gate.release()
    wait_until(lambda: not page.has_running_task)
    assert controller.state.project is not None
    assert page.is_valid() is True
    destroy_page(page)
    wizard.close()
    wizard.deleteLater()
    APPLICATION.processEvents()


def test_s3_stale_worker_cannot_mutate_live_session_before_reject(
    tmp_path: Path,
) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    third_root = tmp_path / "third"
    first_root.mkdir()
    second_root.mkdir()
    third_root.mkdir()
    _s3_dir, _s2, first_s1 = _completed_s3(first_root)
    _completed_s3(second_root)
    _completed_s3(third_root)
    first_session = first_s1["session_root"]
    second_session = second_root / "session"
    third_session = third_root / "session"

    controller = TrackingReviewController()
    page = TrackingReviewPage(controller)
    gui_flags: list[bool] = []
    _record_gui_thread(page, "_render_opened_session", gui_flags)
    page.open_project(first_session)
    wait_until(lambda: controller.session is not None and not page.has_running_task)
    live_run = controller.session.run_dir.resolve()
    live_project = controller.project.session_root.resolve() if controller.project else None

    gate = Gate()
    real_collect = controller.collect_open_snapshot

    def gated_collect(identity):
        with gate.section(identity.target):
            snapshot = real_collect(identity)
            assert controller.session is not None
            assert controller.session.run_dir.resolve() == live_run
            if live_project is not None and controller.project is not None:
                assert controller.project.session_root.resolve() == live_project
            return snapshot

    controller.collect_open_snapshot = gated_collect  # type: ignore[method-assign]
    page.open_project(second_session)
    wait_until(gate.entered.is_set)
    assert controller.session is not None
    assert controller.session.run_dir.resolve() == live_run
    gate.hold()
    page.open_project(third_session)
    assert controller.session.run_dir.resolve() == live_run
    gate.release()
    wait_until(
        lambda: (
            controller.session is not None
            and controller.project is not None
            and controller.project.session_root.resolve() == third_session.resolve()
            and not page.has_running_task
        )
    )
    assert controller.session is not None
    assert controller.session.run_dir.resolve() != live_run
    assert gui_flags
    assert all(gui_flags)
    destroy_page(page)


def test_s3_failed_open_retry_and_close_during_inflight_open(tmp_path: Path) -> None:
    session_root_dir = tmp_path / "ok"
    session_root_dir.mkdir()
    _s3_dir, _s2, s1 = _completed_s3(session_root_dir)
    session = s1["session_root"]
    controller = TrackingReviewController()
    page = TrackingReviewPage(controller)
    page.open_run(tmp_path / "missing-s3-run")
    wait_until(lambda: not page.has_running_task)
    assert controller.session is None

    gate = Gate()
    real_collect = controller.collect_open_snapshot

    def gated_collect(identity):
        with gate.section(identity.target):
            return real_collect(identity)

    controller.collect_open_snapshot = gated_collect  # type: ignore[method-assign]
    page.open_project(session)
    wait_until(gate.entered.is_set)
    event = QCloseEvent()
    page.closeEvent(event)
    assert event.isAccepted() is False
    assert controller.session is None
    gate.release()
    wait_until(lambda: controller.session is not None and not page.has_running_task)
    destroy_page(page)


def _gate_collect(controller: object, method_name: str, gate: Gate) -> None:
    real = getattr(controller, method_name)

    def gated(identity):
        with gate.section(getattr(identity, "session_root", None)):
            return real(identity)

    setattr(controller, method_name, gated)


def test_s4_failure_rediscovery_keeps_run_locked_while_runner_active(
    tmp_path: Path,
) -> None:
    session = tmp_path / "s4-fail"
    _write_accepted_session(session, n_frames=16)
    sci_gate = Gate()
    discovery_gate = Gate()

    def failing_runner(*_args: object, **_kwargs: object) -> object:
        with sci_gate.section("s4-fail"):
            raise PoseFinalizationError("simulated S4 failure")

    controller = PoseFinalizationController(runner=failing_runner)
    window = MainWindow(
        PreprocessSetupController(),
        finalization_controller=controller,
    )
    page = window.finalization_page
    window.show()
    page.set_session(session)
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    _gate_collect(controller, "collect_discovery_snapshot", discovery_gate)

    page.run_button.click()
    wait_until(sci_gate.entered.is_set)
    assert page.run_button.isEnabled() is False
    sci_gate.release()
    wait_until(discovery_gate.entered.is_set)
    assert page.task_runner.is_running or page.discovery_runner.is_running
    assert page.has_running_task is True
    assert page.run_button.isEnabled() is False
    window.set_application_group(GROUP_FEATURE_PROCESSING)
    assert window._hard_navigation_blocked() is True
    discovery_gate.release()
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    wait_until(lambda: not window.review_page.has_running_task)
    window.close()
    window.deleteLater()
    APPLICATION.processEvents()


def test_s4_cancel_rediscovery_preserves_cancel_and_hard_lock(tmp_path: Path) -> None:
    session = tmp_path / "s4-cancel"
    _write_accepted_session(session, n_frames=16)
    entered = threading.Event()
    discovery_gate = Gate()

    def cancellable_runner(
        *_args: object, cancellation_requested=None, **_kwargs: object
    ) -> object:
        entered.set()
        while cancellation_requested is None or not cancellation_requested():
            threading.Event().wait(0.01)
        raise PoseFinalizationCancelledError("canceled at checkpoint")

    controller = PoseFinalizationController(runner=cancellable_runner)
    page = PoseFinalizationPage(controller)
    page.set_session(session)
    wait_until(lambda: not page.has_running_task)
    _gate_collect(controller, "collect_discovery_snapshot", discovery_gate)
    page.run_button.click()
    wait_until(entered.is_set)
    wait_until(lambda: page.cancel_button.isEnabled())
    page.cancel_button.click()
    wait_until(lambda: page._finalization_cancel_requested is True)
    assert page.cancel_button.isEnabled() is False
    wait_until(discovery_gate.entered.is_set)
    assert page.run_button.isEnabled() is False
    assert page.has_running_task is True
    discovery_gate.release()
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    destroy_page(page)


def test_s5_failure_and_cancel_rediscovery_keep_extraction_locked(
    tmp_path: Path,
) -> None:
    session = _write_eligible_s1(tmp_path)
    sci_gate = Gate()
    discovery_gate = Gate()

    def failing_runner(*_args: object, **_kwargs: object) -> object:
        with sci_gate.section("s5-fail"):
            raise BlobFeaturesError("simulated S5 failure")

    controller = BlobFeaturesController(runner=failing_runner)
    page = BlobFeaturesPage(controller)
    page.set_session(session)
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    _gate_collect(controller, "collect_discovery_snapshot", discovery_gate)
    page.run_button.click()
    wait_until(sci_gate.entered.is_set)
    sci_gate.release()
    wait_until(discovery_gate.entered.is_set)
    assert page.has_running_task is True
    assert page.run_button.isEnabled() is False
    discovery_gate.release()
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    destroy_page(page)

    entered = threading.Event()

    def cancellable_runner(
        *_args: object, cancellation_requested=None, **_kwargs: object
    ) -> object:
        entered.set()
        while cancellation_requested is None or not cancellation_requested():
            threading.Event().wait(0.01)
        raise BlobFeaturesCancelledError("canceled at checkpoint")

    cancel_discovery = Gate()
    cancel_controller = BlobFeaturesController(runner=cancellable_runner)
    cancel_page = BlobFeaturesPage(cancel_controller)
    cancel_page.set_session(session)
    wait_until(lambda: not cancel_page.has_running_task)
    _gate_collect(cancel_controller, "collect_discovery_snapshot", cancel_discovery)
    cancel_page.run_button.click()
    wait_until(entered.is_set)
    wait_until(lambda: cancel_page.cancel_button.isEnabled())
    cancel_page.cancel_button.click()
    wait_until(cancel_discovery.entered.is_set)
    assert cancel_page.run_button.isEnabled() is False
    assert cancel_page.has_running_task is True
    cancel_discovery.release()
    wait_until(lambda: not cancel_page.has_running_task)
    assert cancel_page.run_button.isEnabled() is True
    destroy_page(cancel_page)


def test_s6_failure_and_cancel_rediscovery_keep_extraction_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_upstream_eligible(monkeypatch)
    session = write_joint_session(tmp_path / "s6", n_samples=4)["session_root"]
    sci_gate = Gate()
    discovery_gate = Gate()

    def failing_runner(*_args: object, **_kwargs: object) -> object:
        with sci_gate.section("s6-fail"):
            raise CombinedFeaturesError("simulated S6 failure")

    controller = CombinedFeaturesController(runner=failing_runner)
    page = CombinedFeaturesPage(controller)
    page.set_session(session)
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    _gate_collect(controller, "collect_discovery_snapshot", discovery_gate)
    page.run_button.click()
    wait_until(sci_gate.entered.is_set)
    sci_gate.release()
    wait_until(discovery_gate.entered.is_set)
    assert page.has_running_task is True
    assert page.run_button.isEnabled() is False
    discovery_gate.release()
    wait_until(lambda: not page.has_running_task)
    assert page.run_button.isEnabled() is True
    destroy_page(page)

    entered = threading.Event()

    def cancellable_runner(
        *_args: object, cancellation_requested=None, **_kwargs: object
    ) -> object:
        entered.set()
        while cancellation_requested is None or not cancellation_requested():
            threading.Event().wait(0.01)
        raise CombinedFeaturesCancelledError("canceled at checkpoint")

    cancel_discovery = Gate()
    cancel_controller = CombinedFeaturesController(runner=cancellable_runner)
    cancel_page = CombinedFeaturesPage(cancel_controller)
    cancel_page.set_session(session)
    wait_until(lambda: not cancel_page.has_running_task)
    _gate_collect(cancel_controller, "collect_discovery_snapshot", cancel_discovery)
    cancel_page.run_button.click()
    wait_until(entered.is_set)
    wait_until(lambda: cancel_page.cancel_button.isEnabled())
    cancel_page.cancel_button.click()
    wait_until(cancel_discovery.entered.is_set)
    assert cancel_page.run_button.isEnabled() is False
    cancel_discovery.release()
    wait_until(lambda: not cancel_page.has_running_task)
    assert cancel_page.run_button.isEnabled() is True
    destroy_page(cancel_page)


def _pi_summary(session: Path, report_id: str | None) -> PiReportProjectSummary:
    reports: tuple[PiReportSummary, ...] = ()
    if report_id is not None:
        report_dir = session / "results_exports" / report_id
        reports = (
            PiReportSummary(
                report_id=report_id,
                report_dir=report_dir,
                status="completed",
                source_type=PI_SOURCE_AUTOMATED,
                package_run_id="pkg",
                review_run_id=None,
                n_bouts=1,
                created_at_utc="2026-01-01T00:00:00Z",
                completed_at_utc="2026-01-01T00:00:01Z",
                has_manifest=True,
                has_index_html=True,
            ),
        )
    return PiReportProjectSummary(
        session_root=session.resolve(),
        exports_root=(session / "results_exports").resolve(),
        reports=reports,
    )


def test_s10_pi_stale_session_and_out_of_order_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "pi-a"
    second = tmp_path / "pi-b"
    first.mkdir()
    second.mkdir()
    gate = Gate()
    import ui.controllers.pi_report_controller as module

    def gated_summarize(root: Path | str) -> PiReportProjectSummary:
        path = Path(root)
        with gate.section(path):
            report_id = "report-a" if path.resolve() == first.resolve() else "report-b"
            return _pi_summary(path, report_id)

    monkeypatch.setattr(module, "summarize_pi_report_project", gated_summarize)
    page = BehavioralReviewPage(pi_report_controller=PiReportController())
    gui_flags: list[bool] = []
    _record_gui_thread(page, "_populate_pi_reports_table", gui_flags)
    page.controller.state.session_root = first
    page.refresh_from_state()
    wait_until(gate.entered.is_set)
    gate.hold()
    page.controller.state.session_root = second
    page.refresh_from_state()
    gate.release()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    wait_until(
        lambda: (
            page.pi_report_controller.state.project_summary is not None
            and page.pi_report_controller.state.project_summary.session_root.resolve()
            == second.resolve()
        )
    )
    summary = page.pi_report_controller.state.project_summary
    assert summary is not None
    assert summary.reports[0].report_id == "report-b"
    assert gui_flags
    assert all(gui_flags)
    destroy_page(page)


def test_s10_pi_out_of_order_same_session_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "pi-order"
    session.mkdir()
    first_gate = Gate()
    second_started = threading.Event()
    calls = {"n": 0}
    import ui.controllers.pi_report_controller as module

    def sequenced(root: Path | str) -> PiReportProjectSummary:
        calls["n"] += 1
        current = calls["n"]
        if current == 1:
            with first_gate.section(root):
                return _pi_summary(Path(root), "stale-report")
        second_started.set()
        return _pi_summary(Path(root), "fresh-report")

    monkeypatch.setattr(module, "summarize_pi_report_project", sequenced)
    controller = PiReportController()
    first_identity = controller.begin_discovery(session)
    first_snapshot = None

    def collect_first() -> None:
        nonlocal first_snapshot
        first_snapshot = controller.collect_discovery_snapshot(first_identity)

    worker = threading.Thread(target=collect_first)
    worker.start()
    wait_until(first_gate.entered.is_set)
    second_identity = controller.begin_discovery(session)
    second_snapshot = controller.collect_discovery_snapshot(second_identity)
    first_gate.release()
    worker.join(timeout=8)
    assert first_snapshot is not None
    assert controller.apply_discovery_snapshot(first_snapshot) is False
    assert controller.apply_discovery_snapshot(second_snapshot) is True
    assert controller.state.project_summary is not None
    assert controller.state.project_summary.reports[0].report_id == "fresh-report"


def test_s10_pi_refresh_after_report_creation_and_explicit_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "pi-refresh"
    session.mkdir()
    state = {"report_id": None}
    calls = {"n": 0}
    import ui.controllers.pi_report_controller as module

    def counting(root: Path | str) -> PiReportProjectSummary:
        calls["n"] += 1
        return _pi_summary(Path(root), state["report_id"])

    monkeypatch.setattr(module, "summarize_pi_report_project", counting)
    pi = PiReportController()
    page = BehavioralReviewPage(pi_report_controller=pi)
    page.controller.state.session_root = session
    draft_before = page.controller.state.review_run_id
    page.refresh_from_state()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    first_calls = calls["n"]
    assert first_calls >= 1
    assert pi.state.project_summary is not None
    assert pi.state.project_summary.reports == ()

    page.refresh_from_state()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first_calls

    state["report_id"] = "created-report"
    page.refresh_from_state()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first_calls
    assert pi.state.project_summary.reports == ()

    identity = PiReportRequestIdentity.new(
        session_root=session,
        source_kind=PI_SOURCE_AUTOMATED,
        package_run_id="pkg",
        package_dir=session / "pkg",
        review_run_id=None,
        review_run_dir=None,
        report_id="created-report",
        output_dir=session / "results_exports" / "created-report",
        settings=PiReportUiSettings(),
        pinned_source_digests={},
    )
    pi.state.active_identity = identity
    pi.state.task_running = True
    result = PiReportResult(
        report_id="created-report",
        report_dir=session / "results_exports" / "created-report",
        zip_path=None,
        source_type=PI_SOURCE_AUTOMATED,
        package_run_id="pkg",
        review_run_id=None,
        n_bouts=1,
        n_media_succeeded=1,
        n_media_failed=0,
        manifest_path=session / "m.json",
        report_data_path=session / "d.json",
        qc_path=session / "q.json",
        index_html_path=session / "index.html",
    )
    page._on_pi_report_success(result, identity)
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first_calls + 1
    assert pi.state.project_summary is not None
    assert pi.state.project_summary.reports[0].report_id == "created-report"

    state["report_id"] = "explicit-report"
    page._refresh_pi_reports()
    wait_until(lambda: not page.pi_discovery_runner.is_running)
    assert calls["n"] == first_calls + 2
    assert pi.state.project_summary.reports[0].report_id == "explicit-report"
    assert page.controller.state.review_run_id == draft_before
    destroy_page(page)
