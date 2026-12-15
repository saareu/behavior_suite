"""Product Quality Sprint 4 Increment B — Explicit Reopen last session."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from ui.continuity.resume_context import (
    CONTINUITY_RESUME_SCHEMA,
    S10_WORKSPACE_GALLERY,
    S10_WORKSPACE_TIMELINE,
    ContinuityResumeContext,
    resolve_s10_workspace_for_reopen,
)
from ui.continuity.resume_store import ContinuityResumeStore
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
from workspace.models import RecentTargetEntry, build_legacy_self_project_catalog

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


def _settings(tmp_path: Path, name: str = "continuity.ini") -> QSettings:
    return QSettings(str(tmp_path / name), QSettings.Format.IniFormat)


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


def _window_with_store(tmp_path: Path) -> tuple[MainWindow, ContinuityResumeStore]:
    settings = _settings(tmp_path)
    window = MainWindow(PreprocessSetupController())
    store = ContinuityResumeStore(settings)
    window._continuity_store = store
    window._refresh_continuity_summary()
    return window, store


def _spy_science_launchers(window: MainWindow) -> dict[str, MagicMock]:
    def _boom(label: str) -> MagicMock:
        return MagicMock(
            side_effect=AssertionError(f"{label} must not start from Continuity")
        )

    spies = {
        "s4_build": _boom("S4 finalization"),
        "s5_build": _boom("S5 extraction"),
        "s6_build": _boom("S6 extraction"),
        "s7_build": _boom("S7 inference"),
        "s8": _boom("S8 arbitration"),
        "s9": _boom("S9 packaging"),
        "s10_auto": _boom("S10 automated open"),
        "s10_draft": _boom("S10 draft open"),
    }
    window.finalization_page.controller.build_request = spies["s4_build"]  # type: ignore[method-assign]
    window.blob_features_page.controller.build_request = spies["s5_build"]  # type: ignore[method-assign]
    window.combined_features_page.controller.build_request = spies["s6_build"]  # type: ignore[method-assign]
    window.behavioral_inference_page.controller.build_request = spies["s7_build"]  # type: ignore[method-assign]
    window.behavioral_arbitration_page.controller.begin_arbitration_launch = spies["s8"]  # type: ignore[method-assign]
    window.results_packaging_page.controller.begin_packaging_launch = spies["s9"]  # type: ignore[method-assign]
    window.behavioral_review_controller.begin_open_automated = spies["s10_auto"]  # type: ignore[method-assign]
    window.behavioral_review_controller.begin_open_draft = spies["s10_draft"]  # type: ignore[method-assign]
    return spies


def _context_for_session(
    session: Path,
    *,
    subsystem: str,
    s10_workspace: str | None = None,
) -> ContinuityResumeContext:
    catalog = build_legacy_self_project_catalog(session)
    session_id = catalog.sessions[0].session_id
    return ContinuityResumeContext(
        project_id=catalog.project.project_id,
        session_id=session_id,
        analysis_target_id=f"session:{session_id}",
        project_root=session,
        session_root=session,
        discovery_root=session,
        display_name=catalog.sessions[0].display_name,
        last_subsystem=subsystem,  # type: ignore[arg-type]
        s10_workspace=s10_workspace,
    )


def test_continuity_store_round_trip(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    store = ContinuityResumeStore(_settings(tmp_path))
    ctx = _context_for_session(session, subsystem="s7", s10_workspace=None)
    store.save(ctx)
    loaded = store.load()
    assert loaded is not None
    assert loaded.schema_version == CONTINUITY_RESUME_SCHEMA
    assert loaded.session_root == session
    assert loaded.last_subsystem == "s7"
    assert loaded.s10_workspace is None
    recent = loaded.to_recent_entry()
    assert isinstance(recent, RecentTargetEntry)
    assert recent.session_root == session


def test_missing_malformed_and_unsupported_settings(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = ContinuityResumeStore(settings)
    assert store.load() is None

    settings.setValue(store.settings_key, "{not-json")
    settings.sync()
    assert store.load() is None

    settings.setValue(store.settings_key, json.dumps({"schema_version": "continuity_resume_v0"}))
    settings.sync()
    assert store.load() is None

    settings.setValue(
        store.settings_key,
        json.dumps(
            {
                "schema_version": CONTINUITY_RESUME_SCHEMA,
                "project_id": "x",
                "session_id": "y",
                "analysis_target_id": "session:y",
                "project_root": str(tmp_path),
                "session_root": str(tmp_path),
                "discovery_root": str(tmp_path),
                "display_name": "Broken",
                "last_subsystem": "s99",
            }
        ),
    )
    settings.sync()
    assert store.load() is None


def test_no_automatic_session_activation_at_startup(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    settings = _settings(tmp_path)
    ContinuityResumeStore(settings).save(
        _context_for_session(session, subsystem="s5")
    )
    window = MainWindow(PreprocessSetupController())
    window._continuity_store = ContinuityResumeStore(settings)
    window._refresh_continuity_summary()
    assert window.workspace.session_id is None
    assert window.workspace.discovery_root is None
    assert window._session_root is None
    assert "Last session:" in window.workspace_selector._continuity_summary.text()
    assert window.workspace_selector._reopen_last_button.isEnabled() is True
    window.close()


def test_navigation_updates_latest_session_subsystem_pairing(tmp_path: Path) -> None:
    session_a = _prep(tmp_path, "A")
    session_b = _prep(tmp_path, "B")
    window, store = _window_with_store(tmp_path)

    window.open_pose_finalization(session_a)
    _wait_page_idle(window.finalization_page)
    saved = store.load()
    assert saved is not None
    assert saved.session_root == session_a
    assert saved.last_subsystem == "s4"

    window.open_blob_features(session_a)
    _wait_page_idle(window.blob_features_page)
    saved = store.load()
    assert saved is not None
    assert saved.session_root == session_a
    assert saved.last_subsystem == "s5"

    window.open_combined_features(session_b)
    _wait_page_idle(window.combined_features_page)
    saved = store.load()
    assert saved is not None
    assert saved.session_root == session_b
    assert saved.last_subsystem == "s6"
    window.close()


def test_failed_open_does_not_overwrite_valid_continuity(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    before = store.load()
    assert before is not None
    assert before.last_subsystem == "s4"

    missing = tmp_path / "missing_session"
    # Hard-busy blocks navigation without changing Continuity.
    window.finalization_page.controller.state.task_running = True
    window.finalization_page.refresh_from_state()
    window.open_blob_features(missing)
    after = store.load()
    assert after is not None
    assert after.session_root == before.session_root
    assert after.last_subsystem == "s4"
    window.finalization_page.controller.state.task_running = False
    window.close()


@pytest.mark.parametrize(
    ("subsystem", "opener", "page_attr", "group"),
    [
        ("s2", "open_pose_inference", "pose_page", GROUP_DATA_PREPARATION),
        ("s4", "open_pose_finalization", "s4_shell", GROUP_DATA_PREPARATION),
        ("s5", "open_blob_features", "blob_features_page", GROUP_FEATURE_PROCESSING),
        ("s6", "open_combined_features", "combined_features_page", GROUP_FEATURE_PROCESSING),
        (
            "s7",
            "open_behavioral_inference",
            "behavioral_inference_page",
            GROUP_BEHAVIORAL_INFERENCE,
        ),
        (
            "s8",
            "open_behavioral_arbitration",
            "behavioral_arbitration_page",
            GROUP_BEHAVIORAL_INFERENCE,
        ),
        (
            "s9",
            "open_results_packaging",
            "results_packaging_page",
            GROUP_RESULTS_REVIEW,
        ),
        (
            "s10",
            "open_behavioral_review",
            "behavioral_review_page",
            GROUP_RESULTS_REVIEW,
        ),
    ],
)
def test_explicit_reopen_into_supported_subsystem(
    tmp_path: Path,
    subsystem: str,
    opener: str,
    page_attr: str,
    group: str,
) -> None:
    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    spies = _spy_science_launchers(window)

    getattr(window, opener)(session)
    page = getattr(window, page_attr)
    idle_target = (
        window.finalization_page if page_attr == "s4_shell" else page
    )
    _wait_page_idle(idle_target)
    saved = store.load()
    assert saved is not None
    assert saved.last_subsystem == subsystem

    # Simulate restart: new window, Continuity present, no auto-activation.
    window.close()
    window2, _store2 = _window_with_store(tmp_path)
    window2._continuity_store = store
    window2._refresh_continuity_summary()
    spies2 = _spy_science_launchers(window2)
    assert window2.workspace.discovery_root is None

    window2.reopen_last_session()
    _APPLICATION.processEvents()
    dest = getattr(window2, page_attr)
    idle2 = window2.finalization_page if page_attr == "s4_shell" else dest
    _wait_page_idle(idle2)
    assert window2.pages.currentWidget() is dest
    assert window2._active_group == group
    assert window2.workspace.discovery_root == session
    assert window2._session_root == session
    for spy in spies2.values():
        spy.assert_not_called()
    for spy in spies.values():
        spy.assert_not_called()
    window2.close()


def test_reopen_s3_and_s1(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    window.open_pose_inference(session)
    _wait_page_idle(window.pose_page)
    window.open_tracking_review()
    saved = store.load()
    assert saved is not None
    assert saved.last_subsystem == "s3"
    window.close()

    window2, _ = _window_with_store(tmp_path)
    window2._continuity_store = store
    window2._refresh_continuity_summary()
    window2.reopen_last_session()
    _APPLICATION.processEvents()
    assert window2.pages.currentWidget() is window2.s3_shell
    assert window2.workspace.discovery_root == session
    window2.close()

    store.save(_context_for_session(session, subsystem="s1"))
    window3, _ = _window_with_store(tmp_path)
    window3._continuity_store = store
    window3.reopen_last_session()
    _APPLICATION.processEvents()
    assert window3.pages.currentWidget() is window3.wizard
    assert window3.workspace.discovery_root == session
    window3.close()


def test_missing_session_root_fails_closed(tmp_path: Path) -> None:
    session = _prep(tmp_path, "Gone")
    window, store = _window_with_store(tmp_path)
    store.save(_context_for_session(session, subsystem="s5"))
    # Remove the session after Continuity was written.
    for child in sorted(session.rglob("*"), reverse=True):
        if child.is_file():
            child.unlink()
        else:
            child.rmdir()
    session.rmdir()

    before_root = window.workspace.discovery_root
    window.reopen_last_session()
    _APPLICATION.processEvents()
    assert window.workspace.discovery_root == before_root
    assert window.workspace.session_id is None
    window.close()


def test_failed_reopen_preserves_current_workspace(tmp_path: Path) -> None:
    current = _prep(tmp_path, "Current")
    missing = tmp_path / "Missing"
    missing.mkdir()
    (missing / "preprocess").mkdir()
    window, store = _window_with_store(tmp_path)
    window.open_blob_features(current)
    _wait_page_idle(window.blob_features_page)
    assert window.workspace.discovery_root == current

    # Point Continuity at a path that will fail propose_restore after deletion.
    ctx = _context_for_session(missing, subsystem="s9")
    store.save(ctx)
    for child in sorted(missing.rglob("*"), reverse=True):
        if child.is_file():
            child.unlink()
        else:
            child.rmdir()
    missing.rmdir()

    window.reopen_last_session()
    _APPLICATION.processEvents()
    assert window.workspace.discovery_root == current
    assert window.pages.currentWidget() is window.blob_features_page
    assert window.blob_features_page.controller.state.session_root == current
    window.close()


def test_busy_navigation_guards_block_reopen(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    other = _prep(tmp_path, "Other")
    window, store = _window_with_store(tmp_path)
    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    store.save(_context_for_session(other, subsystem="s6"))

    window.finalization_page.controller.state.task_running = True
    window.finalization_page.refresh_from_state()
    before = window.pages.currentWidget()
    window.reopen_last_session()
    _APPLICATION.processEvents()
    assert window.pages.currentWidget() is before
    assert window.workspace.discovery_root == session
    window.finalization_page.controller.state.task_running = False
    window.close()


def test_s10_workspace_restore_without_draft_or_package(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    spies = _spy_science_launchers(window)
    window.open_behavioral_review(session)
    _wait_page_idle(window.behavioral_review_page)
    window.behavioral_review_controller.set_view_mode(VIEW_MODE_GALLERY)
    window.behavioral_review_page.view_mode_changed.emit(VIEW_MODE_GALLERY)
    saved = store.load()
    assert saved is not None
    assert saved.last_subsystem == "s10"
    assert saved.s10_workspace == S10_WORKSPACE_GALLERY
    window.close()

    window2, _ = _window_with_store(tmp_path)
    window2._continuity_store = store
    spies2 = _spy_science_launchers(window2)
    window2.reopen_last_session()
    _wait_page_idle(window2.behavioral_review_page)
    state = window2.behavioral_review_controller.state
    assert state.session_root == session
    assert state.view_mode == VIEW_MODE_GALLERY
    assert state.draft_open is False
    assert state.editing_session is None
    spies2["s10_auto"].assert_not_called()
    spies2["s10_draft"].assert_not_called()
    for spy in spies.values():
        spy.assert_not_called()
    window2.close()


def test_invalid_s10_workspace_falls_back_to_timeline(tmp_path: Path) -> None:
    assert resolve_s10_workspace_for_reopen("not-a-mode") == S10_WORKSPACE_TIMELINE
    assert resolve_s10_workspace_for_reopen(None) == S10_WORKSPACE_TIMELINE

    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    ctx = _context_for_session(
        session, subsystem="s10", s10_workspace=S10_WORKSPACE_TIMELINE
    )
    # Bypass validator to simulate a stale/hand-edited payload field after load path
    # by saving timeline then forcing controller restore via helper.
    store.save(ctx)
    window.close()

    window2, _ = _window_with_store(tmp_path)
    window2._continuity_store = store
    # Monkeypatch loaded workspace to an invalid value through resolve path.
    original = ContinuityResumeStore.load

    def _load_invalid(self: ContinuityResumeStore) -> ContinuityResumeContext | None:
        loaded = original(self)
        if loaded is None:
            return None
        return loaded.model_copy(update={"s10_workspace": None})

    ContinuityResumeStore.load = _load_invalid  # type: ignore[method-assign]
    try:
        window2.reopen_last_session()
        _wait_page_idle(window2.behavioral_review_page)
        assert window2.behavioral_review_controller.state.view_mode == VIEW_MODE_TIMELINE
    finally:
        ContinuityResumeStore.load = original  # type: ignore[method-assign]
    window2.close()


def test_open_recent_still_works(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window, _store = _window_with_store(tmp_path)
    target = window.workspace_controller.open_session_path(session, require_preprocess=True)
    assert target.discovery_root == session
    assert window.workspace_controller.recent_targets
    entry = window.workspace_controller.recent_targets[0]
    window.workspace_controller.clear_workspace()
    assert window.workspace.discovery_root is None
    restored = window.workspace_controller.activate_recent(entry)
    assert restored.discovery_root == session
    window.close()


def test_increment_a_continue_regression(tmp_path: Path) -> None:
    session = _prep(tmp_path)
    window, store = _window_with_store(tmp_path)
    spies = _spy_science_launchers(window)
    window.open_pose_finalization(session)
    _wait_page_idle(window.finalization_page)
    window._continue_s4_to_s5()
    _wait_page_idle(window.blob_features_page)
    assert window.blob_features_page.controller.state.session_root == session
    saved = store.load()
    assert saved is not None
    assert saved.last_subsystem == "s5"
    spies["s5_build"].assert_not_called()
    window.close()


@pytest.mark.skipif(not E_SESSION.is_dir(), reason="Session E laboratory artifacts absent")
def test_session_e_restart_reopen_smoke() -> None:
    """Restart/reopen smoke: Continuity into S10 Timeline on Session E."""

    session = E_SESSION.resolve()
    settings_path = session.parent / "_pq_sprint4_increment_b_continuity.ini"
    if settings_path.exists():
        settings_path.unlink()
    settings = QSettings(str(settings_path), QSettings.Format.IniFormat)
    store = ContinuityResumeStore(settings)

    window = MainWindow(PreprocessSetupController())
    window._continuity_store = store
    spies = _spy_science_launchers(window)
    window.open_results_packaging(session)
    _wait_page_idle(window.results_packaging_page, timeout_sec=60.0)
    window._continue_s9_to_s10()
    _wait_page_idle(window.behavioral_review_page, timeout_sec=60.0)
    saved = store.load()
    assert saved is not None
    assert saved.session_root == session
    assert saved.last_subsystem == "s10"
    assert saved.s10_workspace == S10_WORKSPACE_TIMELINE
    window.close()

    # Simulated restart
    window2 = MainWindow(PreprocessSetupController())
    window2._continuity_store = store
    window2._refresh_continuity_summary()
    spies2 = _spy_science_launchers(window2)
    assert window2.workspace.discovery_root is None
    window2.reopen_last_session()
    _wait_page_idle(window2.behavioral_review_page, timeout_sec=60.0)
    assert window2.workspace.discovery_root == session
    assert window2.pages.currentWidget() is window2.behavioral_review_page
    state = window2.behavioral_review_controller.state
    assert state.session_root == session
    assert state.view_mode == VIEW_MODE_TIMELINE
    assert state.draft_open is False
    assert state.editing_session is None
    for spy in list(spies.values()) + list(spies2.values()):
        spy.assert_not_called()
    window2.close()
