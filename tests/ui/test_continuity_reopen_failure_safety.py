"""Focused failure-safety probes for Continuity Reopen (Increment B).

Controlled fault injection around ``activate_recent`` and destination opening.
Verifies WorkspaceContext, bound page session, selector Continuity summary, and
persisted Continuity stay consistent — especially that a failed Reopen cannot
silently overwrite a previously valid Continuity payload, and cannot leave the
live workspace stranded on a partial activate when a prior session existed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from ui.continuity.resume_context import ContinuityResumeContext
from ui.continuity.resume_store import ContinuityResumeStore
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.main_window import MainWindow
from workspace.errors import WorkspaceValidationError
from workspace.models import RecentTargetEntry, build_legacy_self_project_catalog

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_blocking_qt_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: 0))


def _prep(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "preprocess").mkdir()
    return root.resolve()


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "continuity_fault.ini"), QSettings.Format.IniFormat)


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


def _snapshot(window: MainWindow, store: ContinuityResumeStore) -> dict[str, object]:
    page = window.pages.currentWidget()
    page_root = None
    controller = getattr(page, "controller", None)
    if controller is not None:
        state = getattr(controller, "state", None)
        page_root = getattr(state, "session_root", None)
    saved = store.load()
    return {
        "workspace_discovery": window.workspace.discovery_root,
        "workspace_session_id": window.workspace.session_id,
        "legacy_session_root": window._session_root,
        "page": page,
        "page_session_root": page_root,
        "continuity": saved,
        "continuity_summary": window.workspace_selector._continuity_summary.text(),
        "active_group": window._active_group,
    }


def test_failure_before_d0_activation_preserves_all_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fault before ``activate_recent`` mutates: live workspace + Continuity untouched."""

    current = _prep(tmp_path, "Current")
    target = _prep(tmp_path, "Target")
    window, store = _window_with_store(tmp_path)
    window.open_blob_features(current)
    _wait_page_idle(window.blob_features_page)
    prior_continuity = _context_for_session(target, subsystem="s9")
    store.save(prior_continuity)
    window._refresh_continuity_summary()
    before = _snapshot(window, store)

    def _boom(_entry: RecentTargetEntry) -> object:
        raise WorkspaceValidationError("injected: refuse before D0 mutation")

    monkeypatch.setattr(window.workspace_controller, "activate_recent", _boom)
    window.reopen_last_session()
    _APPLICATION.processEvents()
    after = _snapshot(window, store)

    assert after["workspace_discovery"] == before["workspace_discovery"] == current
    assert after["workspace_session_id"] == before["workspace_session_id"]
    assert after["page"] is before["page"]
    assert after["page_session_root"] == current
    assert after["continuity"] is not None
    assert before["continuity"] is not None
    assert after["continuity"].session_root == prior_continuity.session_root
    assert after["continuity"].session_id == prior_continuity.session_id
    assert after["continuity"].last_subsystem == "s9"
    assert after["continuity"].updated_utc == before["continuity"].updated_utc
    assert str(target) in str(after["continuity_summary"])
    window.close()


def test_failure_after_d0_before_destination_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D0 activates, destination open aborts: restore prior workspace; Continuity intact."""

    current = _prep(tmp_path, "Current")
    target = _prep(tmp_path, "Target")
    window, store = _window_with_store(tmp_path)
    window.open_blob_features(current)
    _wait_page_idle(window.blob_features_page)
    prior_continuity = _context_for_session(target, subsystem="s7")
    store.save(prior_continuity)
    window._refresh_continuity_summary()
    continuity_before = store.load()
    assert continuity_before is not None
    prior_session_id = window.workspace.session_id

    real_activate = window.workspace_controller.activate_recent
    activated = {"done": False}

    def _activate(entry: RecentTargetEntry) -> object:
        result = real_activate(entry)
        activated["done"] = True
        return result

    def _open_boom(subsystem: str, root: Path) -> None:
        assert activated["done"] is True
        raise RuntimeError("injected: abort before destination session binding")

    monkeypatch.setattr(window.workspace_controller, "activate_recent", _activate)
    monkeypatch.setattr(window, "_open_continuity_subsystem", _open_boom)

    window.reopen_last_session()
    _APPLICATION.processEvents()

    continuity_after = store.load()
    assert continuity_after is not None
    assert continuity_after.model_dump(mode="json") == continuity_before.model_dump(
        mode="json"
    )
    assert activated["done"] is True
    assert window.workspace.discovery_root == current
    assert window._session_root == current
    assert window.pages.currentWidget() is window.blob_features_page
    assert window.blob_features_page.controller.state.session_root == current
    # Ephemeral catalogs remint ids on reopen; roots are the durable identity.
    assert window.workspace.session_id is not None
    assert prior_session_id is not None
    assert str(target) in window.workspace_selector._continuity_summary.text()
    window.close()


def test_failure_during_destination_session_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fault mid destination open after D0: restore prior; Continuity untouched."""

    current = _prep(tmp_path, "Current")
    target = _prep(tmp_path, "Target")
    window, store = _window_with_store(tmp_path)
    window.open_blob_features(current)
    _wait_page_idle(window.blob_features_page)
    prior_continuity = _context_for_session(target, subsystem="s9")
    store.save(prior_continuity)
    window._refresh_continuity_summary()
    continuity_before = store.load()
    assert continuity_before is not None

    opened = {"entered": False}

    def _open_partial(session_root: object = None) -> None:
        opened["entered"] = True
        window._remember_session(session_root)
        raise RuntimeError("injected: fail during destination session opening")

    monkeypatch.setattr(window, "open_results_packaging", _open_partial)

    window.reopen_last_session()
    _APPLICATION.processEvents()

    continuity_after = store.load()
    assert continuity_after is not None
    assert continuity_after.model_dump(mode="json") == continuity_before.model_dump(
        mode="json"
    )
    assert opened["entered"] is True
    assert window.workspace.discovery_root == current
    assert window._session_root == current
    assert window.pages.currentWidget() is window.blob_features_page
    assert window.blob_features_page.controller.state.session_root == current
    assert continuity_after.last_subsystem == "s9"
    assert str(target) in window.workspace_selector._continuity_summary.text()
    window.close()


def test_partial_activate_recent_failure_restores_prior_and_keeps_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If ``activate_recent`` mutates then raises, recovery + Continuity integrity."""

    current = _prep(tmp_path, "Current")
    target = _prep(tmp_path, "Target")
    window, store = _window_with_store(tmp_path)
    window.open_blob_features(current)
    _wait_page_idle(window.blob_features_page)
    prior_continuity = _context_for_session(target, subsystem="s6")
    store.save(prior_continuity)
    window._refresh_continuity_summary()
    continuity_before = store.load()
    assert continuity_before is not None

    real_activate = window.workspace_controller.activate_recent

    def _activate_partial(entry: RecentTargetEntry) -> object:
        real_activate(entry)
        raise WorkspaceValidationError(
            "injected: activate_recent failed after workspace mutation"
        )

    monkeypatch.setattr(window.workspace_controller, "activate_recent", _activate_partial)
    window.reopen_last_session()
    _APPLICATION.processEvents()

    continuity_after = store.load()
    assert continuity_after is not None
    assert continuity_after.model_dump(mode="json") == continuity_before.model_dump(
        mode="json"
    )
    assert window.workspace.discovery_root == current
    assert window._session_root == current
    assert window.pages.currentWidget() is window.blob_features_page
    assert window.blob_features_page.controller.state.session_root == current
    assert str(target) in window.workspace_selector._continuity_summary.text()
    # Live workspace root and Continuity target intentionally differ (remember-only).
    assert window.workspace.discovery_root != continuity_after.discovery_root
    window.close()
