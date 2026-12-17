"""S10 layout must fit the allocated window after activation and workspace switches."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
    VIEW_MODE_PUBLISH_EXPORT,
    VIEW_MODE_TIMELINE,
)
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.main_window import MainWindow

# Real Windows geometry is required: offscreen font metrics inflate minima.
_APPLICATION = QApplication.instance() or QApplication([])

E_SESSION = (
    Path(__file__).resolve().parents[2] / "test_cases" / "E_full_session_integration"
)
PACKAGE_E = "results_package__20261029T182538"


@pytest.fixture(autouse=True)
def _no_blocking_qt_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: 0))


def _pump(n: int = 8) -> None:
    for _ in range(n):
        _APPLICATION.processEvents()


def _wait_idle(page, timeout_sec: float = 90.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        _APPLICATION.processEvents()
        if not page.has_running_task:
            return
        time.sleep(0.05)
    raise AssertionError("S10 page stayed busy")


def _right_on_window(window: MainWindow, widget: QWidget) -> int:
    return int(widget.mapTo(window, widget.rect().topRight()).x())


def _assert_visible_inside_window(window: MainWindow, widget: QWidget, label: str) -> None:
    if not widget.isVisible():
        return
    assert widget.width() > 0 and widget.height() > 0, f"{label} has empty geometry"
    right = _right_on_window(window, widget)
    assert right <= window.width() + 2, (
        f"{label} clipped right ({right} > {window.width()})"
    )


def _open_session_e_s10(window: MainWindow) -> None:
    window.open_results_packaging(E_SESSION)
    _pump(12)
    _wait_idle(window.results_packaging_page)
    window._continue_s9_to_s10()
    page = window.behavioral_review_page
    _wait_idle(page)
    _pump(8)
    idx = page.s9_combo.findData(PACKAGE_E)
    assert idx >= 0, "Session E package missing from S10 discovery"
    page.s9_combo.setCurrentIndex(idx)
    page.open_automated_button.click()
    deadline = time.time() + 120.0
    while time.time() < deadline:
        _APPLICATION.processEvents()
        if page.controller.state.editing_session is not None and not page.has_running_task:
            break
        time.sleep(0.05)
    assert page.controller.state.editing_session is not None
    _pump(12)


def _assert_s10_fits(window: MainWindow) -> None:
    page = window.behavioral_review_page
    min_w = int(window.minimumSizeHint().width())
    if _APPLICATION.platformName() == "windows":
        assert min_w <= 1366, f"shell min width {min_w} exceeds 1366"
    for widget, label in (
        (page, "s10_page"),
        (page.view_stack, "view_stack"),
        (page.body_splitter, "body_splitter"),
        (page.timeline_mode_radio, "timeline_radio"),
        (page.gallery_mode_radio, "gallery_radio"),
        (page.bulk_mode_radio, "bulk_radio"),
        (page.publish_mode_radio, "publish_radio"),
        (page.shared_undo_button, "undo"),
        (page.shared_redo_button, "redo"),
        (window.workspace_selector, "workspace_selector"),
    ):
        _assert_visible_inside_window(window, widget, label)
    mode = page.controller.state.view_mode
    if mode == VIEW_MODE_TIMELINE:
        _assert_visible_inside_window(window, page.timeline_rail, "timeline_rail")
        _assert_visible_inside_window(window, page.bouts_group, "bouts_group")
        rail_view = page.timeline_rail.viewport()
        assert rail_view.width() > 0
        assert page.timeline_rail.width() >= 260
    elif mode == VIEW_MODE_GALLERY:
        _assert_visible_inside_window(window, page.gallery_view, "gallery_view")
        assert page.gallery_view.scroll.viewport().width() > 0
        assert not page.timeline_rail.isVisible()
    elif mode == VIEW_MODE_BULK:
        _assert_visible_inside_window(window, page.bulk_gallery_view, "bulk_gallery")
        assert page.bulk_gallery_view.scroll.viewport().width() > 0
        assert not page.timeline_rail.isVisible()
    elif mode == VIEW_MODE_PUBLISH_EXPORT:
        _assert_visible_inside_window(window, page.publish_group, "publish_group")


@pytest.mark.skipif(not E_SESSION.is_dir(), reason="Session E laboratory artifacts absent")
def test_s10_activation_and_workspace_switches_fit_allocated_window() -> None:
    window = MainWindow(PreprocessSetupController())
    try:
        window.show()
        _pump()
        window.showMaximized()
        _pump(12)
        _open_session_e_s10(window)
        page = window.behavioral_review_page
        assert page.controller.state.view_mode == VIEW_MODE_TIMELINE
        _assert_s10_fits(window)

        radios = (
            page.gallery_mode_radio,
            page.bulk_mode_radio,
            page.publish_mode_radio,
            page.timeline_mode_radio,
            page.bulk_mode_radio,
            page.gallery_mode_radio,
            page.timeline_mode_radio,
        )
        for radio in radios:
            radio.click()
            _pump(10)
            _wait_idle(page, timeout_sec=60.0)
            _assert_s10_fits(window)

        page.discovery_toggle.setChecked(True)
        _pump(8)
        _assert_s10_fits(window)
        page.discovery_toggle.setChecked(False)
        _pump(8)
        _assert_s10_fits(window)

        for width, height in ((1366, 768), (1920, 1080)):
            window.showNormal()
            target_w = max(width, int(window.minimumSizeHint().width()))
            window.resize(target_w, max(height, int(window.minimumSizeHint().height())))
            _pump(12)
            if int(window.minimumSizeHint().width()) <= width:
                assert window.width() <= width + 20, (
                    f"window grew to {window.width()} after resize({width}x{height})"
                )
            for radio in (
                page.timeline_mode_radio,
                page.gallery_mode_radio,
                page.bulk_mode_radio,
                page.publish_mode_radio,
            ):
                radio.click()
                _pump(10)
                _wait_idle(page, timeout_sec=60.0)
                _assert_s10_fits(window)
                if int(window.minimumSizeHint().width()) <= width:
                    assert window.width() <= width + 20, (
                        f"window grew to {window.width()} after workspace switch"
                    )
    finally:
        window.behavioral_review_page.shutdown_gallery_surface()
        window.close()
        _pump()
