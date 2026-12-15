"""S10 Detailed Timeline rail: terminology, collapse, and lane visibility polish."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMainWindow
from tests.ui.test_behavioral_review_gui import _controller_with_package
from tests.ui.test_bulk_review_sprint2_workspace import _click_radio

from behavioral_review.contracts import CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE
from behavioral_review.source import (
    assert_no_upstream_writes,
    snapshot_upstream_fingerprints,
)
from ui.controllers.behavioral_review_controller import VIEW_MODE_TIMELINE
from ui.pages.behavioral_review_page import BehavioralReviewPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


def _page_with_window(
    tmp_path: Path, *, width: int = 1366, height: int = 768
) -> tuple[BehavioralReviewPage, QMainWindow, object]:
    controller, built = _controller_with_package(tmp_path)
    page = BehavioralReviewPage(controller=controller)
    window = QMainWindow()
    window.setCentralWidget(page)
    window.resize(width, height)
    window.show()
    page.refresh_from_state()
    _APPLICATION.processEvents()
    return page, window, built


def _close_page(page: BehavioralReviewPage, window: QMainWindow) -> None:
    page.shutdown_gallery_surface()
    window.close()
    _APPLICATION.processEvents()


def _load_timeline_window(page: BehavioralReviewPage) -> None:
    controller = page.controller
    win_id = controller.begin_window_request(half_window=20, include_s7=False)
    win = controller.window_worker(win_id)
    assert controller.apply_window_snapshot(win)
    page.refresh_from_state()
    _APPLICATION.processEvents()
    assert controller.state.timeline is not None


def test_behavior_terminology_and_absent_present_labels(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        _click_radio(page.timeline_mode_radio)
        _load_timeline_window(page)

        assert page.apply_exclusive_button.text() == "Apply behavior"
        assert page.channel_combo.findText("Behavior") >= 0
        assert page.channel_combo.findText("exclusive") < 0
        assert page.bout_channel_filter.findText("Behavior") >= 0
        assert page.bout_channel_filter.findText("exclusive") < 0

        # Directional focal→partner labels remain; Exclusive wording is gone.
        timeline = page.controller.state.timeline
        assert timeline is not None
        behavior_lanes = [
            lane
            for lane in timeline.lanes
            if lane.channel not in {CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE}
        ]
        assert behavior_lanes
        for lane in behavior_lanes:
            assert lane.display_name.startswith("Behavior ")
            assert "→" in lane.display_name
            assert "Exclusive" not in lane.display_name

        page.advanced_parallel_toggle.setChecked(True)
        _APPLICATION.processEvents()
        assert page.parallel_pred_combo.findText("Absent") >= 0
        assert page.parallel_pred_combo.findText("Present") >= 0
        assert page.parallel_pred_combo.itemData(0) == 0
        assert page.parallel_pred_combo.itemData(1) == 1
        assert "pred" not in page.apply_parallel_button.text().lower()
    finally:
        _close_page(page, window)


def test_advanced_and_history_sections_collapsed_by_default(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        _click_radio(page.timeline_mode_radio)
        _APPLICATION.processEvents()

        assert page.advanced_parallel_toggle.isChecked() is False
        assert page.advanced_parallel_body.isVisible() is False
        assert page.changed_intervals_toggle.isChecked() is False
        assert page.changed_intervals_body.isVisible() is False

        page.advanced_parallel_toggle.setChecked(True)
        page.changed_intervals_toggle.setChecked(True)
        _APPLICATION.processEvents()
        assert page.advanced_parallel_body.isVisible() is True
        assert page.parallel_channel_combo.isVisible() is True
        assert page.changed_intervals_body.isVisible() is True
        assert page.changed_intervals_label.isVisible() is True

        page.advanced_parallel_toggle.setChecked(False)
        page.changed_intervals_toggle.setChecked(False)
        _APPLICATION.processEvents()
        assert page.advanced_parallel_body.isVisible() is False
        assert page.changed_intervals_body.isVisible() is False
    finally:
        _close_page(page, window)


def test_parallel_lane_visibility_toggle_is_presentation_only(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        assert controller.state.editing_session is not None
        fingerprints = snapshot_upstream_fingerprints(
            controller.state.editing_session.inspection.source
        )
        _click_radio(page.timeline_mode_radio)
        _load_timeline_window(page)

        timeline = controller.state.timeline
        assert timeline is not None
        controller_parallel = [
            lane.lane_id
            for lane in timeline.lanes
            if lane.channel in {CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE}
        ]
        assert controller_parallel, "fixture must include Contact/SBS lanes"
        controller_lane_ids = {lane.lane_id for lane in timeline.lanes}
        controller_seg_count = len(timeline.segments)

        assert page.show_parallel_lanes_check.isChecked() is False
        painted = page.timeline._lanes  # noqa: SLF001
        painted_ids = {lane.lane_id for lane in painted}
        assert painted_ids.isdisjoint(set(controller_parallel))
        assert all(
            lane.channel not in {CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE}
            for lane in painted
        )

        page.show_parallel_lanes_check.setChecked(True)
        _APPLICATION.processEvents()
        painted_on = page.timeline._lanes  # noqa: SLF001
        painted_on_ids = {lane.lane_id for lane in painted_on}
        assert set(controller_parallel).issubset(painted_on_ids)

        page.show_parallel_lanes_check.setChecked(False)
        _APPLICATION.processEvents()

        # Controller scientific timeline state is unchanged by the view toggle.
        after = controller.state.timeline
        assert after is not None
        assert {lane.lane_id for lane in after.lanes} == controller_lane_ids
        assert len(after.segments) == controller_seg_count
        assert after.scientific_values_unchanged is True

        src = controller.state.editing_session.inspection.source
        assert_no_upstream_writes(
            package_dir=src.package_dir,
            s8_run_dir=src.source_s8.run_dir,
            video_path=src.source_video.path if src.source_video else None,
            snapshots=fingerprints,
        )
    finally:
        _close_page(page, window)


def test_rail_omits_redundant_undo_redo(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        _click_radio(page.timeline_mode_radio)
        _APPLICATION.processEvents()
        assert page.controller.state.view_mode == VIEW_MODE_TIMELINE
        assert page.shared_undo_button.isVisible()
        assert page.shared_redo_button.isVisible()
        assert not hasattr(page, "undo_button")
        assert not hasattr(page, "redo_button")
        # Primary behavior controls stay outside the advanced section.
        assert page.exclusive_label_combo.isVisible()
        assert page.apply_exclusive_button.isVisible()
        assert page.trim_button.isVisible()
        assert page.split_button.isVisible()
        assert page.accept_button.isVisible()
        assert page.note_edit.isVisible()
    finally:
        _close_page(page, window)
