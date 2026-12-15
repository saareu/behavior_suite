"""Sprint 5C usability: four S10 workspaces, visibility, and layout lifecycle."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMainWindow
from tests.ui.test_behavioral_review_gui import _controller_with_package
from tests.ui.test_bulk_review_sprint2_workspace import _click_radio

from behavioral_review.source import (
    assert_no_upstream_writes,
    snapshot_upstream_fingerprints,
)
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
    VIEW_MODE_PUBLISH_EXPORT,
    VIEW_MODE_TIMELINE,
)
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


def _assert_workspace(page: BehavioralReviewPage, mode: str) -> None:
    assert page.controller.state.view_mode == mode
    assert page.timeline_mode_radio.isChecked() is (mode == VIEW_MODE_TIMELINE)
    assert page.gallery_mode_radio.isChecked() is (mode == VIEW_MODE_GALLERY)
    assert page.bulk_mode_radio.isChecked() is (mode == VIEW_MODE_BULK)
    assert page.publish_mode_radio.isChecked() is (mode == VIEW_MODE_PUBLISH_EXPORT)
    index = {
        VIEW_MODE_TIMELINE: 0,
        VIEW_MODE_GALLERY: 1,
        VIEW_MODE_BULK: 2,
        VIEW_MODE_PUBLISH_EXPORT: 3,
    }[mode]
    assert page.view_stack.currentIndex() == index


def _open_writable_draft(controller, tmp_path: Path, name: str) -> None:
    controller.set_reviewer_id("ws_layout_reviewer")
    controller.enter_editing_mode()
    controller.create_draft(review_root=tmp_path / name)


def test_four_workspace_navigation_and_visibility(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        assert controller.state.editing_session is not None
        fingerprints = snapshot_upstream_fingerprints(
            controller.state.editing_session.inspection.source
        )

        _assert_workspace(page, VIEW_MODE_TIMELINE)
        assert page.viewer_group.isVisible()
        assert page.timeline_rail.isVisible()

        _click_radio(page.gallery_mode_radio)
        _assert_workspace(page, VIEW_MODE_GALLERY)
        assert not page.viewer_group.isVisible()
        assert not page.timeline_rail.isVisible()
        assert page.gallery_view.isVisible()
        assert page.gallery_view.width() >= int(page.width() * 0.55)

        _click_radio(page.bulk_mode_radio)
        _assert_workspace(page, VIEW_MODE_BULK)
        assert not page.viewer_group.isVisible()
        assert not page.timeline_rail.isVisible()
        assert page.bulk_gallery_view.isVisible()
        assert page.bulk_approve_button.isVisible()
        assert page.bulk_counts_label.isVisible()
        assert page.bulk_gallery_view.width() >= int(page.width() * 0.55)

        _click_radio(page.publish_mode_radio)
        _assert_workspace(page, VIEW_MODE_PUBLISH_EXPORT)
        assert not page.viewer_group.isVisible()
        assert not page.timeline_rail.isVisible()
        assert page.publish_button.isVisible()
        assert page.overlay_qc_button.isVisible()
        assert page.pi_export_button.isVisible()
        assert page.legacy_csv_export_button.isVisible()

        _click_radio(page.timeline_mode_radio)
        _assert_workspace(page, VIEW_MODE_TIMELINE)
        assert page.viewer_group.isVisible()
        assert page.timeline_rail.isVisible()
        assert page.evidence_group.isVisible()
        assert page.edits_group.isVisible()

        src = controller.state.editing_session.inspection.source
        assert_no_upstream_writes(
            package_dir=src.package_dir,
            s8_run_dir=src.source_s8.run_dir,
            video_path=src.source_video.path if src.source_video else None,
            snapshots=fingerprints,
        )
    finally:
        _close_page(page, window)


def test_workspace_switch_preserves_controller_draft_and_undo(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        _open_writable_draft(controller, tmp_path, "ws_layout_draft")
        page.refresh_from_state()
        assert controller.state.draft_open
        assert controller.state.editing_session is not None
        session_id = id(controller.state.editing_session)
        draft_id = controller.state.review_run_id
        package_id = controller.state.package_run_id
        lock_before = controller.state.editing_session.draft.lock  # type: ignore[union-attr]

        controller.set_view_mode(VIEW_MODE_BULK)
        page.refresh_from_state()
        assert controller.state.bulk_decision_store is not None
        store_id = id(controller.state.bulk_decision_store)

        controller.set_exclusive_label(
            start_sample_idx=0, end_sample_idx=1, label="nose_to_body"
        )
        assert controller.state.can_undo
        can_redo_before = controller.state.can_redo

        for mode in (
            VIEW_MODE_GALLERY,
            VIEW_MODE_PUBLISH_EXPORT,
            VIEW_MODE_TIMELINE,
            VIEW_MODE_BULK,
        ):
            _click_radio(
                {
                    VIEW_MODE_TIMELINE: page.timeline_mode_radio,
                    VIEW_MODE_GALLERY: page.gallery_mode_radio,
                    VIEW_MODE_BULK: page.bulk_mode_radio,
                    VIEW_MODE_PUBLISH_EXPORT: page.publish_mode_radio,
                }[mode]
            )
            assert id(controller.state.editing_session) == session_id
            assert controller.state.review_run_id == draft_id
            assert controller.state.package_run_id == package_id
            assert controller.state.draft_open
            assert controller.state.editing_session.draft.lock is lock_before  # type: ignore[union-attr]
            assert id(controller.state.bulk_decision_store) == store_id
            assert controller.state.can_undo
            assert controller.state.can_redo == can_redo_before

        controller.undo()
        assert controller.state.can_redo
    finally:
        _close_page(page, window)


def test_open_in_editor_and_conflict_navigate_to_timeline(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        controller.set_view_mode(VIEW_MODE_GALLERY)
        page.refresh_from_state()
        assert controller.state.gallery_index is not None
        card_id = controller.state.gallery_index.cards[0].card_id
        page._gallery_open_in_timeline(card_id)  # noqa: SLF001
        _APPLICATION.processEvents()
        _assert_workspace(page, VIEW_MODE_TIMELINE)
        assert controller.state.gallery_selected_card_id == card_id

        controller.set_view_mode(VIEW_MODE_BULK)
        page.refresh_from_state()
        # Mirror the conflict-dialog "Open first in Detailed Review" action without
        # mutating live bulk_label_presentation aggregates.
        target_sample = 0
        controller.set_view_mode(VIEW_MODE_TIMELINE)
        controller.seek_sample(target_sample)
        page.refresh_from_state()
        _APPLICATION.processEvents()
        _assert_workspace(page, VIEW_MODE_TIMELINE)
        assert int(controller.state.sample_idx) == target_sample
    finally:
        _close_page(page, window)


def test_gallery_playback_pause_resume_and_main_stop(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        page._start_playback()  # noqa: SLF001
        assert page._playing is True  # noqa: SLF001
        _click_radio(page.gallery_mode_radio)
        assert page._playing is False  # noqa: SLF001
        assert not page._playback_timer.isActive()  # noqa: SLF001

        scheduler = controller.state.gallery_preview_scheduler
        assert scheduler is not None
        _click_radio(page.publish_mode_radio)
        assert not page._gallery_preview_timer.isActive()  # noqa: SLF001
        # Publish must pause previews without tearing the scheduler down.
        assert controller.state.gallery_preview_scheduler is scheduler

        _click_radio(page.bulk_mode_radio)
        # Bulk may rebind the shared scheduler token (existing gallery↔bulk contract)
        # but must keep a live scheduler and resume preview activity.
        assert controller.state.gallery_preview_scheduler is not None
        assert controller.state.bulk_presentation is not None
        page._bulk_expand_card(  # noqa: SLF001
            controller.state.bulk_presentation.bindings[0].card_id
        )
        assert page._bulk_expanded_dialog is not None  # noqa: SLF001
        _click_radio(page.gallery_mode_radio)
        assert page._bulk_expanded_dialog is None  # noqa: SLF001
        assert controller.state.gallery_preview_scheduler is not None
    finally:
        _close_page(page, window)


def test_busy_state_does_not_release_lock_on_workspace_switch(tmp_path: Path) -> None:
    page, window, _built = _page_with_window(tmp_path)
    try:
        controller = page.controller
        _open_writable_draft(controller, tmp_path, "busy_ws_draft")
        page.refresh_from_state()
        lock_before = controller.state.editing_session.draft.lock  # type: ignore[union-attr]
        controller.state.publish_running = True
        page._update_enabled()  # noqa: SLF001
        _click_radio(page.gallery_mode_radio)
        _assert_workspace(page, VIEW_MODE_GALLERY)
        assert controller.state.editing_session.draft.lock is lock_before  # type: ignore[union-attr]
        assert controller.state.draft_open
        controller.state.publish_running = False
    finally:
        _close_page(page, window)


def test_gallery_and_bulk_receive_dominant_geometry(tmp_path: Path) -> None:
    for width, height in ((1366, 768), (1920, 1080)):
        page, window, _built = _page_with_window(
            tmp_path / f"{width}x{height}", width=width, height=height
        )
        try:
            content_h = max(1, page.height() - 120)
            content_w = max(1, page.width())

            _click_radio(page.gallery_mode_radio)
            _APPLICATION.processEvents()
            gw = page.gallery_view.width()
            gh = page.gallery_view.height()
            assert gw >= int(content_w * 0.70)
            assert gh >= int(content_h * 0.45)
            assert not page.viewer_group.isVisible()

            _click_radio(page.bulk_mode_radio)
            _APPLICATION.processEvents()
            bw = page.bulk_gallery_view.width()
            bh = page.bulk_gallery_view.height()
            assert bw >= int(content_w * 0.70)
            assert bh >= int(content_h * 0.40)
            assert page.bulk_approve_button.isVisible()
            assert page.bulk_counts_label.isVisible()
        finally:
            _close_page(page, window)


def _widget_rect_on_page(page: BehavioralReviewPage, widget) -> tuple[int, int, int, int]:
    top_left = widget.mapTo(page, widget.rect().topLeft())
    return (
        int(top_left.x()),
        int(top_left.y()),
        int(widget.width()),
        int(widget.height()),
    )


def _assert_fully_inside_page(page: BehavioralReviewPage, widget, *, label: str) -> None:
    x, y, w, h = _widget_rect_on_page(page, widget)
    assert w > 0 and h > 0, f"{label} has empty geometry"
    assert x >= 0, f"{label} clipped left ({x})"
    assert y >= 0, f"{label} clipped top ({y})"
    assert x + w <= page.width() + 1, f"{label} clipped right ({x + w} > {page.width()})"
    assert y + h <= page.height() + 1, f"{label} clipped bottom ({y + h} > {page.height()})"


def test_detailed_timeline_controls_reachable_at_laptop_and_desktop(
    tmp_path: Path,
) -> None:
    primary_edit_controls = (
        "edit_start_spin",
        "edit_end_spin",
        "use_playhead_start_button",
        "use_playhead_end_button",
        "exclusive_label_combo",
        "apply_exclusive_button",
        "trim_button",
        "split_button",
        "accept_button",
        "reject_button",
        "unreviewed_button",
        "note_edit",
        "add_note_button",
    )
    advanced_edit_controls = (
        "parallel_channel_combo",
        "parallel_pred_combo",
        "apply_parallel_button",
    )
    for width, height in ((1366, 768), (1920, 1080)):
        page, window, _built = _page_with_window(
            tmp_path / f"timeline_{width}x{height}", width=width, height=height
        )
        try:
            # Collapse discovery chrome so the timeline body gets the laptop budget.
            page.discovery_toggle.setChecked(False)
            _APPLICATION.processEvents()
            _click_radio(page.timeline_mode_radio)
            _APPLICATION.processEvents()

            assert page.timeline_v_splitter.isVisible()
            assert page.body_splitter.isVisible()
            assert page.timeline_rail.isVisible()
            assert page.viewer_group.isVisible()
            assert page.bouts_group.isVisible()
            assert page.edits_group.isVisible()

            # Video can be reduced to prioritize timeline editing.
            page.timeline_v_splitter.setSizes([320, 160, 220])
            _APPLICATION.processEvents()
            before = list(page.timeline_v_splitter.sizes())
            assert len(before) == 3
            assert before[0] >= 200
            page.timeline_v_splitter.setSizes([140, 200, 300])
            _APPLICATION.processEvents()
            after = list(page.timeline_v_splitter.sizes())
            assert after[0] < before[0]
            assert after[2] > before[2]

            # Horizontal splitter remains draggable.
            h_before = list(page.body_splitter.sizes())
            page.body_splitter.setSizes([h_before[0] - 40, h_before[1] + 40])
            _APPLICATION.processEvents()
            h_after = list(page.body_splitter.sizes())
            assert h_after != h_before

            _assert_fully_inside_page(page, page.bouts_group, label="bouts_group")
            _assert_fully_inside_page(page, page.bout_table, label="bout_table")
            assert page.bout_table.height() >= 48

            rail_view = page.timeline_rail.viewport()
            for name in primary_edit_controls:
                widget = getattr(page, name)
                assert widget.isVisible(), name
                # Mapped through the scroll area: widget may sit below the viewport
                # and still be reachable by scrolling the rail independently.
                assert widget.width() > 0 and widget.height() > 0, name
                mapped = widget.mapTo(rail_view, widget.rect().topLeft())
                assert mapped.x() >= -1, f"{name} horizontally clipped in rail"
                assert mapped.x() + widget.width() <= rail_view.width() + 2, (
                    f"{name} overflows rail width"
                )

            # Advanced Contact/SBS controls are collapsed by default but reachable.
            assert not page.advanced_parallel_body.isVisible()
            page.advanced_parallel_toggle.setChecked(True)
            _APPLICATION.processEvents()
            for name in advanced_edit_controls:
                widget = getattr(page, name)
                assert widget.isVisible(), name
                assert widget.width() > 0 and widget.height() > 0, name
                mapped = widget.mapTo(rail_view, widget.rect().topLeft())
                assert mapped.x() >= -1, f"{name} horizontally clipped in rail"
                assert mapped.x() + widget.width() <= rail_view.width() + 2, (
                    f"{name} overflows rail width"
                )

            # Shared top Undo/Redo remain the only undo controls.
            assert page.shared_undo_button.isVisible()
            assert page.shared_redo_button.isVisible()
            assert not hasattr(page, "undo_button")
            assert not hasattr(page, "redo_button")

            # Right panel scrolls independently of the main timeline body.
            bar = page.timeline_rail.verticalScrollBar()
            if bar.maximum() > 0:
                bar.setValue(bar.maximum())
                _APPLICATION.processEvents()
                assert bar.value() == bar.maximum()
                bar.setValue(0)
                _APPLICATION.processEvents()

            # Window minimum must remain fit-able at the target viewport.
            hint = page.minimumSizeHint()
            assert hint.width() <= width, f"min width {hint.width()} > {width}"
            assert hint.height() <= height, f"min height {hint.height()} > {height}"
        finally:
            _close_page(page, window)


def test_timeline_splitter_sizes_persist_across_workspace_switch(
    tmp_path: Path,
) -> None:
    page, window, _built = _page_with_window(tmp_path, width=1366, height=768)
    try:
        page.discovery_toggle.setChecked(False)
        _APPLICATION.processEvents()
        _click_radio(page.timeline_mode_radio)
        _APPLICATION.processEvents()

        page.timeline_v_splitter.setSizes([160, 220, 300])
        page.body_splitter.setSizes([850, 400])
        _APPLICATION.processEvents()
        page._remember_timeline_splitter_sizes()  # noqa: SLF001
        saved_v = list(page._timeline_v_sizes)  # noqa: SLF001
        saved_h = list(page._body_h_sizes)  # noqa: SLF001

        _click_radio(page.gallery_mode_radio)
        _APPLICATION.processEvents()
        assert not page.timeline_rail.isVisible()

        _click_radio(page.timeline_mode_radio)
        _APPLICATION.processEvents()
        restored_v = list(page.timeline_v_splitter.sizes())
        restored_h = list(page.body_splitter.sizes())
        assert restored_v == saved_v or all(
            abs(a - b) <= 2 for a, b in zip(restored_v, saved_v, strict=True)
        )
        assert restored_h == saved_h or all(
            abs(a - b) <= 2 for a, b in zip(restored_h, saved_h, strict=True)
        )
    finally:
        _close_page(page, window)
