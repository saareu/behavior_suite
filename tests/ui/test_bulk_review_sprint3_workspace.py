"""Sprint 3 Interactive Bulk Review workspace: marking, filters, approve, lifecycle."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox
from tests.ui.test_behavioral_review_gui import _controller_with_package
from tests.ui.test_bulk_review_sprint2_workspace import _click_radio
from tests.ui.test_bulk_review_sprint3_controller import _review_controller

from behavioral_review.contracts import (
    BULK_PRESENTATION_FILTER_MARKED,
    BULK_PRESENTATION_FILTER_RETAINED,
    BULK_REVIEW_DECISIONS_FILENAME,
    CORRECTION_EVENTS_FILENAME,
    JOURNAL_CURSOR_FILENAME,
)
from behavioral_review.source import (
    assert_no_upstream_writes,
    snapshot_upstream_fingerprints,
)
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
)
from ui.pages.behavioral_review_page import BehavioralReviewPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


def _enter_writable_bulk(controller, page) -> None:
    page.refresh_from_state()
    _click_radio(page.bulk_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_BULK
    assert controller.state.session_root is not None
    controller.set_reviewer_id("sprint3_reviewer")
    controller.enter_editing_mode()
    controller.create_draft(review_root=controller.state.session_root / "s3_drafts")
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    assert controller.state.bulk_editing_available


def test_inspection_bulk_does_not_create_draft_and_disables_marks(tmp_path: Path) -> None:
    controller, built = _controller_with_package(tmp_path)
    fingerprints = snapshot_upstream_fingerprints(
        controller.state.editing_session.inspection.source
    )
    page = BehavioralReviewPage(controller=controller)
    page.show()
    page.refresh_from_state()
    _click_radio(page.bulk_mode_radio)
    _APPLICATION.processEvents()

    assert controller.state.view_mode == VIEW_MODE_BULK
    assert controller.state.draft_open is False
    assert controller.state.bulk_decision_store is None
    assert controller.state.bulk_editing_available is False
    assert controller.state.bulk_editing_unavailable_reason
    assert "draft" in page.bulk_editing_banner.text().lower() or page.bulk_editing_banner.isVisible()
    assert not page.bulk_approve_button.isEnabled()

    # Cards exist; checkboxes are disabled for inspection.
    cards = list(page.bulk_gallery_view._cards.values())
    assert cards
    assert all(not card.mark_checkbox.isEnabled() for card in cards)

    src = controller.state.editing_session.inspection.source
    assert_no_upstream_writes(
        package_dir=src.package_dir,
        s8_run_dir=src.source_s8.run_dir,
        video_path=src.source_video.path if src.source_video else None,
        snapshots=fingerprints,
    )
    del built


def test_mark_filter_counts_and_workspace_switch_preserve_draft(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        presentation = controller.state.bulk_presentation
        assert presentation is not None
        assert presentation.label_task_count >= 2

        task_ids = [b.task_id_encoded for b in presentation.bindings]
        assert controller.set_bulk_task_marked(task_ids[0], True)
        page.refresh_from_state()
        label_count = controller.state.bulk_label_presentation.aggregates.label_task_count
        pending = controller.state.bulk_label_presentation.aggregates.pending_rejected_count
        assert pending == 1

        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_MARKED)
        page.refresh_from_state()
        shown = controller.state.bulk_presentation.displayed_task_count
        assert shown == 1
        assert (
            controller.state.bulk_label_presentation.aggregates.label_task_count
            == label_count
        )

        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_RETAINED)
        page.refresh_from_state()
        assert controller.state.bulk_presentation.displayed_task_count == label_count - 1

        # Switching Detailed Gallery / Bulk preserves the same draft.
        review_run = controller.state.review_run_id
        _click_radio(page.gallery_mode_radio)
        assert controller.state.view_mode == VIEW_MODE_GALLERY
        assert controller.state.review_run_id == review_run
        _click_radio(page.bulk_mode_radio)
        assert controller.state.view_mode == VIEW_MODE_BULK
        assert controller.state.review_run_id == review_run
        assert controller.state.bulk_decision_store is not None
        assert controller.state.bulk_decision_store.is_marked(task_ids[0])

        # Sidecar persisted; marking must not append scientific journal events.
        draft = controller.state.editing_session.draft
        assert draft is not None
        sidecar = Path(draft.working_dir) / BULK_REVIEW_DECISIONS_FILENAME
        assert sidecar.is_file()
        cursor_seq = int(draft.journal.cursor.cursor_event_seq)
        assert controller.set_bulk_task_marked(task_ids[0], True) is False  # already marked
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_seq
        assert (Path(draft.working_dir) / CORRECTION_EVENTS_FILENAME).exists()
        assert (Path(draft.working_dir) / JOURNAL_CURSOR_FILENAME).exists()


def test_approve_cancel_preserves_science_and_yes_commits(tmp_path: Path, monkeypatch) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        presentation = controller.state.bulk_presentation
        assert presentation is not None
        task_ids = [b.task_id_encoded for b in presentation.bindings]
        controller.set_bulk_task_marked(task_ids[0], True)
        page.refresh_from_state()

        draft = controller.state.editing_session.draft
        assert draft is not None
        cursor_before = int(draft.journal.cursor.cursor_event_seq)

        # Cancel confirmation — no journal mutation.
        monkeypatch.setattr(
            QMessageBox,
            "question",
            staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.No),
        )
        page._bulk_approve_label()
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_before

        # Drive begin+worker synchronously instead of the async runner for determinism.
        identity = controller.begin_bulk_approve_label()
        result = controller.edit_worker(identity)
        assert controller.apply_edit_snapshot(result)
        page.refresh_from_state()
        assert int(draft.journal.cursor.cursor_event_seq) > cursor_before
        assert controller.state.can_undo is True
        label = controller.state.bulk_label_presentation
        assert label is not None
        assert label.historically_applied is True


def test_publish_preview_warns_for_unapplied_pending_marks(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        presentation = controller.state.bulk_presentation
        assert presentation is not None
        task_id = presentation.bindings[0].task_id_encoded
        controller.set_bulk_task_marked(task_id, True)
        preview = controller.build_publish_preview()
        assert preview.pending_bulk_warnings
        assert any("pending" in w.lower() for w in preview.pending_bulk_warnings)


def test_checkbox_toggle_updates_card_without_full_error(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        cards = list(page.bulk_gallery_view._cards.values())
        assert cards
        card = cards[0]
        assert card.mark_checkbox.isEnabled()
        # Prefer the card signal path over brittle QTest checkbox geometry.
        card.mark_toggled.emit(card.card_id, True)
        _APPLICATION.processEvents()
        assert controller.state.bulk_decision_store is not None
        assert controller.state.bulk_decision_store.is_marked(card.task_id_encoded)
        assert card.mark_checkbox.isChecked()
        assert controller.state.bulk_decision_generation >= 1
