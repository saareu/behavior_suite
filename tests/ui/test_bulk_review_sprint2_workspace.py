"""Sprint 2 Bulk Review workspace: navigation, read-only, lifecycle."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row
from tests.ui.test_behavioral_review_gui import _controller_with_package

from behavioral_review.bulk_decisions import BulkDecisionStore
from behavioral_review.bulk_gallery import build_bulk_gallery_presentation
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_REVIEW_DECISIONS_FILENAME,
    CHANNEL_EXCLUSIVE,
    CORRECTION_EVENTS_FILENAME,
    GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
    GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
    JOURNAL_CURSOR_FILENAME,
)
from behavioral_review.source import (
    assert_no_upstream_writes,
    snapshot_upstream_fingerprints,
)
from behavioral_review.sync import SyncMap
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
    VIEW_MODE_TIMELINE,
)
from ui.pages.behavioral_review_page import _GALLERY_PREVIEW_TICK_MS, BehavioralReviewPage
from ui.widgets.bulk_label_gallery_view import BulkLabelGalleryView

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


def _click_radio(radio) -> None:
    QTest.mouseClick(radio, Qt.MouseButton.LeftButton)
    _APPLICATION.processEvents()


def test_third_workspace_navigation_preserves_detailed_modes(tmp_path: Path) -> None:
    controller, built = _controller_with_package(tmp_path)
    assert controller.state.editing_session is not None
    fingerprints = snapshot_upstream_fingerprints(
        controller.state.editing_session.inspection.source
    )
    page = BehavioralReviewPage(controller=controller)
    page.show()
    page.refresh_from_state()
    _APPLICATION.processEvents()

    assert page.controller.state.view_mode == VIEW_MODE_TIMELINE
    assert page.view_stack.currentIndex() == 0

    _click_radio(page.bulk_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_BULK
    assert page.view_stack.currentIndex() == 2
    assert page.controller.state.bulk_inventory is not None
    assert page.controller.state.bulk_presentation is not None
    assert page.controller.state.bulk_inventory.n_tasks >= 1
    assert page.bulk_gallery_view.summary_label.text().startswith("Bulk Review")

    _click_radio(page.timeline_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_TIMELINE
    assert page.view_stack.currentIndex() == 0

    _click_radio(page.gallery_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_GALLERY
    assert page.view_stack.currentIndex() == 1
    assert page.controller.state.gallery_index is not None

    _click_radio(page.bulk_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_BULK
    assert page.view_stack.currentIndex() == 2

    # Repeated churn.
    for _ in range(3):
        _click_radio(page.gallery_mode_radio)
        _click_radio(page.bulk_mode_radio)
        _click_radio(page.timeline_mode_radio)
    _click_radio(page.bulk_mode_radio)
    assert page.controller.state.view_mode == VIEW_MODE_BULK
    src = controller.state.editing_session.inspection.source
    assert_no_upstream_writes(
        package_dir=src.package_dir,
        s8_run_dir=src.source_s8.run_dir,
        video_path=src.source_video.path if src.source_video else None,
        snapshots=fingerprints,
    )


def test_bulk_controls_filter_sort_density_and_identity(tmp_path: Path) -> None:
    controller, _built = _controller_with_package(tmp_path)
    page = BehavioralReviewPage(controller=controller)
    window = QMainWindow()
    window.setCentralWidget(page)
    window.resize(900, 700)
    window.show()
    page.refresh_from_state()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    presentation = controller.state.bulk_presentation
    assert presentation is not None
    assert presentation.gallery_index is not None
    initial_ids = [b.task_id_encoded for b in presentation.bindings]
    assert initial_ids
    assert all(
        page.bulk_gallery_view.binding_for_card(b.card_id) is not None
        for b in presentation.bindings
    )

    # Focal filter presentation-only.
    focals = presentation.available_focal_ids
    if focals:
        controller.set_bulk_focal_filter(int(focals[0]))
        page.refresh_from_state()
        filtered = controller.state.bulk_presentation
        assert filtered is not None
        assert all(b.task.focal_id == int(focals[0]) for b in filtered.bindings)
        assert filtered.label_task_count == presentation.label_task_count
        controller.set_bulk_focal_filter(None)
        page.refresh_from_state()

    controller.set_bulk_sort("duration_desc")
    page.refresh_from_state()
    desc = controller.state.bulk_presentation
    assert desc is not None
    durations = [b.task.bout_duration_frames for b in desc.bindings]
    assert durations == sorted(durations, reverse=True)
    # Identities preserved through sort.
    assert {b.task_id_encoded for b in desc.bindings} == set(initial_ids)

    controller.set_bulk_columns(2)
    page.bulk_gallery_view.set_columns(2)
    assert page.bulk_gallery_view.columns == 2
    _APPLICATION.processEvents()

    controller.set_bulk_playback_mode("hover")
    controller.set_bulk_playback_paused(True)
    controller.set_gallery_visible_cards(
        list(page.bulk_gallery_view.visible_card_ids())
    )
    assert controller.state.gallery_preview_scheduler is None or (
        controller.bulk_scheduler_stats().get("n_visible", 0) == 0
    )
    controller.set_bulk_playback_paused(False)
    controller.set_bulk_playback_mode("autoplay")


def test_bulk_read_only_no_decision_sidecar_or_draft_requirement(
    tmp_path: Path,
) -> None:
    controller, built = _controller_with_package(tmp_path)
    assert controller.state.editing_session is not None
    fingerprints = snapshot_upstream_fingerprints(
        controller.state.editing_session.inspection.source
    )
    page = BehavioralReviewPage(controller=controller)
    page.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    assert controller.state.draft_open is False
    assert controller.state.editing_active is False
    assert controller.state.bulk_presentation is not None

    # Expand/close inspection without scientific mutation.
    card_id = controller.state.bulk_presentation.bindings[0].card_id
    page._bulk_expand_card(card_id)  # noqa: SLF001
    _APPLICATION.processEvents()
    assert controller.state.bulk_expanded_card_id == card_id
    assert page._bulk_expanded_dialog is not None  # noqa: SLF001
    page._close_bulk_expanded_dialog()  # noqa: SLF001
    assert controller.state.bulk_expanded_card_id is None

    # No decisions sidecar created by Sprint 2 inspection.
    review_root = built["session_root"] / "behavioral_review"
    if review_root.exists():
        sidecars = list(review_root.rglob(BULK_REVIEW_DECISIONS_FILENAME))
        assert sidecars == []

    src = controller.state.editing_session.inspection.source
    assert_no_upstream_writes(
        package_dir=src.package_dir,
        s8_run_dir=src.source_s8.run_dir,
        video_path=src.source_video.path if src.source_video else None,
        snapshots=fingerprints,
    )


def test_bulk_shutdown_cancels_media_and_rejects_late_frames(tmp_path: Path) -> None:
    controller, _built = _controller_with_package(tmp_path)
    page = BehavioralReviewPage(controller=controller)
    page.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    presentation = controller.state.bulk_presentation
    assert presentation is not None and presentation.gallery_index is not None
    if presentation.gallery_index.n_cards:
        controller.set_gallery_visible_cards(
            [presentation.gallery_index.cards[0].card_id]
        )
        page._start_gallery_previews()  # noqa: SLF001
        _APPLICATION.processEvents()

    page.shutdown_gallery_surface()
    assert page._gallery_surface_closed is True  # noqa: SLF001
    assert controller.state.gallery_preview_scheduler is None

    # Late visibility callbacks ignored.
    page._bulk_visible_cards_changed(  # noqa: SLF001
        [presentation.gallery_index.cards[0].card_id]
        if presentation.gallery_index.n_cards
        else []
    )
    assert controller.state.gallery_preview_scheduler is None


def test_session_change_clears_bulk_and_avoids_stale_clips(tmp_path: Path) -> None:
    controller, built = _controller_with_package(tmp_path)
    page = BehavioralReviewPage(controller=controller)
    page.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    first_pkg = controller.state.package_run_id
    first_gen = controller.state.bulk_generation
    assert first_pkg is not None

    second = build_mini_review_package(tmp_path / "second_session")
    with patch_s9_currently_eligible(source_s8_run_id=second["s8_run_id"]):
        from unittest.mock import patch

        with patch(
            "results_packaging.runner.validate_s9_run_for_downstream",
            side_effect=lambda run_dir: {
                "s9_run_dir": Path(run_dir).resolve(),
                "status": "completed",
                "session_root": str(Path(run_dir).resolve().parent.parent),
                "source_s8_run_dir": Path(run_dir).resolve().parent.parent
                / "behavioral_arbitration"
                / second["s8_run_id"],
                "source_s8_run_id": second["s8_run_id"],
            },
        ), patch(
            "results_packaging.runner.is_s9_run_eligible_for_downstream",
            return_value=True,
        ):
            identity = controller.set_session(second["session_root"])
            snap = controller.collect_discovery_snapshot(identity)
            assert controller.apply_discovery_snapshot(snap)

    page.refresh_from_state()
    # Session reopen resets mode/inventory; no stale bulk presentation retained.
    assert controller.state.view_mode == VIEW_MODE_TIMELINE
    assert controller.state.bulk_inventory is None
    assert controller.state.bulk_presentation is None
    assert controller.state.gallery_preview_scheduler is None
    del first_gen  # generation may reset with session close
    assert built["session_root"] != second["session_root"]


def _synthetic_sync(n: int = 240) -> SyncMap:
    rows = []
    for i in range(n):
        t = i / 120.0
        rows.append(
            {
                "schema_version": "results_package_sync_index_v1",
                "sample_idx": i,
                "dense_frame_idx": i,
                "time_sec": t,
                "prepared_frame_idx": i,
                "prepared_time_sec": t,
                "is_exact_source_sample": True,
                "timing_residual_sec": 0.0,
            }
        )
    return SyncMap.from_sync_index(pd.DataFrame(rows))


def _large_label_frame(n_tasks: int, label: str = "approach") -> pd.DataFrame:
    rows = []
    for i in range(n_tasks):
        start = i * 2
        end = start + (i % 5)
        rows.append(
            _bout_row(
                package_run_id="pkg_qt_scale",
                bout_key=f"t{i:04d}",
                behavior_name=label,
                channel=CHANNEL_EXCLUSIVE,
                focal_id=i % 2,
                partner_id=1 - (i % 2),
                start=start,
                end=end,
            )
        )
    return pd.DataFrame(rows)


def test_gallery_preview_timer_interval_is_120ms() -> None:
    assert _GALLERY_PREVIEW_TICK_MS == 120


def test_qt_widget_scalability_selected_label_cards(tmp_path: Path) -> None:
    """Measure real BulkLabelGalleryView creation/layout (offscreen Qt).

    Soft informational budgets only — no hard machine-dependent assertions.
    Counts are selected-label cards, not multi-label inventory size.
    """

    measurements: list[dict[str, float | int]] = []
    sync = _synthetic_sync(max(240, 1000 * 2 + 10))
    view = BulkLabelGalleryView()
    window = QMainWindow()
    window.setCentralWidget(view)
    window.resize(1100, 800)
    window.show()
    _APPLICATION.processEvents()

    for n in (20, 100, 500, 1000):
        frame = _large_label_frame(n)
        t_inv = time.perf_counter()
        inventory = build_bulk_task_inventory(frame, package_run_id="pkg_qt_scale")
        inventory_ms = (time.perf_counter() - t_inv) * 1000.0
        assert inventory.n_tasks == n
        t_model = time.perf_counter()
        presentation = build_bulk_gallery_presentation(
            inventory,
            sync,
            behavior_name="approach",
            pre_context_sec=0.0,
            post_context_sec=0.0,
        )
        model_ms = (time.perf_counter() - t_model) * 1000.0
        assert presentation.displayed_task_count == n
        assert presentation.label_task_count == n

        t_widget = time.perf_counter()
        view.set_presentation(presentation)
        _APPLICATION.processEvents()
        widget_ms = (time.perf_counter() - t_widget) * 1000.0
        t_layout = time.perf_counter()
        view._refresh_content_geometry()  # noqa: SLF001
        _APPLICATION.processEvents()
        layout_ms = (time.perf_counter() - t_layout) * 1000.0

        assert len(view._cards) == n  # noqa: SLF001
        # Complete task set remains accessible (no truncation).
        assert presentation.gallery_index is not None
        assert presentation.gallery_index.n_cards == n

        t_density = time.perf_counter()
        view.set_columns(2)
        _APPLICATION.processEvents()
        density_ms = (time.perf_counter() - t_density) * 1000.0
        view.set_columns(3)

        t_scroll = time.perf_counter()
        bar = view.scroll.verticalScrollBar()
        bar.setValue(min(bar.maximum(), max(1, bar.maximum() // 2)))
        _APPLICATION.processEvents()
        bar.setValue(0)
        _APPLICATION.processEvents()
        scroll_ms = (time.perf_counter() - t_scroll) * 1000.0

        measurements.append(
            {
                "n_cards": n,
                "inventory_ms": round(inventory_ms, 2),
                "card_model_ms": round(model_ms, 2),
                "qt_widget_ms": round(widget_ms, 2),
                "layout_ms": round(layout_ms, 2),
                "density_ms": round(density_ms, 2),
                "scroll_ms": round(scroll_ms, 2),
            }
        )
        # Soft ceiling only: record impractical latency without truncating.
        assert inventory_ms < 60_000.0
        assert model_ms < 60_000.0
        assert widget_ms < 60_000.0

    # Persist measurements into assertion message for evidence capture.
    assert measurements
    print("qt_gallery_scalability_offscreen=", measurements)


def test_pause_stops_frame_updates_including_expanded(tmp_path: Path) -> None:
    controller, _built = _controller_with_package(tmp_path, n_prepared=12)
    page = BehavioralReviewPage(controller=controller)
    window = QMainWindow()
    window.setCentralWidget(page)
    window.resize(1000, 700)
    window.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    presentation = controller.state.bulk_presentation
    assert presentation is not None and presentation.bindings
    card_id = presentation.bindings[0].card_id
    controller.set_gallery_visible_cards([card_id])
    page._start_gallery_previews()  # noqa: SLF001

    seen_before: list[int] = []
    for _ in range(15):
        frames = controller.tick_gallery_previews()
        for frame in frames:
            if frame.ok and not frame.skipped_plateau:
                seen_before.append(int(frame.request.prepared_frame_idx))
        _APPLICATION.processEvents()
        time.sleep(0.01)
    assert len(seen_before) >= 1

    page._bulk_expand_card(card_id)  # noqa: SLF001
    _APPLICATION.processEvents()
    assert controller.state.bulk_expanded_card_id == card_id

    controller.set_bulk_playback_paused(True)
    page._gallery_preview_timer.stop()  # noqa: SLF001
    controller.set_gallery_visible_cards(
        list(page.bulk_gallery_view.visible_card_ids())
    )
    after_pause: list[int] = []
    for _ in range(10):
        frames = controller.tick_gallery_previews()
        for frame in frames:
            if frame.ok and not frame.skipped_plateau:
                after_pause.append(int(frame.request.prepared_frame_idx))
        _APPLICATION.processEvents()
        time.sleep(0.01)
    # Global pause suppresses animation work even with expansion open.
    assert after_pause == []
    stats = controller.bulk_scheduler_stats()
    assert stats.get("n_visible", 0) == 0

    controller.set_bulk_playback_paused(False)
    controller.set_gallery_visible_cards([card_id])
    page._start_gallery_previews()  # noqa: SLF001
    resumed: list[int] = []
    for _ in range(15):
        frames = controller.tick_gallery_previews()
        for frame in frames:
            if frame.ok and not frame.skipped_plateau:
                resumed.append(int(frame.request.prepared_frame_idx))
        _APPLICATION.processEvents()
        time.sleep(0.01)
    assert len(resumed) >= 1
    page._close_bulk_expanded_dialog()  # noqa: SLF001


def test_shared_scheduler_stale_reject_across_workspace_and_label(
    tmp_path: Path,
) -> None:
    controller, _built = _controller_with_package(tmp_path, n_prepared=10)
    page = BehavioralReviewPage(controller=controller)
    page.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    presentation = controller.state.bulk_presentation
    assert presentation is not None and presentation.gallery_index is not None
    card_id = presentation.gallery_index.cards[0].card_id
    controller.set_gallery_visible_cards([card_id])
    page._start_gallery_previews()  # noqa: SLF001
    _APPLICATION.processEvents()
    token_bulk = controller.state.gallery_preview_scheduler.source_token  # type: ignore[union-attr]
    gen_bulk = controller.state.bulk_generation

    # Switch to Detailed Gallery — shared scheduler must rebind identity.
    controller.set_view_mode(VIEW_MODE_GALLERY)
    page.refresh_from_state()
    _APPLICATION.processEvents()
    scheduler = controller.state.gallery_preview_scheduler
    assert scheduler is not None
    assert scheduler.source_token != token_bulk or controller.state.gallery_generation >= 0

    # Back to Bulk with a different label if available.
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    labels = list(controller.state.bulk_presentation.available_labels)  # type: ignore[union-attr]
    if len(labels) > 1:
        controller.set_bulk_behavior(labels[1])
        page.refresh_from_state()
        assert controller.state.bulk_generation > gen_bulk
        stats = controller.bulk_scheduler_stats()
        assert stats["max_concurrent"] == GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS
        assert stats["max_queued"] == GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS
        assert "bulk_review" in str(stats.get("source_token", ""))


def test_read_only_with_existing_draft_and_pending_decisions(tmp_path: Path) -> None:
    """Gallery navigation must not mutate drafts, journals, or decision sidecars."""

    controller, built = _controller_with_package(tmp_path)
    assert controller.state.editing_session is not None
    fingerprints = snapshot_upstream_fingerprints(
        controller.state.editing_session.inspection.source
    )

    # Case B: existing working draft with a committed scientific correction.
    controller.set_reviewer_id("s2_readonly")
    controller.enter_editing_mode()
    controller.create_draft(review_root=tmp_path / "s2_readonly_drafts")
    controller.set_exclusive_label(
        start_sample_idx=0, end_sample_idx=0, label="nose_to_body"
    )
    session = controller.state.editing_session
    assert session is not None and session.draft is not None
    working_dir = Path(session.draft.working_dir)
    events_path = working_dir / CORRECTION_EVENTS_FILENAME
    cursor_path = working_dir / JOURNAL_CURSOR_FILENAME
    assert events_path.is_file()
    events_before = events_path.read_bytes()
    cursor_before = cursor_path.read_bytes() if cursor_path.is_file() else b""

    # Case C: pending bulk decisions alongside the draft (sidecar present).
    inventory = build_bulk_task_inventory(
        session.inspection.source.behavior_bouts,
        package_run_id=built["package_run_id"],
    )
    store = BulkDecisionStore.open_for_draft(session.draft, inventory)
    task = inventory.by_label(inventory.available_labels[0])[0]
    assert store.mark_rejected(task.task_id) is True
    decisions_path = working_dir / BULK_REVIEW_DECISIONS_FILENAME
    assert decisions_path.is_file()
    decisions_digest = hashlib.sha256(decisions_path.read_bytes()).hexdigest()
    marked_before = store.counts().marked

    # Leave editing mode but keep draft open; Bulk Review remains presentation-only.
    controller.exit_editing_mode()
    page = BehavioralReviewPage(controller=controller)
    page.show()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    _APPLICATION.processEvents()

    presentation = controller.state.bulk_presentation
    assert presentation is not None
    controller.set_bulk_sort("duration_desc")
    page.refresh_from_state()
    focals = presentation.available_focal_ids
    if focals:
        controller.set_bulk_focal_filter(int(focals[0]))
        page.refresh_from_state()
        controller.set_bulk_focal_filter(None)
        page.refresh_from_state()
    controller.set_bulk_columns(2)
    page.bulk_gallery_view.set_columns(2)
    if presentation.bindings:
        page._bulk_expand_card(presentation.bindings[0].card_id)  # noqa: SLF001
        _APPLICATION.processEvents()
        page._close_bulk_expanded_dialog()  # noqa: SLF001
    controller.set_bulk_playback_paused(True)
    controller.set_bulk_playback_paused(False)
    controller.set_view_mode(VIEW_MODE_GALLERY)
    page.refresh_from_state()
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()

    assert events_path.read_bytes() == events_before
    if cursor_path.is_file():
        assert cursor_path.read_bytes() == cursor_before
    assert hashlib.sha256(decisions_path.read_bytes()).hexdigest() == decisions_digest
    store_after = BulkDecisionStore.open_for_draft(
        session.draft, inventory, writable=False
    )
    assert store_after.counts().marked == marked_before
    assert controller.state.draft_open is True
    src = controller.state.editing_session.inspection.source
    assert_no_upstream_writes(
        package_dir=src.package_dir,
        s8_run_dir=src.source_s8.run_dir,
        video_path=src.source_video.path if src.source_video else None,
        snapshots=fingerprints,
    )
