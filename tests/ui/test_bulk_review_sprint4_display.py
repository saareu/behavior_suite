"""Sprint 4 display-mode controller wiring (presentation-only; no science mutation)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tests.ui.test_bulk_review_sprint3_controller import _review_controller

from behavioral_review import (
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
)
from ui.controllers.behavioral_review_controller import VIEW_MODE_BULK

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_display_modes_independent_and_do_not_mutate_science(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.refresh_bulk_gallery()
        presentation = controller.state.bulk_presentation
        assert presentation is not None
        inventory_before = controller.state.bulk_inventory
        assert inventory_before is not None
        task_ids = tuple(t.task_id.encode() for t in inventory_before.tasks)
        decision_gen = controller.state.bulk_decision_generation
        bulk_gen = controller.state.bulk_generation

        assert controller.state.bulk_viewing_mode == BULK_VIEW_MODE_FULL_ARENA
        assert controller.state.bulk_show_focal_indicator is True

        controller.set_bulk_viewing_mode(BULK_VIEW_MODE_FOCUSED_CROP)
        assert controller.state.bulk_viewing_mode == BULK_VIEW_MODE_FOCUSED_CROP
        assert controller.state.bulk_show_focal_indicator is True

        controller.set_bulk_show_focal_indicator(False)
        assert controller.state.bulk_viewing_mode == BULK_VIEW_MODE_FOCUSED_CROP
        assert controller.state.bulk_show_focal_indicator is False

        # Four combinations remain independently reachable.
        controller.set_bulk_viewing_mode(BULK_VIEW_MODE_FULL_ARENA)
        controller.set_bulk_show_focal_indicator(True)
        controller.set_bulk_viewing_mode(BULK_VIEW_MODE_FOCUSED_CROP)
        controller.set_bulk_show_focal_indicator(False)

        assert controller.state.bulk_decision_generation == decision_gen
        assert controller.state.bulk_inventory is inventory_before
        assert tuple(t.task_id.encode() for t in inventory_before.tasks) == task_ids
        # Display changes must not rebuild the immutable gallery generation path
        # used for scientific membership (bulk_generation only advances on refresh).
        assert controller.state.bulk_generation == bulk_gen
        assert controller.state.bulk_display_generation >= 1
        assert controller.state.bulk_decision_store is None  # inspection: no draft


def test_display_mode_invalidates_scheduler_token(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.refresh_bulk_gallery()
        scheduler = controller.state.gallery_preview_scheduler
        if scheduler is None:
            pytest.skip("Prepared video unavailable in fixture; scheduler not opened.")
        token_before = scheduler.source_token
        controller.set_bulk_viewing_mode(BULK_VIEW_MODE_FOCUSED_CROP)
        token_after = controller.state.gallery_preview_scheduler.source_token  # type: ignore[union-attr]
        assert token_after != token_before
        assert "focused_crop" in token_after
        controller.set_bulk_show_focal_indicator(False)
        token_off = controller.state.gallery_preview_scheduler.source_token  # type: ignore[union-attr]
        assert "focal_off" in token_off
        assert token_off != token_after
