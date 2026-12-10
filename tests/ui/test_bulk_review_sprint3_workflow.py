"""Sprint 3 Interactive Bulk Review — single complete controller workflow.

Drives ``BehavioralReviewController`` headlessly (Qt optional/offscreen) through
the Sprint 3 gallery marking / approval / reopen / reconciliation path. Science
authority remains in Core (``inspect_bulk_label_review_state``, journal cursor).

**Synthetic eligibility:** disposable mini S9 packages use the same test-only
``patch_s9_currently_eligible`` / discovery eligibility patches as other Sprint 3
UI suites; this is not laboratory acceptance.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tests.ui.test_bulk_review_sprint3_controller import (
    _review_controller,
    _run_edit,
    _start_draft,
)

from behavioral_review.bulk_reopen import inspect_bulk_label_review_state
from behavioral_review.contracts import (
    BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
    BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED,
    BULK_PRESENTATION_FILTER_MARKED,
    BULK_PRESENTATION_FILTER_RETAINED,
    BULK_REVIEW_DECISIONS_FILENAME,
    BULK_STAGING_MODE_REOPENED,
)
from ui.controllers.behavioral_review_controller import (
    BULK_OUTCOME_CONFLICT,
    BULK_OUTCOME_SUCCESS,
    VIEW_MODE_BULK,
    BehavioralReviewUiError,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _core_review_state(controller):
    session = controller.state.editing_session
    store = controller.state.bulk_decision_store
    inventory = controller.state.bulk_inventory
    behavior = controller.state.bulk_behavior_name
    assert session is not None and store is not None and inventory is not None
    assert behavior
    return inspect_bulk_label_review_state(
        session, store, inventory, behavior_name=behavior
    )


def test_bulk_review_sprint3_complete_controller_workflow(tmp_path: Path) -> None:
    """End-to-end Sprint 3 controller workflow (inspection → publish warnings)."""

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        # --- 1. Bulk inspection without draft (read-only; no silent draft) ---
        controller.set_view_mode(VIEW_MODE_BULK)
        inventory = controller.ensure_bulk_inventory()
        assert inventory is not None
        reviewable = tuple(inventory.available_labels)
        assert "approach" in reviewable
        second_labels = [lb for lb in reviewable if lb != "approach"]
        second_label = second_labels[0] if second_labels else None
        assert controller.state.draft_open is False
        assert controller.ensure_bulk_decision_store() is None
        assert controller.state.bulk_editing_available is False
        approach_tasks = inventory.by_label("approach")
        task0 = next(t for t in approach_tasks if t.focal_id == 0)
        task1 = next(t for t in approach_tasks if t.focal_id == 1)
        with pytest.raises(BehavioralReviewUiError):
            controller.mark_bulk_task_rejected(task0.task_id.encode())

        # --- 2. Writable draft ---
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_bulk_behavior("approach")
        store = controller.ensure_bulk_decision_store()
        assert store is not None and store.writable
        draft = controller.state.editing_session.draft
        assert draft is not None
        decisions_path = Path(draft.working_dir) / BULK_REVIEW_DECISIONS_FILENAME
        cursor_seq = int(draft.journal.cursor.cursor_event_seq)

        # --- 3. Mark false positives on both focals (approach) ---
        assert controller.mark_bulk_task_rejected(task0.task_id.encode()) is True
        assert controller.mark_bulk_task_rejected(task1.task_id.encode()) is True
        assert (
            controller.state.bulk_label_presentation.aggregates.pending_rejected_count
            == 2
        )
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_seq

        # --- 4. Filters / sort: complete inventory counts unchanged ---
        label_n = controller.state.bulk_label_presentation.aggregates.label_task_count
        inventory_n = inventory.n_tasks
        controller.set_bulk_sort("duration_desc")
        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_MARKED)
        assert (
            controller.state.bulk_label_presentation.aggregates.label_task_count
            == label_n
        )
        assert controller.state.bulk_inventory.n_tasks == inventory_n
        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_RETAINED)
        assert (
            controller.state.bulk_label_presentation.aggregates.label_task_count
            == label_n
        )
        controller.set_bulk_presentation_filter("all")

        # --- 5. In-memory store discard/rebind (sidecar survives) ---
        # Full draft close → WriterLock release → rediscover → Resume draft is
        # covered by tests/ui/test_bulk_review_sprint3_async.py (actual lifecycle).
        raw_sidecar = decisions_path.read_text(encoding="utf-8")
        controller.discard_bulk_decision_store()
        assert controller.state.bulk_decision_store is None
        reopened = controller.ensure_bulk_decision_store()
        assert reopened is not None
        assert set(reopened.marked_task_ids("approach")) == {
            task0.task_id.encode(),
            task1.task_id.encode(),
        }
        assert decisions_path.read_text(encoding="utf-8") == raw_sidecar

        # --- 12 (probe). Prior detailed edit blocks whole-label Approve (1C policy) ---
        conflict_id = controller.begin_set_exclusive_label(
            focal_id=task0.focal_id,
            partner_id=task0.partner_id,
            start_sample_idx=task0.start_sample_idx,
            end_sample_idx=task0.end_sample_idx,
            label="retract",
        )
        assert _run_edit(controller, conflict_id) is True
        conflict_approve = controller.begin_bulk_approve_label("approach")
        assert _run_edit(controller, conflict_approve) is True
        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_CONFLICT
        assert controller.state.bulk_last_operation_result.conflicts
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_seq + 1
        live_store = controller.state.bulk_decision_store
        assert live_store is not None
        assert live_store.is_marked(task0.task_id) and live_store.is_marked(
            task1.task_id
        )
        undo_conflict_edit = controller.begin_undo()
        assert _run_edit(controller, undo_conflict_edit) is True
        controller.reconcile_bulk_decisions()
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_seq

        # --- 6. Approve label A (whole inventory scope) ---
        approve_a = controller.begin_bulk_approve_label("approach")
        assert _run_edit(controller, approve_a) is True
        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
        assert controller.state.bulk_last_operation_result.scientifically_committed
        cursor_after_a = int(draft.journal.cursor.cursor_event_seq)
        assert cursor_after_a > cursor_seq
        core_a = _core_review_state(controller)
        assert core_a.applied_approval is not None
        pres_a = controller.state.bulk_label_presentation
        assert pres_a is not None and pres_a.historically_applied

        # --- 7. Second reviewable label (or disclose single-label fixture) ---
        if second_label is not None:
            controller.set_bulk_behavior(second_label)
            controller.ensure_bulk_decision_store(force=True)
            approve_b = controller.begin_bulk_approve_label(second_label)
            assert _run_edit(controller, approve_b) is True
            assert controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
        else:  # pragma: no cover — rich 1C fixture always has retract + engaged
            pytest.fail(
                "Expected a second reviewable label in the rich Increment-1C package"
            )

        # --- 8. Detailed Review correction on an unrelated interval (engaged) ---
        engaged = inventory.by_label("engaged")[0]
        controller.set_view_mode(VIEW_MODE_BULK)
        detail_id = controller.begin_set_exclusive_label(
            focal_id=engaged.focal_id,
            partner_id=engaged.partner_id,
            start_sample_idx=engaged.start_sample_idx,
            end_sample_idx=engaged.end_sample_idx,
            label="approach",
        )
        assert _run_edit(controller, detail_id) is True
        controller.reconcile_bulk_decisions()

        # --- 9. Reopen A, change staging, reapprove ---
        controller.set_bulk_behavior("approach")
        controller.ensure_bulk_decision_store(force=True)
        reopen_id = controller.begin_bulk_reopen_label("approach")
        assert _run_edit(controller, reopen_id) is True
        store = controller.state.bulk_decision_store
        assert store is not None
        assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
        # Restore one formerly removed bout (compensating restoration path).
        assert controller.restore_bulk_task(task0.task_id.encode()) is True
        reapprove_id = controller.begin_bulk_reapprove_label("approach")
        assert _run_edit(controller, reapprove_id) is True
        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
        cursor_after_reapprove = int(draft.journal.cursor.cursor_event_seq)
        assert cursor_after_reapprove > cursor_after_a

        # --- 10. Undo reapproval → reconcile → redo ---
        undo_reapprove = controller.begin_undo()
        assert _run_edit(controller, undo_reapprove) is True
        assert controller.state.bulk_reconciliation_report is not None
        controller.reconcile_bulk_decisions()
        assert controller.state.can_redo
        redo_id = controller.begin_redo()
        assert _run_edit(controller, redo_id) is True
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_after_reapprove

        # --- 11. Pending vs applied after reopen + new pending mark ---
        reopen2 = controller.begin_bulk_reopen_label("approach")
        assert _run_edit(controller, reopen2) is True
        # New pending removal on a bout that was scientifically restored on reapprove.
        assert controller.mark_bulk_task_rejected(task0.task_id.encode()) is True
        pres = controller.refresh_bulk_label_presentation()
        assert pres is not None
        kinds = {c.presentation_kind for c in pres.card_states.values()}
        # Applied epoch remains (Core); cards show pending reopen staging vs carried state.
        assert BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL in kinds
        assert BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED in kinds
        assert pres.historically_applied is True
        assert pres.aggregates.pending_new_removal_count >= 1
        preview = controller.build_publish_preview()
        assert preview.pending_bulk_warnings
        assert any("pending" in w.lower() for w in preview.pending_bulk_warnings)

        # Core + sidecar remain consistent (authority check).
        core_final = _core_review_state(controller)
        assert core_final.applied_approval is not None
        sidecar = json.loads(decisions_path.read_text(encoding="utf-8"))
        assert "labels" in sidecar and "approach" in sidecar["labels"]

        # Disclosure: which second label was approved (fixture-dependent).
        assert second_label in reviewable