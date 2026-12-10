"""Sprint 3 Interactive Bulk Review controller wiring (Qt-free, controller-only).

These tests drive ``BehavioralReviewController`` directly (no QApplication / page)
to exercise the Sprint 3 decision-store lifecycle, interactive mark/restore,
whole-label approve via the edit worker, undo reconciliation, publish-preview
pending warnings, and concurrency gating. Science stays in Core; the controller
only orchestrates accepted Core APIs.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1c import _prepare_1c_package

from behavioral_review.bulk_decisions import BulkDecisionStore
from behavioral_review.contracts import (
    BULK_REVIEW_DECISIONS_FILENAME,
)
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_BULK,
    BehavioralReviewController,
    BehavioralReviewUiError,
    S9PackageOption,
)

# Controller-only tests do not need a QApplication; keep Qt headless just in case
# an imported fixture touches an offscreen backend.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _patch_s9_discovery_eligible(source_s8_run_id: str):
    """Classify the synthetic S9 run eligible for the GUI discovery path."""

    def _ok(run_dir: Path | str) -> dict:
        path = Path(run_dir).resolve()
        return {
            "s9_run_dir": path,
            "status": "completed",
            "session_root": str(path.parent.parent),
            "source_s8_run_dir": path.parent.parent
            / "behavioral_arbitration"
            / source_s8_run_id,
            "source_s8_run_id": source_s8_run_id,
        }

    return (
        patch(
            "results_packaging.runner.validate_s9_run_for_downstream",
            side_effect=_ok,
        ),
        patch(
            "results_packaging.runner.is_s9_run_eligible_for_downstream",
            return_value=True,
        ),
        patch(
            "results_packaging.publication.validate_s9_run_for_downstream",
            side_effect=_ok,
            raising=False,
        ),
        patch(
            "results_packaging.publication.is_s9_run_eligible_for_downstream",
            return_value=True,
            raising=False,
        ),
    )


@contextmanager
def _review_controller(
    tmp_path: Path, *, rich: bool = False
) -> Iterator[tuple[BehavioralReviewController, dict]]:
    """Open an automated package through the controller (inspection only).

    Holds the synthetic eligibility patches for the full body so writable-draft
    and whole-label approval boundaries stay eligible. ``rich=True`` uses the
    Increment-1C package (``approach`` has two focal directions).
    """

    built = _prepare_1c_package(tmp_path) if rich else build_mini_review_package(tmp_path)
    controller = BehavioralReviewController()
    with (
        patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]),
        ExitStack() as stack,
    ):
        for p in _patch_s9_discovery_eligible(built["s8_run_id"]):
            stack.enter_context(p)
        identity = controller.prepare_session(built["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        assert controller.apply_discovery_snapshot(snapshot)
        # Force eligibility for the synthetic open-path (mini fixtures may classify
        # stale under the full S9 chain checks).
        controller.state.s9_options = tuple(
            S9PackageOption(
                run_id=o.run_id,
                run_dir=o.run_dir,
                historical_status=o.historical_status,
                classification="eligible",
                currently_eligible=True,
                n_bouts=o.n_bouts,
                n_dense_samples=o.n_dense_samples,
                label=o.label,
                reasons=(),
            )
            for o in controller.state.s9_options
        )
        controller.select_s9_package(built["package_run_id"])
        open_id = controller.begin_open_automated()
        open_snap = controller.open_source_worker(open_id)
        assert controller.apply_open_snapshot(open_snap)
        yield controller, built


def _start_draft(controller: BehavioralReviewController) -> None:
    # Keep the draft under the active session root so the publish lineage gate
    # (draft review dir must live under the S10 session root) is satisfiable.
    assert controller.state.session_root is not None
    controller.set_reviewer_id("s3_reviewer")
    controller.enter_editing_mode()
    controller.create_draft(review_root=controller.state.session_root / "s3_drafts")


def _run_edit(controller: BehavioralReviewController, identity) -> bool:
    snapshot = controller.edit_worker(identity)
    return controller.apply_edit_snapshot(snapshot)


# ---------------------------------------------------------------------------
# Read-only inspection (no writable draft)
# ---------------------------------------------------------------------------


def test_read_only_gallery_without_draft_disables_editing(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        controller.set_view_mode(VIEW_MODE_BULK)

        # No draft → no writable decision store; inspection stays read-only.
        assert controller.state.draft_open is False
        assert controller.state.bulk_decision_store is None
        assert controller.ensure_bulk_decision_store() is None
        assert controller.state.bulk_editing_available is False
        assert controller.state.bulk_editing_unavailable_reason is not None

        presentation = controller.state.bulk_label_presentation
        assert presentation is not None
        assert presentation.editing_available is False

        task = controller.state.bulk_inventory.by_label("approach")[0]
        with pytest.raises(BehavioralReviewUiError):
            controller.mark_bulk_task_rejected(task.task_id.encode())


# ---------------------------------------------------------------------------
# Writable draft: store opens, marks persist to sidecar (no journal mutation)
# ---------------------------------------------------------------------------


def test_writable_draft_store_opens_and_mark_persists(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)

        store = controller.ensure_bulk_decision_store()
        assert store is not None and store.writable
        assert controller.state.bulk_editing_available is True
        assert controller.state.bulk_editing_unavailable_reason is None

        session = controller.state.editing_session
        assert session is not None and session.draft is not None
        draft = session.draft
        working_dir = Path(draft.working_dir)
        decisions_path = working_dir / BULK_REVIEW_DECISIONS_FILENAME
        cursor_before = int(draft.journal.cursor.cursor_event_seq)

        task = controller.state.bulk_inventory.by_label("approach")[0]
        assert controller.mark_bulk_task_rejected(task.task_id.encode()) is True

        # Sidecar persisted; journal cursor untouched (not a scientific commit).
        assert decisions_path.is_file()
        assert int(draft.journal.cursor.cursor_event_seq) == cursor_before
        assert controller.state.bulk_decision_generation == 1

        presentation = controller.state.bulk_label_presentation
        assert presentation is not None
        assert presentation.aggregates.pending_rejected_count == 1

        # Idempotent re-mark does not bump the generation; restore clears it.
        assert controller.mark_bulk_task_rejected(task.task_id.encode()) is False
        assert controller.state.bulk_decision_generation == 1
        assert controller.restore_bulk_task(task.task_id.encode()) is True
        assert controller.state.bulk_decision_generation == 2
        assert (
            controller.state.bulk_label_presentation.aggregates.pending_rejected_count
            == 0
        )

        # Persistence is durable: a fresh read-only store sees the cleared state.
        inventory = controller.state.bulk_inventory
        reloaded = BulkDecisionStore.open_for_draft(draft, inventory, writable=False)
        assert reloaded.marked_task_ids("approach") == ()


# ---------------------------------------------------------------------------
# Mark/unmark across both focal directions; filter never changes aggregates
# ---------------------------------------------------------------------------


def test_mark_both_focals_and_filter_preserves_label_aggregates(
    tmp_path: Path,
) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_bulk_behavior("approach")

        inventory = controller.state.bulk_inventory
        approach = inventory.by_label("approach")
        assert len(approach) == 2
        focal0 = next(t for t in approach if t.focal_id == 0)
        focal1 = next(t for t in approach if t.focal_id == 1)
        inventory_n = inventory.n_tasks

        assert controller.mark_bulk_task_rejected(focal0.task_id.encode()) is True
        assert controller.mark_bulk_task_rejected(focal1.task_id.encode()) is True

        pres = controller.state.bulk_label_presentation
        assert pres is not None
        assert pres.aggregates.pending_rejected_count == 2
        assert pres.aggregates.label_task_count == 2

        # Filtering is display-only: whole-label aggregates + inventory unchanged.
        controller.set_bulk_presentation_filter("marked")
        assert (
            controller.state.bulk_label_presentation.aggregates.label_task_count == 2
        )
        assert controller.state.bulk_presentation.displayed_task_count == 2
        assert controller.state.bulk_inventory.n_tasks == inventory_n

        controller.set_bulk_presentation_filter("retained")
        assert (
            controller.state.bulk_label_presentation.aggregates.label_task_count == 2
        )
        assert controller.state.bulk_presentation.displayed_task_count == 0
        assert controller.state.bulk_inventory.n_tasks == inventory_n

        controller.set_bulk_presentation_filter("all")
        assert controller.state.bulk_presentation.displayed_task_count == 2

        # Unmark one focal; aggregates track the live store.
        assert controller.restore_bulk_task(focal0.task_id.encode()) is True
        pres = controller.state.bulk_label_presentation
        assert pres.aggregates.pending_rejected_count == 1
        assert pres.aggregates.label_task_count == 2


# ---------------------------------------------------------------------------
# Whole-label Approve via the edit worker (zero-reject path)
# ---------------------------------------------------------------------------


def test_begin_bulk_approve_zero_reject_commits_via_worker(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_bulk_behavior("approach")

        confirmation = controller.build_bulk_approve_confirmation("approach")
        assert confirmation["behavior"] == "approach"
        assert confirmation["n_remove"] == 0
        assert confirmation["n_retain"] == confirmation["n_tasks"]

        session = controller.state.editing_session
        assert session is not None and session.draft is not None
        cursor_before = int(session.draft.journal.cursor.cursor_event_seq)

        identity = controller.begin_bulk_approve_label("approach")
        assert controller.state.bulk_operation_busy is True
        assert _run_edit(controller, identity) is True

        # Classified success; a scientific journal group was committed.
        assert controller.state.bulk_outcome_kind == "success"
        assert controller.state.bulk_operation_busy is False
        result = controller.state.bulk_last_operation_result
        assert result is not None
        assert result.ok is True
        assert result.scientifically_committed is True
        assert result.sidecar_reconciled is True
        assert int(session.draft.journal.cursor.cursor_event_seq) > cursor_before
        assert controller.state.can_undo is True

        # Presentation now reflects the applied approval epoch.
        pres = controller.state.bulk_label_presentation
        assert pres is not None
        assert pres.historically_applied is True


# ---------------------------------------------------------------------------
# Undo after approve triggers the reconcile path (smoke)
# ---------------------------------------------------------------------------


def test_undo_after_bulk_approve_reconciles(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_bulk_behavior("approach")

        approve_id = controller.begin_bulk_approve_label("approach")
        assert _run_edit(controller, approve_id) is True
        assert controller.state.can_undo is True

        # Undo must run reconciliation without raising; redo becomes available.
        undo_id = controller.begin_undo()
        assert _run_edit(controller, undo_id) is True
        assert controller.state.can_redo is True
        assert controller.state.bulk_reconciliation_report is not None
        # Editable presentation survives the cursor move.
        assert controller.state.bulk_label_presentation is not None


# ---------------------------------------------------------------------------
# Publish preview surfaces pending bulk warnings
# ---------------------------------------------------------------------------


def test_publish_preview_includes_pending_bulk_warning(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.ensure_bulk_decision_store()

        task = controller.state.bulk_inventory.by_label("approach")[0]
        assert controller.mark_bulk_task_rejected(task.task_id.encode()) is True

        preview = controller.build_publish_preview()
        assert preview.pending_bulk_warnings
        assert any("Approach" in w for w in preview.pending_bulk_warnings)
        assert any("pending" in w.lower() for w in preview.pending_bulk_warnings)


# ---------------------------------------------------------------------------
# Concurrency gating: duplicate begin while an edit is running
# ---------------------------------------------------------------------------


def test_duplicate_begin_bulk_approve_while_running_raises(tmp_path: Path) -> None:
    with _review_controller(tmp_path) as (controller, _built):
        _start_draft(controller)
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_bulk_behavior("approach")

        first = controller.begin_bulk_approve_label("approach")
        assert controller.state.edit_running is True
        assert controller.state.bulk_operation_busy is True

        # A second begin (or a mark) is refused while the first op is in flight.
        with pytest.raises(BehavioralReviewUiError):
            controller.begin_bulk_approve_label("approach")
        task = controller.state.bulk_inventory.by_label("approach")[0]
        with pytest.raises(BehavioralReviewUiError):
            controller.mark_bulk_task_rejected(task.task_id.encode())

        # Draining the first op clears the busy gate.
        assert _run_edit(controller, first) is True
        assert controller.state.edit_running is False
        assert controller.state.bulk_operation_busy is False
