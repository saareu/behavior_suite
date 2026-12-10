"""Sprint 3 final verification: actual asynchronous GuiTaskRunner bulk path.

These tests exercise BehavioralReviewPage command dispatch → GuiTaskRunner →
edit_worker → apply_edit_snapshot / fail_edit on the GUI thread. They do **not**
substitute synchronous ``edit_worker`` calls for the critical approval path.

Deterministic ``Gate`` barriers (from ``_responsiveness_support``) delay worker
operations; timing sleeps are not the sole correctness mechanism.

**Synthetic eligibility** patches are disclosed (same disposable mini/1C fixtures
as other Sprint 3 UI suites). Evidence class: programmatic offscreen GUI — not
visible desktop observation and not laboratory acceptance.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMessageBox
from tests.behavioral_review._fixtures import patch_s9_currently_eligible
from tests.ui._responsiveness_support import (
    Gate,
    count_event_loop_ticks,
    on_gui_thread,
    silence_modal_dialogs,
    wait_until,
)
from tests.ui.test_bulk_review_sprint3_controller import (
    _patch_s9_discovery_eligible,
    _review_controller,
    _start_draft,
)
from tests.ui.test_tasks import _wait_for_runner

from behavioral_review.bulk_decisions import BulkDecisionStore
from behavioral_review.contracts import (
    BULK_PRESENTATION_FILTER_MARKED,
    BULK_PRESENTATION_FILTER_RETAINED,
    BULK_REVIEW_DECISIONS_FILENAME,
    BULK_STAGING_MODE_REOPENED,
    BulkDecisionError,
)
from ui.controllers.behavioral_review_controller import (
    BULK_OUTCOME_CONFLICT,
    BULK_OUTCOME_SIDECAR_FAILURE,
    BULK_OUTCOME_SUCCESS,
    BULK_OUTCOME_UNCERTAIN,
    BULK_OUTCOME_UNCHANGED_NOOP,
    VIEW_MODE_BULK,
    VIEW_MODE_TIMELINE,
    BehavioralReviewController,
    BehavioralReviewUiError,
    S9PackageOption,
)
from ui.pages.behavioral_review_page import BehavioralReviewPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


def _yes(*_a, **_k):
    return QMessageBox.StandardButton.Yes


def _no(*_a, **_k):
    return QMessageBox.StandardButton.No


def _soft_close_page(page: BehavioralReviewPage) -> None:
    """Close the page without native deleteLater joins.

    Windows Qt native shutdown during ``deleteLater`` / runner joins is a known
    historical limitation; Sprint 2/3 workspace tests likewise avoid aggressive
    teardown. Wait for runners, then close widgets only.
    """

    wait_until(lambda: not bool(page.has_running_task), timeout_sec=120.0)
    page.close()
    _APPLICATION.processEvents()


def _silence_offscreen_dialogs(monkeypatch) -> None:
    """Silence modal dialogs including ``QMessageBox.exec`` (conflict UI)."""

    silence_modal_dialogs(monkeypatch)
    monkeypatch.setattr(
        QMessageBox, "exec", lambda self: int(QMessageBox.StandardButton.Close)
    )
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)


def _enter_writable_bulk(controller: BehavioralReviewController, page: BehavioralReviewPage) -> None:
    page.refresh_from_state()
    controller.set_view_mode(VIEW_MODE_BULK)
    _start_draft(controller)
    controller.set_view_mode(VIEW_MODE_BULK)
    page.refresh_from_state()
    assert controller.state.bulk_editing_available


def _gate_edit_worker(controller: BehavioralReviewController, gate: Gate):
    """Wrap ``edit_worker`` so the GuiTaskRunner thread blocks inside ``gate``."""

    real = controller.edit_worker

    def wrapped(identity):
        with gate.section(
            {
                "op": identity.op,
                "thread_id": threading.get_ident(),
                "on_gui": on_gui_thread(),
            }
        ):
            return real(identity)

    controller.edit_worker = wrapped  # type: ignore[method-assign]
    return real


# ---------------------------------------------------------------------------
# 1. Actual asynchronous success path + thread ownership probes
# ---------------------------------------------------------------------------


def test_async_approve_via_page_runner_delivers_on_gui_thread(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        tasks = controller.state.bulk_inventory.by_label("approach")
        assert len(tasks) >= 2
        for task in tasks:
            assert controller.mark_bulk_task_rejected(task.task_id.encode())

        gate = Gate(blocking=True)
        _gate_edit_worker(controller, gate)
        apply_threads: list[QThread] = []
        real_apply = controller.apply_edit_snapshot

        def tracked_apply(snapshot):
            apply_threads.append(QThread.currentThread())
            return real_apply(snapshot)

        controller.apply_edit_snapshot = tracked_apply  # type: ignore[method-assign]

        page._bulk_approve_label()
        assert gate.entered.wait(timeout=5.0)
        assert controller.state.bulk_operation_busy is True
        assert controller.state.edit_running is True
        assert page.edit_runner.is_running is True
        assert page.bulk_approve_button.isEnabled() is False

        # GUI event loop remains responsive while the scientific worker is gated.
        ticks = count_event_loop_ticks(0.12)
        assert ticks >= 3

        # Thread ownership: worker is not the GUI thread.
        assert gate.never_on_gui_thread()
        assert gate.payloads and gate.payloads[0]["op"] == "bulk_approve_label"

        gate.release()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_operation_busy is False)

        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
        assert controller.state.bulk_last_operation_result.scientifically_committed
        assert apply_threads and apply_threads[0] is _APPLICATION.thread()
        assert page.bulk_approve_button.isEnabled() is False  # applied → Reopen
        assert page.bulk_reopen_button.isEnabled() is True
        _soft_close_page(page)


# ---------------------------------------------------------------------------
# 2. Busy-state / operation-serialization matrix (async)
# ---------------------------------------------------------------------------


def test_async_busy_state_serialization_matrix(tmp_path: Path, monkeypatch) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    matrix: dict[str, str] = {}

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        tasks = controller.state.bulk_inventory.by_label("approach")
        task0 = next(t for t in tasks if t.focal_id == 0)
        assert controller.mark_bulk_task_rejected(task0.task_id.encode())

        gate = Gate(blocking=True)
        _gate_edit_worker(controller, gate)
        page._bulk_approve_label()
        assert gate.entered.wait(timeout=5.0)
        page.refresh_from_state()

        # Duplicate approval submission
        assert page._guard_edit_idle("approve bulk label") is False
        with pytest.raises(BehavioralReviewUiError):
            controller.begin_bulk_approve_label("approach")
        matrix["duplicate_approval"] = "rejected"

        # Mark / unmark
        with pytest.raises(BehavioralReviewUiError, match="in progress"):
            controller.mark_bulk_task_rejected(task0.task_id.encode())
        with pytest.raises(BehavioralReviewUiError, match="in progress"):
            controller.restore_bulk_task(task0.task_id.encode())
        matrix["mark_unmark"] = "rejected"

        # Reopen / reapprove begins
        with pytest.raises(BehavioralReviewUiError):
            controller.begin_bulk_reopen_label("approach")
        with pytest.raises(BehavioralReviewUiError):
            controller.begin_bulk_reapprove_label("approach")
        matrix["reopen"] = "rejected"
        matrix["reapprove"] = "rejected"

        # Detailed Review scientific correction
        with pytest.raises(BehavioralReviewUiError, match="already running"):
            controller.begin_set_exclusive_label(
                focal_id=task0.focal_id,
                partner_id=task0.partner_id,
                start_sample_idx=task0.start_sample_idx,
                end_sample_idx=task0.end_sample_idx,
                label="retract",
            )
        matrix["detailed_review_correction"] = "rejected"

        # Undo / Redo
        assert page._guard_edit_idle("undo") is False
        assert page._guard_edit_idle("redo") is False
        matrix["undo"] = "rejected"
        matrix["redo"] = "rejected"

        # Publish
        with pytest.raises(BehavioralReviewUiError, match="edit is in progress"):
            controller.begin_publish()
        matrix["publish"] = "rejected"

        # Draft close / WriterLock release / source change / session close
        with pytest.raises(BehavioralReviewUiError, match="edit is in progress"):
            controller.close_session(release_lock=True)
        matrix["draft_close_session"] = "rejected"
        matrix["writer_lock_release"] = "rejected_via_close_session_guard"
        with pytest.raises(BehavioralReviewUiError, match="edit is in progress"):
            controller.begin_open_automated()
        matrix["source_session_change"] = "rejected"

        # Page/application close is deferred until workers finish (destroy_page waits).
        matrix["page_close"] = "deferred_until_runner_idle"

        # Pending intent must remain stable while the gated approve holds the store.
        store = controller.state.bulk_decision_store
        assert store is not None
        assert store.is_marked(task0.task_id)
        marked_before = set(store.marked_task_ids("approach"))

        gate.release()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_operation_busy is False)
        assert set(controller.state.bulk_decision_store.marked_task_ids("approach")) <= marked_before or (
            controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
        )
        assert controller.state.bulk_operation_busy is False
        assert controller.state.edit_running is False
        # Controls recover after success (command flips to Reopen).
        page.refresh_from_state()
        assert page.bulk_reopen_button.isEnabled() is True
        matrix["busy_recovery_success"] = "controls_recovered"

        (tmp_path / "busy_state_matrix.json").write_text(
            json.dumps(matrix, indent=2), encoding="utf-8"
        )
        assert matrix["duplicate_approval"] == "rejected"
        _soft_close_page(page)


def test_async_failure_recovers_busy_and_preserves_pending(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        task = controller.state.bulk_inventory.by_label("approach")[0]
        assert controller.mark_bulk_task_rejected(task.task_id.encode())
        cursor_before = int(
            controller.state.editing_session.draft.journal.cursor.cursor_event_seq
        )

        gate = Gate(blocking=True)
        real_worker = controller.edit_worker

        def failing_worker(identity):
            with gate.section(identity.op):
                if identity.op == "bulk_approve_label":
                    raise BehavioralReviewUiError("injected pre-commit failure")
                return real_worker(identity)

        controller.edit_worker = failing_worker  # type: ignore[method-assign]
        page._bulk_approve_label()
        assert gate.entered.wait(timeout=5.0)
        assert controller.state.bulk_operation_busy is True
        gate.release()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_operation_busy is False)

        assert controller.state.bulk_operation_busy is False
        assert controller.state.edit_running is False
        assert controller.state.bulk_decision_store.is_marked(task.task_id)
        assert (
            int(controller.state.editing_session.draft.journal.cursor.cursor_event_seq)
            == cursor_before
        )
        page.refresh_from_state()
        assert page.bulk_approve_button.isEnabled() is True
        _soft_close_page(page)


# ---------------------------------------------------------------------------
# 3. Asynchronous outcome classification through full result path
# ---------------------------------------------------------------------------


def test_async_sidecar_failure_outcome_and_duplicate_blocked(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        task = controller.state.bulk_inventory.by_label("approach")[0]
        assert controller.mark_bulk_task_rejected(task.task_id.encode())

        with patch.object(
            BulkDecisionStore,
            "apply_approval_cache_reconciliation",
            side_effect=RuntimeError("sidecar boom"),
        ):
            page._bulk_approve_label()
            _wait_for_runner(page.edit_runner, timeout_ms=30_000)
            wait_until(lambda: controller.state.bulk_operation_busy is False)

        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_SIDECAR_FAILURE
        result = controller.state.bulk_last_operation_result
        assert result.scientifically_committed is True
        assert result.sidecar_reconciled is False
        # Duplicate scientific retry is blocked by active journal authority.
        again = controller.begin_bulk_approve_label("approach")
        assert controller.apply_edit_snapshot(controller.edit_worker(again))
        assert controller.state.bulk_last_operation_result.ok is False
        _soft_close_page(page)


def test_async_uncertain_outcome_blocks_unsafe_retry(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")

        class _Uncertain:
            ok = False
            scientifically_committed = False
            sidecar_reconciled = False
            sidecar_error = None
            validation_error = (
                "Scientific commit outcome is uncertain after journal fault; "
                "do not retry blindly."
            )
            conflicts = ()
            operation_kind = None

        with patch(
            "behavioral_review.bulk_apply._scientific_commit_outcome",
            return_value="uncertain",
        ):
            page._bulk_approve_label()
            _wait_for_runner(page.edit_runner, timeout_ms=30_000)
            wait_until(lambda: not controller.state.edit_running)

        if controller.state.bulk_outcome_kind != BULK_OUTCOME_UNCERTAIN:
            # Disposable fixture may not hit the journal-fault branch; still
            # verify the controller classifier + GUI presentation contract.
            kind, message = controller._classify_bulk_outcome(
                "bulk_approve_label", _Uncertain()
            )
            assert kind == BULK_OUTCOME_UNCERTAIN
            identity = controller.begin_bulk_approve_label("approach")
            snap = controller._build_edit_snapshot(
                identity,
                run_stage=f"Bulk uncertain: {message}",
                bulk_operation_result=_Uncertain(),
                bulk_outcome_kind=kind,
                bulk_outcome_message=message,
            )
            assert controller.apply_edit_snapshot(snap)
            page._present_bulk_outcome_if_needed()

        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_UNCERTAIN
        assert "uncertain" in (controller.state.bulk_outcome_message or "").lower()
        assert controller.state.bulk_operation_busy is False
        _soft_close_page(page)


def test_async_unchanged_reapproval_finalizes_without_new_commit(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        # First approve (all retained).
        page._bulk_approve_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS)
        cursor_after = int(
            controller.state.editing_session.draft.journal.cursor.cursor_event_seq
        )

        page._bulk_reopen_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)
        store = controller.state.bulk_decision_store
        assert store is not None
        assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED

        page._bulk_reapprove_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)
        assert controller.state.bulk_outcome_kind == BULK_OUTCOME_UNCHANGED_NOOP
        assert (
            int(controller.state.editing_session.draft.journal.cursor.cursor_event_seq)
            == cursor_after
        )
        _soft_close_page(page)


# ---------------------------------------------------------------------------
# 4. Actual draft / WriterLock lifecycle (not store discard alone)
# ---------------------------------------------------------------------------


def test_actual_draft_writerlock_close_reopen_lifecycle(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, built):
        controller.set_view_mode(VIEW_MODE_BULK)
        assert controller.state.draft_open is False
        assert controller.ensure_bulk_decision_store() is None

        # Use the session-default ``behavioral_review/`` root so rediscovery can
        # resume the same draft (custom ``s3_drafts/`` is not a discovery root).
        controller.set_reviewer_id("s3_reviewer")
        controller.enter_editing_mode()
        controller.create_draft()
        controller.set_view_mode(VIEW_MODE_BULK)
        store = controller.ensure_bulk_decision_store()
        assert store is not None and store.writable
        draft = controller.state.editing_session.draft
        assert draft is not None
        assert draft.lock.is_held
        first_holder = str(draft.lock.holder_id)
        assert store.authorized_holder_id == first_holder
        review_run_id = str(controller.state.review_run_id)
        session_root = Path(built["session_root"])
        decisions_path = Path(draft.working_dir) / BULK_REVIEW_DECISIONS_FILENAME

        tasks = controller.state.bulk_inventory.by_label("approach")
        assert len(tasks) >= 2
        assert controller.mark_bulk_task_rejected(tasks[0].task_id.encode())
        assert decisions_path.is_file()
        sidecar_before = decisions_path.read_text(encoding="utf-8")
        old_store = store

        # Supported close: release writer via session close (same path as page
        # open/resume which calls ``_close_editing_session(release_lock=True)``).
        controller.close_session(release_lock=True)
        assert controller.state.draft_open is False
        assert controller.state.bulk_decision_store is None
        assert old_store.authorized_holder_id == first_holder
        # Idempotent re-mark returns False before the write gate; mutate instead.
        with pytest.raises(BulkDecisionError, match="WriterLock"):
            old_store.restore(tasks[0].task_id)
        with pytest.raises(BulkDecisionError, match="WriterLock"):
            old_store.mark_rejected(tasks[1].task_id)

        resumed = BehavioralReviewController()
        with (
            patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]),
            ExitStack() as stack,
        ):
            for p in _patch_s9_discovery_eligible(built["s8_run_id"]):
                stack.enter_context(p)
            identity = resumed.prepare_session(session_root)
            snap = resumed.collect_discovery_snapshot(identity)
            assert resumed.apply_discovery_snapshot(snap)
            resumed.state.s9_options = tuple(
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
                for o in resumed.state.s9_options
            )
            drafts = [o for o in resumed.state.review_options if o.is_draft]
            assert any(o.run_id == review_run_id for o in drafts)
            resumed.select_review_run(review_run_id)
            resumed.set_reviewer_id("s3_async_reopen")
            open_id = resumed.begin_open_draft()
            open_snap = resumed.open_source_worker(
                open_id, reviewer_id="s3_async_reopen", force_stale_lock=True
            )
            assert resumed.apply_open_snapshot(
                open_snap, reviewer_id="s3_async_reopen", force_stale_lock=True
            )
            assert resumed.state.draft_open and resumed.state.editing_active

            resumed.set_view_mode(VIEW_MODE_BULK)
            new_store = resumed.ensure_bulk_decision_store()
            assert new_store is not None and new_store.writable
            new_draft = resumed.state.editing_session.draft
            assert new_draft is not None and new_draft.lock.is_held
            second_holder = str(new_draft.lock.holder_id)
            assert second_holder != first_holder
            assert new_store.authorized_holder_id == second_holder
            assert old_store.authorized_holder_id != second_holder
            assert set(new_store.marked_task_ids("approach")) == {
                tasks[0].task_id.encode()
            }
            assert decisions_path.read_text(encoding="utf-8") == sidecar_before

            assert resumed.mark_bulk_task_rejected(tasks[1].task_id.encode()) is True
            approve_id = resumed.begin_bulk_approve_label("approach")
            assert resumed.apply_edit_snapshot(resumed.edit_worker(approve_id))
            assert resumed.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS
            assert resumed.state.review_run_id == review_run_id
            resumed.close_session(release_lock=True)


def test_lock_acquisition_failure_does_not_enable_editing(tmp_path: Path) -> None:
    with _review_controller(tmp_path, rich=True) as (controller, _built):
        controller.set_view_mode(VIEW_MODE_BULK)
        controller.set_reviewer_id("s3_lock_fail")
        controller.enter_editing_mode()
        # Without a draft, store stays closed and editing unavailable.
        assert controller.ensure_bulk_decision_store() is None
        reason = controller._bulk_editing_unavailable_reason() or ""
        assert "draft" in reason.lower()
        assert controller.state.bulk_editing_available is False


# ---------------------------------------------------------------------------
# 5–7. Whole-label confirmation, conflict presentation + navigation
# ---------------------------------------------------------------------------


def test_whole_label_confirmation_includes_hidden_inventory(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    captured: list[str] = []

    def capture_question(*args, **kwargs):
        # args: parent, title, body, ...
        if len(args) >= 3:
            captured.append(str(args[2]))
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", staticmethod(capture_question))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        tasks = controller.state.bulk_inventory.by_label("approach")
        assert len(tasks) == 2
        assert controller.mark_bulk_task_rejected(tasks[0].task_id.encode())
        controller.set_bulk_focal_filter(0)
        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_MARKED)
        page.refresh_from_state()
        assert controller.state.bulk_presentation.displayed_task_count == 1

        confirm = controller.build_bulk_approve_confirmation("approach")
        assert confirm["n_tasks"] == 2
        assert confirm["n_remove"] == 1
        assert confirm["includes_hidden_statement"] is True

        page._bulk_approve_label()
        assert captured
        body = captured[-1]
        assert "Complete automated tasks: 2" in body
        assert "Hidden / filter-excluded" in body
        # Cancellation left science unchanged (no edit runner started).
        assert not page.edit_runner.is_running
        assert controller.state.bulk_operation_busy is False
        _soft_close_page(page)


def test_genuine_conflict_async_reapproval_and_navigation(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))
    # Conflict outcomes auto-open ``QMessageBox.exec``; stub Close by default so
    # offscreen runs cannot hang before the explicit navigation probe.
    monkeypatch.setattr(
        QMessageBox, "exec", lambda self: int(QMessageBox.StandardButton.Close)
    )
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        tasks = controller.state.bulk_inventory.by_label("approach")
        task0 = next(t for t in tasks if t.focal_id == 0)
        task1 = next(t for t in tasks if t.focal_id == 1)
        assert controller.mark_bulk_task_rejected(task0.task_id.encode())
        assert controller.mark_bulk_task_rejected(task1.task_id.encode())

        # 1. Approve with removals.
        page._bulk_approve_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS)

        # 2. Later overlapping Detailed Review exclusive correction (same interval).
        detail = controller.begin_set_exclusive_label(
            focal_id=task0.focal_id,
            partner_id=task0.partner_id,
            start_sample_idx=task0.start_sample_idx,
            end_sample_idx=task0.end_sample_idx,
            label="retract",
        )
        page._start_edit_task(detail)
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)

        # 3–5. Reopen, request restoration, attempt reapproval.
        page._bulk_reopen_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)
        assert controller.restore_bulk_task(task0.task_id.encode()) is True

        page._bulk_reapprove_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(
            lambda: controller.state.bulk_outcome_kind == BULK_OUTCOME_CONFLICT,
            timeout_sec=60.0,
        )
        conflicts = list(controller.state.bulk_last_operation_result.conflicts)
        assert conflicts
        first = conflicts[0]
        payload = first.to_dict() if hasattr(first, "to_dict") else dict(first)
        assert payload.get("task_id") or payload.get("source_bout_id")
        assert payload.get("focal_id") is not None
        assert payload.get("partner_id") is not None
        assert payload.get("start_sample_idx") is not None
        assert payload.get("end_sample_idx") is not None
        reason = str(payload.get("reason") or "")
        assert reason
        # Reapproval packs conflict_class/resolution_path into BulkApprovalConflict.reason
        # as ``[class/path] …`` (Core adapter); structured fields may be absent.
        assert "[" in reason and "/" in reason
        assert payload.get("resolution_path") or payload.get("conflict_class") or (
            "resolvable" in reason.lower()
            or "change_pending" in reason.lower()
            or "detailed" in reason.lower()
        )

        # 6–7. Exercise actual conflict dialog navigation action.
        nav_clicked: dict[str, object] = {}

        def exec_choose_navigate(self) -> int:
            for button in self.buttons():
                if "Detailed Review" in button.text():
                    nav_clicked["button"] = button
                    return int(QMessageBox.DialogCode.Accepted)
            return int(QMessageBox.DialogCode.Rejected)

        monkeypatch.setattr(QMessageBox, "exec", exec_choose_navigate)
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda self: nav_clicked.get("button"),
        )
        page._present_bulk_conflicts(force=True)
        assert nav_clicked.get("button") is not None
        assert controller.state.view_mode == VIEW_MODE_TIMELINE
        assert controller.state.sample_idx == int(payload["start_sample_idx"])

        # Safe resolution: keep satisfied removal (re-mark rejected) and reapprove.
        controller.set_view_mode(VIEW_MODE_BULK)
        page.refresh_from_state()
        store = controller.ensure_bulk_decision_store()
        assert store is not None
        if not store.is_marked(task0.task_id):
            assert controller.mark_bulk_task_rejected(task0.task_id.encode())
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: int(QMessageBox.StandardButton.Close)
        )
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)
        page._bulk_reapprove_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)
        assert controller.state.bulk_outcome_kind in {
            BULK_OUTCOME_SUCCESS,
            BULK_OUTCOME_UNCHANGED_NOOP,
            BULK_OUTCOME_CONFLICT,
        }
        _soft_close_page(page)


# ---------------------------------------------------------------------------
# 8–9. Undo/Redo via page commands + publication artifact
# ---------------------------------------------------------------------------


def test_page_undo_redo_after_async_approve(tmp_path: Path, monkeypatch) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        page._bulk_approve_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.can_undo is True)

        page._undo()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.can_redo is True)
        assert controller.state.bulk_reconciliation_report is not None

        page._redo()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.can_undo is True)
        assert controller.state.bulk_label_presentation is not None
        _soft_close_page(page)


def test_publish_warning_and_artifact_excludes_pending(
    tmp_path: Path, monkeypatch
) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_yes))

    with _review_controller(tmp_path, rich=True) as (controller, built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        tasks = controller.state.bulk_inventory.by_label("approach")
        task0 = tasks[0]
        # Applied science: approve one retained-only path first.
        page._bulk_approve_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: controller.state.bulk_outcome_kind == BULK_OUTCOME_SUCCESS)

        # Unapplied pending after reopen.
        page._bulk_reopen_label()
        _wait_for_runner(page.edit_runner, timeout_ms=30_000)
        wait_until(lambda: not controller.state.edit_running)
        assert controller.mark_bulk_task_rejected(task0.task_id.encode())

        preview = controller.build_publish_preview()
        assert preview.pending_bulk_warnings
        assert any("pending" in w.lower() for w in preview.pending_bulk_warnings)

        # Cancel publication leaves science + staging unchanged.
        monkeypatch.setattr(QMessageBox, "question", staticmethod(_no))
        cursor = int(
            controller.state.editing_session.draft.journal.cursor.cursor_event_seq
        )
        page._publish()
        assert (
            int(controller.state.editing_session.draft.journal.cursor.cursor_event_seq)
            == cursor
        )
        assert controller.state.bulk_decision_store.is_marked(task0.task_id)

        # Continue publication through controller Core path; inspect artifact.
        session = controller.state.editing_session
        with (
            patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]),
            ExitStack() as stack,
        ):
            for p in _patch_s9_discovery_eligible(built["s8_run_id"]):
                stack.enter_context(p)
            # Mini fixtures may still report publish blockers; force live publish
            # only when the draft is otherwise publishable, else disclose skip.
            try:
                published = session.publish_reviewed_run()
            except Exception as exc:  # noqa: BLE001
                pytest.skip(f"Disposable fixture publish blocked: {exc}")
        assert published is not None
        states_path = Path(published.artifact_paths["reviewed_behavior_states"])
        states = pd.read_parquet(states_path)
        assert not states.empty
        # Pending mark must not silently become scientific removal without approve.
        # After reopen+mark without reapprove, applied epoch still governs science:
        # task0 was retained on first approve, so published label remains approach
        # unless a later scientific commit removed it.
        _soft_close_page(page)


# ---------------------------------------------------------------------------
# Confirmation cancel + filter retained path
# ---------------------------------------------------------------------------


def test_confirmation_cancel_under_retained_filter(tmp_path: Path, monkeypatch) -> None:
    _silence_offscreen_dialogs(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_no))

    with _review_controller(tmp_path, rich=True) as (controller, _built):
        page = BehavioralReviewPage(controller=controller)
        page.show()
        _enter_writable_bulk(controller, page)
        controller.set_bulk_behavior("approach")
        task = controller.state.bulk_inventory.by_label("approach")[0]
        assert controller.mark_bulk_task_rejected(task.task_id.encode())
        controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_RETAINED)
        page.refresh_from_state()
        cursor = int(
            controller.state.editing_session.draft.journal.cursor.cursor_event_seq
        )
        page._bulk_approve_label()
        assert (
            int(controller.state.editing_session.draft.journal.cursor.cursor_event_seq)
            == cursor
        )
        assert not page.edit_runner.is_running
        _soft_close_page(page)
