"""Scientific reopen / reapprove for bulk review (Increment 1D).

Keeps historically applied approval evidence, current projection validity, and
editable reopened staging as distinct concepts. Reopen never mutates science.
Reapprove commits only compensating scientific changes plus a reapproval marker.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import pandas as pd  # type: ignore[import-untyped]

from behavioral_review.apply import replay_active_correction_chain
from behavioral_review.bulk_apply import (
    BulkApprovalConflict,
    BulkLabelApprovalResult,
    _affected_samples,
    _assert_live_parent_authorization,
    _build_removal_event,
    _direction_interval_mask,
    _dry_run_projection,
    _failure_result,
    _resolve_retained_status_target,
    _scientific_commit_outcome,
    _session_regeneration_strategy,
    active_scientific_approval_for_label,
    journal_authoritative_epochs_for_session,
)
from behavioral_review.bulk_decisions import (
    AuthoritativeApprovalEpoch,
    BulkDecisionStore,
    build_reapproval_marker_payload,
    extract_authoritative_approval_epochs,
    pins_from_working_draft,
)
from behavioral_review.bulk_tasks import (
    BulkTask,
    BulkTaskInventory,
    is_bulk_reviewable_behavior,
)
from behavioral_review.contracts import (
    BULK_APPROVAL_KIND_REAPPROVAL,
    BULK_APPROVAL_RESIDUAL_REPRESENTATION,
    BULK_RESTORATION_REPRESENTATION,
    BULK_STAGING_MODE_REOPENED,
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    EXCLUSIVE_ETHOGRAM_LABELS,
    LABEL_RECONSTRUCTION_MANUAL,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_CLEAR_PARALLEL_PRED,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    OP_SET_PARALLEL_PRED,
    STATUS_ACCEPTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    BulkApprovalError,
    BulkDecisionError,
    EditingError,
)
from behavioral_review.editing import EditingSession
from behavioral_review.events import CorrectionEvent, new_undo_group_id, validate_event

# ---------------------------------------------------------------------------
# Explicit headless state / conflict contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BulkPendingReopenState:
    """Editable pending decisions relative to one applied approval epoch."""

    behavior_name: str
    relative_to_approval_epoch_id: str
    rejected_task_ids: tuple[str, ...]
    retained_task_ids: tuple[str, ...]
    staging_mode: str = BULK_STAGING_MODE_REOPENED

    def to_dict(self) -> dict[str, Any]:
        return {
            "behavior_name": self.behavior_name,
            "relative_to_approval_epoch_id": self.relative_to_approval_epoch_id,
            "rejected_task_ids": list(self.rejected_task_ids),
            "retained_task_ids": list(self.retained_task_ids),
            "staging_mode": self.staging_mode,
        }


@dataclass(frozen=True, slots=True)
class BulkConflictItem:
    """One structured conflict for validity or reapproval blocking."""

    task_id: str
    behavior_name: str
    focal_id: int
    partner_id: int
    start_sample_idx: int
    end_sample_idx: int
    reason: str
    conflict_class: str
    resolution_path: str
    conflicting_event_seq: int | None = None
    conflicting_event_op: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "behavior_name": self.behavior_name,
            "focal_id": int(self.focal_id),
            "partner_id": int(self.partner_id),
            "start_sample_idx": int(self.start_sample_idx),
            "end_sample_idx": int(self.end_sample_idx),
            "reason": self.reason,
            "conflict_class": self.conflict_class,
            "resolution_path": self.resolution_path,
            "conflicting_event_seq": self.conflicting_event_seq,
            "conflicting_event_op": self.conflicting_event_op,
        }


@dataclass(frozen=True, slots=True)
class BulkApprovalValidityResult:
    """Current validity of a historically applied approval epoch."""

    behavior_name: str
    historically_applied: bool
    applied_epoch_id: str | None
    projection_satisfies_applied_intent: bool
    pending_reopened: bool
    later_corrections: tuple[BulkConflictItem, ...]
    blocking_reapproval_conflicts: tuple[BulkConflictItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "behavior_name": self.behavior_name,
            "historically_applied": self.historically_applied,
            "applied_epoch_id": self.applied_epoch_id,
            "projection_satisfies_applied_intent": (
                self.projection_satisfies_applied_intent
            ),
            "pending_reopened": self.pending_reopened,
            "later_corrections": [c.to_dict() for c in self.later_corrections],
            "blocking_reapproval_conflicts": [
                c.to_dict() for c in self.blocking_reapproval_conflicts
            ],
        }


@dataclass(frozen=True, slots=True)
class BulkLabelReviewState:
    """Explicit separation of applied evidence / validity / pending reopen."""

    behavior_name: str
    applied_approval: AuthoritativeApprovalEpoch | None
    current_validity: BulkApprovalValidityResult
    pending_reopened: BulkPendingReopenState | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "behavior_name": self.behavior_name,
            "applied_approval": (
                None if self.applied_approval is None else self.applied_approval.to_dict()
            ),
            "current_validity": self.current_validity.to_dict(),
            "pending_reopened": (
                None if self.pending_reopened is None else self.pending_reopened.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class BulkLabelReopenResult:
    """Outcome of Reopen Label (sidecar-only; never scientific)."""

    ok: bool
    behavior_name: str
    relative_to_approval_epoch_id: str | None
    already_reopened: bool
    pending_rejected_task_ids: tuple[str, ...]
    pending_retained_task_ids: tuple[str, ...]
    validation_error: str | None
    review_state: BulkLabelReviewState | None
    timing_ms: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "behavior_name": self.behavior_name,
            "relative_to_approval_epoch_id": self.relative_to_approval_epoch_id,
            "already_reopened": self.already_reopened,
            "pending_rejected_task_ids": list(self.pending_rejected_task_ids),
            "pending_retained_task_ids": list(self.pending_retained_task_ids),
            "validation_error": self.validation_error,
            "review_state": (
                None if self.review_state is None else self.review_state.to_dict()
            ),
            "timing_ms": dict(self.timing_ms),
        }


@dataclass
class _ReapprovalPlan:
    behavior_name: str
    label_tasks: tuple[BulkTask, ...]
    prior_epoch: AuthoritativeApprovalEpoch
    rejected: tuple[BulkTask, ...]
    retained: tuple[BulkTask, ...]
    restore: tuple[BulkTask, ...]
    newly_remove: tuple[BulkTask, ...]
    unchanged_rejected: tuple[BulkTask, ...]
    unchanged_retained: tuple[BulkTask, ...]
    need_accept: tuple[BulkTask, ...]
    epoch_id: str
    expected_cursor_event_seq: int
    expected_redo_high_water_seq: int
    pending_rejected_ids: tuple[str, ...]
    conflicts: list[BulkConflictItem] = field(default_factory=list)
    retained_targets: dict[str, tuple[str, str]] = field(default_factory=dict)
    carried_forward_evidence: list[dict[str, Any]] = field(default_factory=list)
    ownership_by_task: dict[str, dict[str, Any]] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    regeneration_count_estimate: int = 0
    regeneration_count_measured: int = 0
    regeneration_strategy: str = "batch_bulk_framewise"


# Conflict classes / resolution paths
CONFLICT_RESOLVABLE_BY_PENDING_INTENT = "resolvable_by_pending_intent"
CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO = "resolvable_by_detailed_or_undo"
CONFLICT_NOT_SAFELY_RESOLVABLE = "not_safely_resolvable"
RESOLUTION_CHANGE_PENDING = "change_pending_intent"
RESOLUTION_DETAILED_OR_UNDO = "use_detailed_review_or_undo"
RESOLUTION_NONE = "no_supported_resolution"
RESOLUTION_NONE_NEEDED = "none_needed_already_satisfies"


# ---------------------------------------------------------------------------
# Public reopen / state APIs
# ---------------------------------------------------------------------------


def reopen_bulk_label(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> BulkLabelReopenResult:
    """Reopen one label for editable pending decisions relative to its epoch.

    Reconstructs prior rejection intent from authoritative journal evidence when
    staging is not already reopened for the same epoch. Never appends scientific
    events, advances the journal cursor, or rebuilds scientific projection.
    """

    label = str(behavior_name)
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        _assert_common_authorization(session, store, inventory, behavior_name=label)
        epoch = active_scientific_approval_for_label(
            session, behavior_name=label, inventory=inventory
        )
        if epoch is None:
            raise BulkApprovalError(
                f"No active authoritative applied approval epoch for {label!r}; "
                "refusing reopen."
            )
        state = store.label_state(label)
        already = (
            state is not None
            and state.staging_mode == BULK_STAGING_MODE_REOPENED
            and state.relative_to_approval_epoch_id == epoch.epoch_id
        )
        if already:
            # Idempotent: preserve existing pending decisions.
            pass
        else:
            if (
                state is not None
                and state.staging_mode == BULK_STAGING_MODE_REOPENED
                and state.relative_to_approval_epoch_id
                and state.relative_to_approval_epoch_id != epoch.epoch_id
            ):
                raise BulkApprovalError(
                    "Label is already reopened relative to a different approval "
                    f"epoch ({state.relative_to_approval_epoch_id!r}); refusing "
                    "silent retarget to "
                    f"{epoch.epoch_id!r}."
                )
            # Reconstruct prior rejection intent only when there are no existing
            # pending marks. Never invent decisions from current label values.
            seed_from_epoch = state is None or not bool(state.rejected_task_ids)
            store.begin_reopened_staging(
                label,
                relative_to_epoch=epoch,
                seed_rejected_from_epoch=seed_from_epoch,
            )
            refreshed = store.label_state(label)
            if refreshed is not None and not refreshed.rejected_task_ids:
                for task_id in epoch.rejected_task_ids:
                    store.mark_rejected(task_id)
        timing["reopen_ms"] = (time.perf_counter() - t0) * 1000.0
        review_state = inspect_bulk_label_review_state(
            session, store, inventory, behavior_name=label
        )
        pending = review_state.pending_reopened
        assert pending is not None
        return BulkLabelReopenResult(
            ok=True,
            behavior_name=label,
            relative_to_approval_epoch_id=epoch.epoch_id,
            already_reopened=already,
            pending_rejected_task_ids=pending.rejected_task_ids,
            pending_retained_task_ids=pending.retained_task_ids,
            validation_error=None,
            review_state=review_state,
            timing_ms=timing,
        )
    except (BulkApprovalError, BulkDecisionError, EditingError) as exc:
        timing["reopen_ms"] = (time.perf_counter() - t0) * 1000.0
        return BulkLabelReopenResult(
            ok=False,
            behavior_name=label,
            relative_to_approval_epoch_id=None,
            already_reopened=False,
            pending_rejected_task_ids=(),
            pending_retained_task_ids=(),
            validation_error=str(exc),
            review_state=None,
            timing_ms=timing,
        )


def inspect_bulk_label_review_state(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> BulkLabelReviewState:
    """Return applied / validity / pending reopen state without mutation."""

    label = str(behavior_name)
    applied = active_scientific_approval_for_label(
        session, behavior_name=label, inventory=inventory
    )
    state = store.label_state(label)
    pending: BulkPendingReopenState | None = None
    if (
        state is not None
        and state.staging_mode == BULK_STAGING_MODE_REOPENED
        and state.relative_to_approval_epoch_id
    ):
        rejected = tuple(sorted(state.rejected_task_ids))
        label_ids = {t.task_id.encode() for t in inventory.by_label(label)}
        retained = tuple(sorted(label_ids - set(rejected)))
        pending = BulkPendingReopenState(
            behavior_name=label,
            relative_to_approval_epoch_id=str(state.relative_to_approval_epoch_id),
            rejected_task_ids=rejected,
            retained_task_ids=retained,
        )
    later: list[BulkConflictItem] = []
    blocking: list[BulkConflictItem] = []
    satisfies = False
    if applied is not None:
        if session.working_states is None:
            session._rebuild_working_projection()  # noqa: SLF001
        assert session.working_states is not None
        assert session.draft is not None
        active = session.draft.journal.active_events()
        later, satisfies = _evaluate_applied_intent_validity(
            inventory.by_label(label),
            applied_epoch=applied,
            working_states=session.working_states,
            active_events=active,
            reviewed_bouts=session.reviewed_bouts,
            automated_bouts=session.inspection.source.behavior_bouts,
        )
        if pending is not None:
            plan_conflicts = _scan_reapproval_conflicts(
                session,
                inventory=inventory,
                prior_epoch=applied,
                rejected_ids=set(pending.rejected_task_ids),
                retained_ids=set(pending.retained_task_ids),
            )
            blocking = list(plan_conflicts)
    validity = BulkApprovalValidityResult(
        behavior_name=label,
        historically_applied=applied is not None,
        applied_epoch_id=None if applied is None else applied.epoch_id,
        projection_satisfies_applied_intent=satisfies,
        pending_reopened=pending is not None,
        later_corrections=tuple(later),
        blocking_reapproval_conflicts=tuple(blocking),
    )
    return BulkLabelReviewState(
        behavior_name=label,
        applied_approval=applied,
        current_validity=validity,
        pending_reopened=pending,
    )


# ---------------------------------------------------------------------------
# Public reapprove API
# ---------------------------------------------------------------------------


def reapprove_bulk_label(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> BulkLabelApprovalResult:
    """Reapprove one label using compensating scientific changes only.

    Derives restore / newly-remove / unchanged groups from the prior epoch and
    reopened staging. Commits as one undo group via the prepared-group path.
    Unchanged valid reapproval is a no-op (no new journal group).
    """

    label = str(behavior_name)
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        plan = _validate_and_plan_reapproval(
            session, store, inventory, behavior_name=label
        )
    except (BulkApprovalError, EditingError, BulkDecisionError) as exc:
        timing["validation_ms"] = (time.perf_counter() - t0) * 1000.0
        return _failure_result(
            behavior_name=label,
            n_tasks=0,
            n_rejected=0,
            n_retained=0,
            validation_error=str(exc),
            timing_ms=timing,
        )
    timing["validation_and_conflict_ms"] = (time.perf_counter() - t0) * 1000.0
    plan.timing_ms.update(timing)

    if plan.conflicts:
        conflicts = tuple(
            BulkApprovalConflict(
                task_id=c.task_id,
                behavior_name=c.behavior_name,
                focal_id=c.focal_id,
                partner_id=c.partner_id,
                start_sample_idx=c.start_sample_idx,
                end_sample_idx=c.end_sample_idx,
                reason=(
                    f"[{c.conflict_class}/{c.resolution_path}] {c.reason}"
                    + (
                        f" (event_seq={c.conflicting_event_seq})"
                        if c.conflicting_event_seq is not None
                        else ""
                    )
                ),
            )
            for c in plan.conflicts
        )
        return BulkLabelApprovalResult(
            ok=False,
            behavior_name=label,
            epoch_id=None,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            affected_samples_by_direction={},
            undo_group_id=None,
            first_event_seq=None,
            last_event_seq=None,
            scientifically_committed=False,
            sidecar_reconciled=False,
            sidecar_error=None,
            conflicts=conflicts,
            validation_error=(
                f"Whole-label reapproval blocked by {len(plan.conflicts)} conflict(s)."
            ),
            timing_ms=dict(plan.timing_ms),
            regeneration_count_estimate=0,
            operation_kind="reapproval",
            prior_epoch_id=plan.prior_epoch.epoch_id,
            restored_task_ids=tuple(t.task_id.encode() for t in plan.restore),
            newly_removed_task_ids=tuple(
                t.task_id.encode() for t in plan.newly_remove
            ),
        )

    # Unchanged reapproval no-op when no scientific/status mutation required.
    # Finalize reopened staging against the existing authoritative epoch without
    # appending journal events, markers, or advancing the cursor.
    if (
        not plan.restore
        and not plan.newly_remove
        and not plan.need_accept
    ):
        return _finalize_unchanged_reopened_staging(
            session,
            store,
            inventory,
            plan=plan,
        )

    t_compile = time.perf_counter()
    group_id = new_undo_group_id()
    draft = session.draft
    assert draft is not None
    plan.expected_cursor_event_seq = int(draft.journal.cursor.cursor_event_seq)
    plan.expected_redo_high_water_seq = int(draft.journal.cursor.redo_high_water_seq)
    # Snapshot pending intent for stale-intent rejection at commit time.
    pending_snapshot = tuple(plan.pending_rejected_ids)
    n_events = len(plan.newly_remove) + len(plan.restore) + len(plan.need_accept) + 1
    seqs = draft.journal.allocate_seq_block(n_events)
    first_seq = int(seqs[0])
    last_seq = int(seqs[-1])
    events = _compile_reapproval_events(
        session,
        plan,
        undo_group_id=group_id,
        seqs=seqs,
        inventory_package_run_id=inventory.package_run_id,
    )
    plan.timing_ms["compile_ms"] = (time.perf_counter() - t_compile) * 1000.0
    plan.regeneration_count_estimate = len(plan.newly_remove) + len(plan.restore)
    plan.regeneration_strategy = _session_regeneration_strategy(session)

    t_proj = time.perf_counter()
    try:
        preview_regens = _dry_run_projection(session, events)
    except Exception as exc:  # noqa: BLE001
        plan.timing_ms["projection_preview_ms"] = (
            time.perf_counter() - t_proj
        ) * 1000.0
        return _failure_result(
            behavior_name=label,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            validation_error=f"Projection preview failed before commit: {exc}",
            timing_ms=plan.timing_ms,
            regeneration_count_estimate=plan.regeneration_count_estimate,
            regeneration_strategy=plan.regeneration_strategy,
        )
    plan.timing_ms["projection_preview_ms"] = (time.perf_counter() - t_proj) * 1000.0
    plan.timing_ms["projection_preview_regeneration_count"] = float(preview_regens)

    t_commit = time.perf_counter()
    try:
        _assert_live_parent_authorization(session, draft)
        live_pending = tuple(store.marked_task_ids(label))
        if live_pending != pending_snapshot:
            raise BulkApprovalError(
                "Pending decision set changed after reapproval preparation; "
                "refusing obsolete operation."
            )
    except BulkApprovalError as exc:
        plan.timing_ms["journal_commit_ms"] = (time.perf_counter() - t_commit) * 1000.0
        return _failure_result(
            behavior_name=label,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            validation_error=str(exc),
            timing_ms=plan.timing_ms,
            regeneration_count_estimate=plan.regeneration_count_estimate,
            regeneration_count_measured=preview_regens,
            regeneration_strategy=plan.regeneration_strategy,
        )
    try:
        finalized = session.commit_prepared_event_group(
            events,
            rebuild_projection=True,
            expected_cursor_event_seq=int(plan.expected_cursor_event_seq),
            expected_redo_high_water_seq=int(plan.expected_redo_high_water_seq),
            authorized_holder_id=store.authorized_holder_id,
            decision_store=store,
        )
    except Exception as exc:  # noqa: BLE001
        plan.timing_ms["journal_commit_ms"] = (time.perf_counter() - t_commit) * 1000.0
        commit_state = _scientific_commit_outcome(
            draft.journal,
            undo_group_id=group_id,
            last_event_seq=last_seq,
        )
        if commit_state == "committed":
            return BulkLabelApprovalResult(
                ok=False,
                behavior_name=label,
                epoch_id=plan.epoch_id,
                n_tasks=len(plan.label_tasks),
                n_rejected=len(plan.rejected),
                n_retained=len(plan.retained),
                affected_samples_by_direction=_affected_samples(plan.newly_remove),
                undo_group_id=group_id,
                first_event_seq=first_seq,
                last_event_seq=last_seq,
                scientifically_committed=True,
                sidecar_reconciled=False,
                sidecar_error=None,
                conflicts=(),
                validation_error=(
                    "Scientific journal commit succeeded but a post-commit "
                    f"step failed: {exc}"
                ),
                timing_ms=dict(plan.timing_ms),
                regeneration_count_estimate=plan.regeneration_count_estimate,
                committed_event_ops=tuple(e.op for e in events),
                operation_kind="reapproval",
                prior_epoch_id=plan.prior_epoch.epoch_id,
                restored_task_ids=tuple(t.task_id.encode() for t in plan.restore),
                newly_removed_task_ids=tuple(
                    t.task_id.encode() for t in plan.newly_remove
                ),
                regeneration_count_measured=preview_regens,
                regeneration_strategy=plan.regeneration_strategy,
            )
        if commit_state == "uncertain":
            return _failure_result(
                behavior_name=label,
                n_tasks=len(plan.label_tasks),
                n_rejected=len(plan.rejected),
                n_retained=len(plan.retained),
                validation_error=(
                    "Scientific commit outcome is uncertain after journal fault; "
                    "do not retry automatically — reopen/reconcile the draft "
                    f"journal before continuing ({exc})"
                ),
                timing_ms=plan.timing_ms,
                regeneration_count_estimate=plan.regeneration_count_estimate,
                regeneration_count_measured=preview_regens,
                regeneration_strategy=plan.regeneration_strategy,
            )
        return _failure_result(
            behavior_name=label,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            validation_error=f"Scientific journal commit failed: {exc}",
            timing_ms=plan.timing_ms,
            regeneration_count_estimate=plan.regeneration_count_estimate,
            regeneration_count_measured=preview_regens,
            regeneration_strategy=plan.regeneration_strategy,
        )
    plan.timing_ms["journal_commit_ms"] = (time.perf_counter() - t_commit) * 1000.0
    commit_regens = int(
        (session.apply_meta or {}).get("regeneration_count_measured", 0)
    )
    plan.timing_ms["commit_rebuild_regeneration_count"] = float(commit_regens)
    measured_total = int(preview_regens) + int(commit_regens)
    plan.regeneration_count_measured = measured_total

    t_side = time.perf_counter()
    sidecar_error: str | None = None
    sidecar_ok = False
    try:
        epochs = extract_authoritative_approval_epochs(
            draft.journal.events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
        new_epoch = None
        for epoch in epochs:
            if epoch.epoch_id == plan.epoch_id:
                new_epoch = epoch
                break
        if new_epoch is None:
            new_epoch = AuthoritativeApprovalEpoch(
                epoch_id=plan.epoch_id,
                behavior_name=label,
                undo_group_id=group_id,
                marker_event_seq=last_seq,
                first_event_seq=first_seq,
                last_event_seq=last_seq,
                rejected_task_ids=tuple(t.task_id.encode() for t in plan.rejected),
                retained_task_ids=tuple(t.task_id.encode() for t in plan.retained),
                parent_package_run_id=draft.parent_package_run_id,
                review_run_id=draft.review_run_id,
                approval_kind=BULK_APPROVAL_KIND_REAPPROVAL,
                prior_epoch_id=plan.prior_epoch.epoch_id,
                newly_removed_task_ids=tuple(
                    t.task_id.encode() for t in plan.newly_remove
                ),
                restored_task_ids=tuple(t.task_id.encode() for t in plan.restore),
                unchanged_rejected_task_ids=tuple(
                    t.task_id.encode() for t in plan.unchanged_rejected
                ),
                unchanged_retained_task_ids=tuple(
                    t.task_id.encode() for t in plan.unchanged_retained
                ),
                newly_accepted_task_ids=tuple(
                    t.task_id.encode() for t in plan.need_accept
                ),
            )
        store.finalize_after_committed_approval(
            behavior_name=label,
            committed_epoch=new_epoch,
            persist=True,
        )
        store.apply_approval_cache_reconciliation(
            authoritative_epochs=epochs,
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
            persist=True,
        )
        sidecar_ok = True
    except Exception as exc:  # noqa: BLE001
        sidecar_error = f"Sidecar reconciliation failed after scientific commit: {exc}"
    plan.timing_ms["sidecar_reconcile_ms"] = (time.perf_counter() - t_side) * 1000.0

    return BulkLabelApprovalResult(
        ok=True,
        behavior_name=label,
        epoch_id=plan.epoch_id,
        n_tasks=len(plan.label_tasks),
        n_rejected=len(plan.rejected),
        n_retained=len(plan.retained),
        affected_samples_by_direction=_affected_samples(plan.newly_remove),
        undo_group_id=group_id,
        first_event_seq=first_seq,
        last_event_seq=last_seq,
        scientifically_committed=True,
        sidecar_reconciled=sidecar_ok,
        sidecar_error=sidecar_error,
        conflicts=(),
        validation_error=None,
        timing_ms=dict(plan.timing_ms),
        regeneration_count_estimate=plan.regeneration_count_estimate,
        committed_event_ops=tuple(e.op for e in finalized),
        operation_kind="reapproval",
        prior_epoch_id=plan.prior_epoch.epoch_id,
        restored_task_ids=tuple(t.task_id.encode() for t in plan.restore),
        newly_removed_task_ids=tuple(t.task_id.encode() for t in plan.newly_remove),
        regeneration_count_measured=measured_total,
        regeneration_strategy=plan.regeneration_strategy,
    )


def _finalize_unchanged_reopened_staging(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    plan: _ReapprovalPlan,
) -> BulkLabelApprovalResult:
    """Clear reopened staging for a scientifically unchanged reapproval.

    Retains the existing authoritative applied epoch. Does not append scientific
    events, approval markers, or advance the journal cursor/redo state.
    """

    label = plan.behavior_name
    draft = session.draft
    assert draft is not None
    t_side = time.perf_counter()
    pending_snapshot = tuple(plan.pending_rejected_ids)
    try:
        _assert_live_parent_authorization(session, draft)
        if not draft.lock.is_held or draft.lock.holder_id is None:
            raise BulkApprovalError(
                "Unchanged reapproval finalization requires a live held WriterLock."
            )
        on_disk = draft.lock.read()
        if on_disk is None or on_disk.holder_id != draft.lock.holder_id:
            raise BulkApprovalError(
                "Unchanged reapproval finalization requires live on-disk "
                "WriterLock ownership."
            )
        if store.authorized_holder_id != draft.lock.holder_id:
            raise BulkApprovalError(
                "BulkDecisionStore is not authorized by the current WriterLock "
                "acquisition."
            )
        live_pending = tuple(store.marked_task_ids(label))
        if live_pending != pending_snapshot:
            raise BulkApprovalError(
                "Pending decision set changed after unchanged-reapproval "
                "preparation; refusing obsolete operation."
            )
        live_prior = active_scientific_approval_for_label(
            session, behavior_name=label, inventory=inventory
        )
        if live_prior is None or live_prior.epoch_id != plan.prior_epoch.epoch_id:
            raise BulkApprovalError(
                "Applicable authoritative base epoch changed after unchanged-"
                "reapproval preparation; refusing obsolete operation."
            )
        if int(draft.journal.cursor.cursor_event_seq) != int(
            plan.expected_cursor_event_seq
        ) or int(draft.journal.cursor.redo_high_water_seq) != int(
            plan.expected_redo_high_water_seq
        ):
            raise BulkApprovalError(
                "Journal cursor or redo state changed after unchanged-reapproval "
                "preparation; refusing obsolete operation."
            )
        state = store.label_state(label)
        if (
            state is None
            or state.staging_mode != BULK_STAGING_MODE_REOPENED
            or state.relative_to_approval_epoch_id != plan.prior_epoch.epoch_id
        ):
            raise BulkApprovalError(
                f"Label {label!r} is no longer in reopened staging relative to "
                f"the authoritative epoch {plan.prior_epoch.epoch_id!r}."
            )
    except BulkApprovalError as exc:
        plan.timing_ms["sidecar_reconcile_ms"] = (
            time.perf_counter() - t_side
        ) * 1000.0
        return BulkLabelApprovalResult(
            ok=False,
            behavior_name=label,
            epoch_id=plan.prior_epoch.epoch_id,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            affected_samples_by_direction={},
            undo_group_id=None,
            first_event_seq=None,
            last_event_seq=None,
            scientifically_committed=False,
            sidecar_reconciled=False,
            sidecar_error=None,
            conflicts=(),
            validation_error=str(exc),
            timing_ms=dict(plan.timing_ms),
            regeneration_count_estimate=0,
            operation_kind="unchanged_noop",
            prior_epoch_id=plan.prior_epoch.epoch_id,
            restored_task_ids=(),
            newly_removed_task_ids=(),
        )

    sidecar_error: str | None = None
    sidecar_ok = False
    try:
        store.finalize_after_committed_approval(
            behavior_name=label,
            committed_epoch=plan.prior_epoch,
            persist=True,
        )
        epochs = extract_authoritative_approval_epochs(
            draft.journal.events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
        store.apply_approval_cache_reconciliation(
            authoritative_epochs=epochs,
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
            persist=True,
        )
        sidecar_ok = True
    except Exception as exc:  # noqa: BLE001
        sidecar_error = (
            "Sidecar staging finalization failed after unchanged reapproval "
            f"validation: {exc}"
        )
    plan.timing_ms["sidecar_reconcile_ms"] = (time.perf_counter() - t_side) * 1000.0

    if not sidecar_ok:
        return BulkLabelApprovalResult(
            ok=False,
            behavior_name=label,
            epoch_id=plan.prior_epoch.epoch_id,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            affected_samples_by_direction={},
            undo_group_id=None,
            first_event_seq=None,
            last_event_seq=None,
            scientifically_committed=False,
            sidecar_reconciled=False,
            sidecar_error=sidecar_error,
            conflicts=(),
            validation_error=sidecar_error,
            timing_ms=dict(plan.timing_ms),
            regeneration_count_estimate=0,
            operation_kind="unchanged_noop",
            prior_epoch_id=plan.prior_epoch.epoch_id,
            restored_task_ids=(),
            newly_removed_task_ids=(),
        )

    return BulkLabelApprovalResult(
        ok=True,
        behavior_name=label,
        epoch_id=plan.prior_epoch.epoch_id,
        n_tasks=len(plan.label_tasks),
        n_rejected=len(plan.rejected),
        n_retained=len(plan.retained),
        affected_samples_by_direction={},
        undo_group_id=None,
        first_event_seq=None,
        last_event_seq=None,
        scientifically_committed=False,
        sidecar_reconciled=True,
        sidecar_error=None,
        conflicts=(),
        validation_error=None,
        timing_ms=dict(plan.timing_ms),
        regeneration_count_estimate=0,
        operation_kind="unchanged_noop",
        prior_epoch_id=plan.prior_epoch.epoch_id,
        restored_task_ids=(),
        newly_removed_task_ids=(),
    )


def reconcile_bulk_decisions_after_cursor_move(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
) -> dict[str, Any]:
    """Deterministic sidecar reconciliation after undo/redo / draft reopen.

    Precedence:
    1. Valid newer pending reopened edits relative to an still-active base epoch
       are preserved.
    2. Pending staging relative to a missing/superseded epoch is preserved but
       reported as requiring explicit conflict handling (no silent retarget /
       discard).
    3. After undo of an approval/reapproval group, reconstruct editable staging
       from the undone epoch intent when the prior active epoch is available and
       no newer pending edits exist for a different base.
    4. Never invent pending decisions for discarded/unavailable epoch intent.
    """

    assert session.draft is not None
    draft = session.draft
    epochs = journal_authoritative_epochs_for_session(session, inventory=inventory)
    active_by_label: dict[str, AuthoritativeApprovalEpoch] = {}
    for epoch in epochs:
        current = active_by_label.get(epoch.behavior_name)
        if current is None or int(epoch.marker_event_seq) > int(
            current.marker_event_seq
        ):
            active_by_label[epoch.behavior_name] = epoch

    report: dict[str, Any] = {"labels": {}, "actions": []}
    cursor = draft.journal.cursor
    # Detect undone approval groups still present in the redo branch.
    undone_epochs = _undone_approval_epochs(
        draft.journal.events,
        cursor_event_seq=cursor.cursor_event_seq,
        redo_high_water_seq=cursor.redo_high_water_seq,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
    )

    for behavior in sorted(
        set(inventory.available_labels) | set(store.label_states()) | set(active_by_label)
    ):
        state = store.label_state(behavior)
        active = active_by_label.get(behavior)
        label_report: dict[str, Any] = {
            "active_epoch_id": None if active is None else active.epoch_id,
            "staging_mode": None if state is None else state.staging_mode,
            "relative_to_approval_epoch_id": (
                None if state is None else state.relative_to_approval_epoch_id
            ),
            "status": "ok",
        }
        if (
            state is not None
            and state.staging_mode == BULK_STAGING_MODE_REOPENED
            and state.relative_to_approval_epoch_id
        ):
            rel = state.relative_to_approval_epoch_id
            if active is None or active.epoch_id != rel:
                label_report["status"] = "base_epoch_conflict"
                label_report["detail"] = (
                    "Pending reopened decisions reference a missing or superseded "
                    f"base epoch {rel!r}; preserving pending marks and refusing "
                    "silent retarget."
                )
                report["actions"].append(
                    {
                        "behavior_name": behavior,
                        "action": "preserve_pending_require_conflict_handling",
                        "relative_to_approval_epoch_id": rel,
                    }
                )
            else:
                label_report["status"] = "preserve_reopened_pending"
        elif active is not None and (
            state is None or state.staging_mode != BULK_STAGING_MODE_REOPENED
        ):
            # Look for an immediately undone reapproval/approval for this label.
            candidate = undone_epochs.get(behavior)
            if candidate is not None and (
                state is None or not state.rejected_task_ids
            ):
                store.begin_reopened_staging(
                    behavior,
                    relative_to_epoch=active,
                    seed_rejected_from_epoch=False,
                )
                # Reconstruct undone intent as pending relative to restored epoch.
                for tid in candidate.rejected_task_ids:
                    store.mark_rejected(tid)
                # Clear marks that should be retained under undone intent.
                for tid in list(store.marked_task_ids(behavior)):
                    if tid not in set(candidate.rejected_task_ids):
                        store.restore(tid)
                label_report["status"] = "reconstructed_undone_intent"
                report["actions"].append(
                    {
                        "behavior_name": behavior,
                        "action": "reconstruct_undone_epoch_as_pending",
                        "undone_epoch_id": candidate.epoch_id,
                        "relative_to_approval_epoch_id": active.epoch_id,
                    }
                )
        report["labels"][behavior] = label_report

    store.apply_approval_cache_reconciliation(
        authoritative_epochs=epochs,
        cursor_event_seq=cursor.cursor_event_seq,
        superseded_event_seqs=cursor.superseded_event_seqs,
        persist=True,
    )
    return report


# ---------------------------------------------------------------------------
# Planning / ownership / conflicts
# ---------------------------------------------------------------------------


def _validate_and_plan_reapproval(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> _ReapprovalPlan:
    _assert_common_authorization(session, store, inventory, behavior_name=behavior_name)
    draft = session.draft
    assert draft is not None

    prior = active_scientific_approval_for_label(
        session, behavior_name=behavior_name, inventory=inventory
    )
    if prior is None:
        raise BulkApprovalError(
            f"No active applied approval epoch for {behavior_name!r}; "
            "use approve_bulk_label for first-time approval."
        )
    state = store.label_state(behavior_name)
    if (
        state is None
        or state.staging_mode != BULK_STAGING_MODE_REOPENED
        or state.relative_to_approval_epoch_id != prior.epoch_id
    ):
        raise BulkApprovalError(
            f"Label {behavior_name!r} is not in reopened staging relative to the "
            f"active approval epoch {prior.epoch_id!r}."
        )

    label_tasks = inventory.by_label(behavior_name)
    encoded = [t.task_id.encode() for t in label_tasks]
    label_id_set = set(encoded)
    marked_ids = store.marked_task_ids(behavior_name)
    foreign = [tid for tid in marked_ids if tid not in label_id_set]
    if foreign:
        raise BulkApprovalError(
            "Rejected task ids are not within the complete label inventory: "
            f"{foreign!r}."
        )
    rejected = tuple(store.marked_tasks(behavior_name))
    retained = tuple(store.retained_candidates(behavior_name))
    if len(rejected) + len(retained) != len(label_tasks):
        raise BulkApprovalError(
            "Retained/rejected partition does not cover the complete label inventory."
        )

    old_rejected = set(prior.rejected_task_ids)
    old_retained = set(prior.retained_task_ids)
    new_rejected = {t.task_id.encode() for t in rejected}
    new_retained = {t.task_id.encode() for t in retained}

    restore_ids = old_rejected & new_retained
    newly_remove_ids = old_retained & new_rejected
    unchanged_rejected_ids = old_rejected & new_rejected
    unchanged_retained_ids = old_retained & new_retained

    by_id = {t.task_id.encode(): t for t in label_tasks}
    restore = tuple(by_id[i] for i in sorted(restore_ids))
    newly_remove = tuple(by_id[i] for i in sorted(newly_remove_ids))
    unchanged_rejected = tuple(by_id[i] for i in sorted(unchanged_rejected_ids))
    unchanged_retained = tuple(by_id[i] for i in sorted(unchanged_retained_ids))

    if session.working_states is None:
        session._rebuild_working_projection()  # noqa: SLF001
    assert session.working_states is not None
    active = draft.journal.active_events()

    plan = _ReapprovalPlan(
        behavior_name=behavior_name,
        label_tasks=label_tasks,
        prior_epoch=prior,
        rejected=rejected,
        retained=retained,
        restore=restore,
        newly_remove=newly_remove,
        unchanged_rejected=unchanged_rejected,
        unchanged_retained=unchanged_retained,
        need_accept=(),
        epoch_id=f"bulk_epoch_{uuid4().hex}",
        expected_cursor_event_seq=int(draft.journal.cursor.cursor_event_seq),
        expected_redo_high_water_seq=int(draft.journal.cursor.redo_high_water_seq),
        pending_rejected_ids=tuple(marked_ids),
    )

    plan.conflicts.extend(
        _scan_reapproval_conflicts(
            session,
            inventory=inventory,
            prior_epoch=prior,
            rejected_ids=new_rejected,
            retained_ids=new_retained,
            ownership_out=plan.ownership_by_task,
            carried_out=plan.carried_forward_evidence,
        )
    )

    if plan.conflicts:
        return plan

    # Preview post-compensation projection for retained acceptance targets.
    if session.baseline_states is None:
        session._load_baseline_states()  # noqa: SLF001
    assert session.baseline_states is not None
    preview_events: list[CorrectionEvent] = []
    seq = 20_000
    for task in newly_remove:
        preview_events.append(
            _build_removal_event(
                session, task, event_seq=seq, undo_group_id="preview"
            )
        )
        seq += 1
    for task in restore:
        ownership = plan.ownership_by_task[task.task_id.encode()]
        preview_events.append(
            _build_restoration_event(
                session,
                task,
                event_seq=seq,
                undo_group_id="preview",
                prior_epoch_id=prior.epoch_id,
                prior_removal_event_seq=int(ownership["removal_event_seq"]),
            )
        )
        seq += 1
    try:
        _post_states, reviewed, _changed, _n = replay_active_correction_chain(
            session.baseline_states,
            [*active, *preview_events],
            review_run_id=draft.review_run_id,
            parent_package_run_id=session.package_run_id,
            source_s8_run_id=session.inspection.source.source_s8.run_id,
            source_s7_run_id=session.inspection.source.source_s7_run_id,
            source_s6_run_id=session.inspection.source.source_s6_run_id,
            automated_bouts=session.inspection.source.behavior_bouts,
            sync_index=session.inspection.source.sync_index,
            regeneration_strategy=_session_regeneration_strategy(session),
        )
    except Exception as exc:  # noqa: BLE001
        raise BulkApprovalError(
            f"Unable to preview post-compensation projection for retained targets: {exc}"
        ) from exc

    need_accept: list[BulkTask] = []
    for task in retained:
        tid = task.task_id.encode()
        target = _resolve_retained_status_target(
            task,
            reviewed_bouts=reviewed,
            automated_bouts=session.inspection.source.behavior_bouts,
        )
        if target is None:
            plan.conflicts.append(
                _conflict_item(
                    task,
                    "Ambiguous or missing retained status target after compensations.",
                    conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                    resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                )
            )
            continue
        plan.retained_targets[tid] = target
        if tid in restore_ids:
            need_accept.append(task)
            continue
        # Previously retained: keep existing acceptance when still valid.
        if _existing_bulk_acceptance_valid(
            active_events=active,
            task=task,
            target=target,
            prior_epoch=prior,
        ):
            plan.carried_forward_evidence.append(
                {
                    "task_id": tid,
                    "decision": "retained",
                    "evidence_kind": "prior_acceptance_still_valid",
                    "prior_epoch_id": prior.epoch_id,
                }
            )
            continue
        need_accept.append(task)

    plan.need_accept = tuple(need_accept)
    return plan


def _scan_reapproval_conflicts(
    session: EditingSession,
    *,
    inventory: BulkTaskInventory,
    prior_epoch: AuthoritativeApprovalEpoch,
    rejected_ids: set[str],
    retained_ids: set[str],
    ownership_out: dict[str, dict[str, Any]] | None = None,
    carried_out: list[dict[str, Any]] | None = None,
) -> list[BulkConflictItem]:
    assert session.draft is not None
    assert session.working_states is not None
    working = session.working_states
    active = session.draft.journal.active_events()
    label_tasks = inventory.by_label(prior_epoch.behavior_name)
    by_id = {t.task_id.encode(): t for t in label_tasks}
    old_rejected = set(prior_epoch.rejected_task_ids)
    old_retained = set(prior_epoch.retained_task_ids)
    conflicts: list[BulkConflictItem] = []

    for tid in sorted(by_id):
        task = by_id[tid]
        want_reject = tid in rejected_ids
        want_retain = tid in retained_ids
        if want_reject == want_retain:
            conflicts.append(
                _conflict_item(
                    task,
                    "Task intent is neither rejected nor retained.",
                    conflict_class=CONFLICT_NOT_SAFELY_RESOLVABLE,
                    resolution_path=RESOLUTION_NONE,
                )
            )
            continue

        mask = _direction_interval_mask(
            working,
            focal_id=task.focal_id,
            partner_id=task.partner_id,
            start=task.start_sample_idx,
            end=task.end_sample_idx,
        )
        expected_rows = int(task.end_sample_idx) - int(task.start_sample_idx) + 1
        if int(mask.sum()) != expected_rows:
            conflicts.append(
                _conflict_item(
                    task,
                    "Intended exclusive cells are missing or ambiguous in the "
                    f"working projection (expected {expected_rows} rows, found "
                    f"{int(mask.sum())}).",
                    conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                    resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                )
            )
            continue

        labels = sorted(
            {str(x) for x in working.loc[mask, "behavior_label"].tolist()}
        )
        reasons = []
        if "undefined_reason" in working.columns:
            reasons = sorted(
                {
                    str(x)
                    for x in working.loc[mask, "undefined_reason"]
                    .fillna("")
                    .astype(str)
                    .tolist()
                }
            )

        # Four groups
        if tid in old_rejected and want_retain:
            ownership = _establish_bulk_removal_ownership(
                task,
                prior_epoch=prior_epoch,
                active_events=active,
            )
            if ownership is None:
                later = _last_overlapping_exclusive_write(active, task)
                conflicts.append(
                    _conflict_item(
                        task,
                        "Cannot establish journal-derived bulk-removal ownership "
                        "for restoration (later exclusive correction may have "
                        "superseded ownership).",
                        conflict_class=(
                            CONFLICT_RESOLVABLE_BY_PENDING_INTENT
                            if later is not None
                            else CONFLICT_NOT_SAFELY_RESOLVABLE
                        ),
                        resolution_path=(
                            RESOLUTION_CHANGE_PENDING
                            if later is not None
                            else RESOLUTION_NONE
                        ),
                        conflicting_event_seq=(
                            None if later is None else int(later.event_seq)
                        ),
                        conflicting_event_op=None if later is None else later.op,
                    )
                )
                continue
            if labels != [LABEL_UNDEFINED_VALUE] or reasons != [
                UNDEFINED_REASON_MANUALLY_REMOVED
            ]:
                conflicts.append(
                    _conflict_item(
                        task,
                        "Owned residual no longer matches manually_removed "
                        f"undefined (labels={labels!r}, reasons={reasons!r}).",
                        conflict_class=CONFLICT_RESOLVABLE_BY_PENDING_INTENT,
                        resolution_path=RESOLUTION_CHANGE_PENDING,
                    )
                )
                continue
            if ownership_out is not None:
                ownership_out[tid] = ownership
        elif tid in old_retained and want_reject:
            if labels != [task.behavior_name]:
                conflicts.append(
                    _conflict_item(
                        task,
                        "Expected retained automated label no longer matches "
                        f"current cells (expected {task.behavior_name!r}, found "
                        f"{labels!r}).",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    )
                )
                continue
            later = _last_overlapping_exclusive_write(
                active, task, after_seq=int(prior_epoch.last_event_seq)
            )
            if later is not None:
                conflicts.append(
                    _conflict_item(
                        task,
                        "Later exclusive correction overlaps a newly rejected "
                        "previously-retained task.",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                        conflicting_event_seq=int(later.event_seq),
                        conflicting_event_op=later.op,
                    )
                )
                continue
        elif tid in old_rejected and want_reject:
            # Preservation of an already-valid removal does not require bulk
            # mutation ownership. Restoration ownership remains separate.
            satisfied, satisfy_reason = _removal_intent_fully_satisfied(
                working.loc[mask]
            )
            if not satisfied:
                conflicts.append(
                    _conflict_item(
                        task,
                        "Unchanged rejected task no longer satisfies the approved "
                        f"manually_removed residual ({satisfy_reason}; "
                        f"labels={labels!r}, reasons={reasons!r}).",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    )
                )
                continue
            ownership = _establish_bulk_removal_ownership(
                task,
                prior_epoch=prior_epoch,
                active_events=active,
                allow_carried_forward=True,
            )
            prior_removal = _latest_matching_bulk_removal_event(
                task, active_events=active
            )
            later = _last_overlapping_exclusive_write(
                active,
                task,
                after_seq=(
                    None
                    if prior_removal is None
                    else int(prior_removal.event_seq)
                ),
            )
            if ownership is not None and ownership_out is not None:
                ownership_out[tid] = ownership
            if carried_out is not None:
                if ownership is not None:
                    carried_out.append(
                        {
                            "task_id": tid,
                            "decision": "rejected",
                            "evidence_kind": "carried_forward_bulk_removal",
                            "prior_epoch_id": prior_epoch.epoch_id,
                            "removal_event_seq": int(
                                ownership["removal_event_seq"]
                            ),
                            "prior_bulk_removal_event_seq": int(
                                ownership["removal_event_seq"]
                            ),
                            "last_relevant_exclusive_write_seq": int(
                                ownership["removal_event_seq"]
                            ),
                            "bulk_restoration_ownership_established": True,
                        }
                    )
                else:
                    carried_out.append(
                        {
                            "task_id": tid,
                            "decision": "rejected",
                            "evidence_kind": "satisfied_removal_intent_preserved",
                            "prior_epoch_id": prior_epoch.epoch_id,
                            "prior_bulk_removal_event_seq": (
                                None
                                if prior_removal is None
                                else int(prior_removal.event_seq)
                            ),
                            "last_relevant_exclusive_write_seq": (
                                None
                                if later is None
                                else int(later.event_seq)
                            ),
                            "bulk_restoration_ownership_established": False,
                        }
                    )
        elif tid in old_retained and want_retain:
            if labels != [task.behavior_name]:
                conflicts.append(
                    _conflict_item(
                        task,
                        "Unchanged retained task no longer matches expected "
                        f"classification (expected {task.behavior_name!r}, found "
                        f"{labels!r}).",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    )
                )
                continue
            later = _last_overlapping_exclusive_write(
                active, task, after_seq=int(prior_epoch.last_event_seq)
            )
            if later is not None:
                # Same-value detailed paint still establishes independent ownership.
                conflicts.append(
                    _conflict_item(
                        task,
                        "Later exclusive correction overlaps an unchanged retained "
                        "task (including same-value writes).",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                        conflicting_event_seq=int(later.event_seq),
                        conflicting_event_op=later.op,
                    )
                )
                continue
            if carried_out is not None:
                carried_out.append(
                    {
                        "task_id": tid,
                        "decision": "retained",
                        "evidence_kind": "unchanged_classification_valid",
                        "prior_epoch_id": prior_epoch.epoch_id,
                    }
                )
    return conflicts


def _removal_intent_fully_satisfied(
    cells: pd.DataFrame,
) -> tuple[bool, str]:
    """Return whether cells unambiguously satisfy approved bulk-removal science."""

    if cells.empty:
        return False, "empty directional interval"
    labels = sorted({str(x) for x in cells["behavior_label"].tolist()})
    if labels != [LABEL_UNDEFINED_VALUE]:
        return False, f"behavior_label={labels!r}"
    if "undefined_reason" not in cells.columns:
        return False, "undefined_reason column missing"
    reasons = sorted(
        {str(x) for x in cells["undefined_reason"].fillna("").astype(str).tolist()}
    )
    if reasons != [UNDEFINED_REASON_MANUALLY_REMOVED]:
        return False, f"undefined_reason={reasons!r}"
    if "label_reconstruction" in cells.columns:
        reconstructions = sorted(
            {
                str(x)
                for x in cells["label_reconstruction"].fillna("").astype(str).tolist()
            }
        )
        if reconstructions != [LABEL_RECONSTRUCTION_MANUAL]:
            return False, f"label_reconstruction={reconstructions!r}"
    pred_labels = [
        lab for lab in EXCLUSIVE_ETHOGRAM_LABELS if lab != LABEL_UNDEFINED_VALUE
    ]
    for lab in pred_labels:
        col = f"pred_{lab}"
        if col not in cells.columns:
            continue
        values = {int(x) for x in cells[col].fillna(0).astype(int).tolist()}
        if values != {0}:
            return False, f"{col} not cleared ({sorted(values)!r})"
    return True, "ok"


def _latest_matching_bulk_removal_event(
    task: BulkTask,
    *,
    active_events: Sequence[CorrectionEvent],
) -> CorrectionEvent | None:
    """Return the latest active bulk-removal event bound to ``task``, if any."""

    tid = task.task_id.encode()
    matching: list[CorrectionEvent] = []
    for event in active_events:
        if event.op != OP_SET_EXCLUSIVE_LABEL:
            continue
        if str(event.label) != LABEL_UNDEFINED_VALUE:
            continue
        payload = _payload(event)
        if not bool(payload.get("bulk_removal")):
            continue
        if str(payload.get("bulk_task_id") or "") != tid:
            continue
        if event.focal_id is None or int(event.focal_id) != int(task.focal_id):
            continue
        if event.partner_id is None or int(event.partner_id) != int(task.partner_id):
            continue
        if event.start_sample_idx is None or int(event.start_sample_idx) != int(
            task.start_sample_idx
        ):
            continue
        if event.end_sample_idx is None or int(event.end_sample_idx) != int(
            task.end_sample_idx
        ):
            continue
        if payload.get("undefined_reason") != UNDEFINED_REASON_MANUALLY_REMOVED:
            continue
        matching.append(event)
    if not matching:
        return None
    matching.sort(key=lambda e: int(e.event_seq))
    return matching[-1]


def _establish_bulk_removal_ownership(
    task: BulkTask,
    *,
    prior_epoch: AuthoritativeApprovalEpoch,
    active_events: Sequence[CorrectionEvent],
    allow_carried_forward: bool = True,
) -> dict[str, Any] | None:
    """Derive bulk-removal ownership from active journal events (fail closed)."""

    tid = task.task_id.encode()
    owner = _latest_matching_bulk_removal_event(task, active_events=active_events)
    if owner is None:
        return None
    # Any later overlapping exclusive write supersedes ownership.
    later = _last_overlapping_exclusive_write(
        active_events, task, after_seq=int(owner.event_seq)
    )
    if later is not None:
        return None
    # Owner must be at/after some approval that declared this task rejected,
    # or carried forward unchanged across reapproval epochs.
    if int(owner.event_seq) > int(prior_epoch.last_event_seq) and not allow_carried_forward:
        # Removal after the prior epoch without being part of that epoch's
        # authority is not owned by this reopen context.
        return None
    return {
        "removal_event_seq": int(owner.event_seq),
        "removal_undo_group_id": owner.undo_group_id,
        "prior_epoch_id": prior_epoch.epoch_id,
        "bulk_task_id": tid,
    }


def _last_overlapping_exclusive_write(
    active_events: Sequence[CorrectionEvent],
    task: BulkTask,
    *,
    after_seq: int | None = None,
) -> CorrectionEvent | None:
    last: CorrectionEvent | None = None
    for event in active_events:
        if event.op != OP_SET_EXCLUSIVE_LABEL:
            continue
        # Independent Contact/SBS writes are not exclusive ownership changes.
        if event.channel in (CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE):
            continue
        if event.op in (OP_SET_PARALLEL_PRED, OP_CLEAR_PARALLEL_PRED):
            continue
        if event.focal_id is None or event.partner_id is None:
            continue
        if int(event.focal_id) != int(task.focal_id):
            continue
        if int(event.partner_id) != int(task.partner_id):
            continue
        if event.start_sample_idx is None or event.end_sample_idx is None:
            continue
        if after_seq is not None and int(event.event_seq) <= int(after_seq):
            continue
        if not _intervals_overlap(
            int(event.start_sample_idx),
            int(event.end_sample_idx),
            int(task.start_sample_idx),
            int(task.end_sample_idx),
        ):
            continue
        last = event
    return last


def _existing_bulk_acceptance_valid(
    *,
    active_events: Sequence[CorrectionEvent],
    task: BulkTask,
    target: tuple[str, str],
    prior_epoch: AuthoritativeApprovalEpoch,
) -> bool:
    tid = task.task_id.encode()
    target_id, _target_kind = target
    last: CorrectionEvent | None = None
    for event in active_events:
        if event.op != OP_SET_BOUT_REVIEW_STATUS:
            continue
        if str(event.target_bout_id or "") != str(target_id):
            continue
        payload = _payload(event)
        bound = str(payload.get("bulk_task_id") or "")
        if bound not in ("", tid):
            continue
        last = event
    if last is None:
        return False
    if last.status != STATUS_ACCEPTED:
        return False
    # Acceptance after a later geometry-changing exclusive write is not trusted
    # unless it targets this task after the prior epoch.
    later = _last_overlapping_exclusive_write(
        active_events, task, after_seq=int(prior_epoch.last_event_seq)
    )
    return not (later is not None and int(last.event_seq) <= int(later.event_seq))


def _evaluate_applied_intent_validity(
    label_tasks: Sequence[BulkTask],
    *,
    applied_epoch: AuthoritativeApprovalEpoch,
    working_states: pd.DataFrame,
    active_events: Sequence[CorrectionEvent],
    reviewed_bouts: pd.DataFrame | None,
    automated_bouts: pd.DataFrame | None,
) -> tuple[list[BulkConflictItem], bool]:
    later: list[BulkConflictItem] = []
    rejected = set(applied_epoch.rejected_task_ids)
    for task in label_tasks:
        tid = task.task_id.encode()
        later_write = _last_overlapping_exclusive_write(
            active_events, task, after_seq=int(applied_epoch.last_event_seq)
        )
        if later_write is not None:
            later.append(
                _conflict_item(
                    task,
                    "Later exclusive correction affects an applied-approval task.",
                    conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                    resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    conflicting_event_seq=int(later_write.event_seq),
                    conflicting_event_op=later_write.op,
                )
            )
            continue
        mask = _direction_interval_mask(
            working_states,
            focal_id=task.focal_id,
            partner_id=task.partner_id,
            start=task.start_sample_idx,
            end=task.end_sample_idx,
        )
        expected_rows = int(task.end_sample_idx) - int(task.start_sample_idx) + 1
        if int(mask.sum()) != expected_rows:
            later.append(
                _conflict_item(
                    task,
                    "Applied-approval task cells are missing or ambiguous.",
                    conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                    resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                )
            )
            continue
        labels = sorted(
            {str(x) for x in working_states.loc[mask, "behavior_label"].tolist()}
        )
        if tid in rejected:
            reasons = []
            if "undefined_reason" in working_states.columns:
                reasons = sorted(
                    {
                        str(x)
                        for x in working_states.loc[mask, "undefined_reason"]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    }
                )
            if labels != [LABEL_UNDEFINED_VALUE] or reasons != [
                UNDEFINED_REASON_MANUALLY_REMOVED
            ]:
                later.append(
                    _conflict_item(
                        task,
                        "Applied rejected intent no longer matches current residual.",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    )
                )
        else:
            if labels != [task.behavior_name]:
                later.append(
                    _conflict_item(
                        task,
                        "Applied retained intent no longer matches current label.",
                        conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                        resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                    )
                )
            elif reviewed_bouts is not None:
                target = _resolve_retained_status_target(
                    task,
                    reviewed_bouts=reviewed_bouts,
                    automated_bouts=automated_bouts,
                )
                if target is None:
                    later.append(
                        _conflict_item(
                            task,
                            "Applied retained acceptance target is ambiguous.",
                            conflict_class=CONFLICT_RESOLVABLE_BY_DETAILED_OR_UNDO,
                            resolution_path=RESOLUTION_DETAILED_OR_UNDO,
                        )
                    )
    return later, len(later) == 0


# ---------------------------------------------------------------------------
# Event compilation
# ---------------------------------------------------------------------------


def _compile_reapproval_events(
    session: EditingSession,
    plan: _ReapprovalPlan,
    *,
    undo_group_id: str,
    seqs: Sequence[int],
    inventory_package_run_id: str,
) -> list[CorrectionEvent]:
    assert session.draft is not None
    events: list[CorrectionEvent] = []
    seq_iter = iter(int(s) for s in seqs)
    for task in plan.newly_remove:
        events.append(
            _build_removal_event(
                session,
                task,
                event_seq=next(seq_iter),
                undo_group_id=undo_group_id,
            )
        )
    for task in plan.restore:
        ownership = plan.ownership_by_task[task.task_id.encode()]
        events.append(
            _build_restoration_event(
                session,
                task,
                event_seq=next(seq_iter),
                undo_group_id=undo_group_id,
                prior_epoch_id=plan.prior_epoch.epoch_id,
                prior_removal_event_seq=int(ownership["removal_event_seq"]),
            )
        )
    for task in plan.need_accept:
        target_id, target_kind = plan.retained_targets[task.task_id.encode()]
        accept_payload = {
            "bulk_acceptance": True,
            "bulk_task_id": task.task_id.encode(),
            "behavior_name": task.behavior_name,
            "focal_id": int(task.focal_id),
            "partner_id": int(task.partner_id),
            "start_sample_idx": int(task.start_sample_idx),
            "end_sample_idx": int(task.end_sample_idx),
            "expected_label": task.behavior_name,
            "source_s8_bout_id": task.source_s8_bout_id,
            "package_bout_id": task.package_bout_id,
            "bulk_reapproval": True,
            "prior_approval_epoch_id": plan.prior_epoch.epoch_id,
        }
        event = session._make_event(  # noqa: SLF001
            OP_SET_BOUT_REVIEW_STATUS,
            target_bout_id=target_id,
            target_bout_id_kind=target_kind,
            status=STATUS_ACCEPTED,
            channel=CHANNEL_EXCLUSIVE,
            payload_json=json.dumps(accept_payload, sort_keys=True),
        )
        event.event_seq = next(seq_iter)
        event.undo_group_id = undo_group_id
        events.append(event)
    marker_seq = next(seq_iter)
    draft = session.draft
    payload = build_reapproval_marker_payload(
        epoch_id=plan.epoch_id,
        prior_epoch_id=plan.prior_epoch.epoch_id,
        behavior_name=plan.behavior_name,
        review_run_id=draft.review_run_id,
        parent_package_run_id=draft.parent_package_run_id,
        undo_group_id=undo_group_id,
        rejected_task_ids=[t.task_id.encode() for t in plan.rejected],
        retained_task_ids=[t.task_id.encode() for t in plan.retained],
        newly_removed_task_ids=[t.task_id.encode() for t in plan.newly_remove],
        restored_task_ids=[t.task_id.encode() for t in plan.restore],
        unchanged_rejected_task_ids=[
            t.task_id.encode() for t in plan.unchanged_rejected
        ],
        unchanged_retained_task_ids=[
            t.task_id.encode() for t in plan.unchanged_retained
        ],
        newly_accepted_task_ids=[t.task_id.encode() for t in plan.need_accept],
        carried_forward_evidence=plan.carried_forward_evidence,
        first_event_seq=int(seqs[0]),
        last_event_seq=int(marker_seq),
        inventory_package_run_id=inventory_package_run_id,
        residual_representation=BULK_APPROVAL_RESIDUAL_REPRESENTATION,
        restoration_representation=BULK_RESTORATION_REPRESENTATION,
    )
    marker = session._make_event(  # noqa: SLF001
        OP_BULK_LABEL_APPROVAL,
        payload_json=json.dumps(payload.to_dict(), sort_keys=True),
    )
    marker.event_seq = int(marker_seq)
    marker.undo_group_id = undo_group_id
    events.append(marker)
    for event in events:
        validate_event(event, n_dense=session.n_dense_samples, allow_reciprocal=False)
    return events


def _build_restoration_event(
    session: EditingSession,
    task: BulkTask,
    *,
    event_seq: int,
    undo_group_id: str,
    prior_epoch_id: str,
    prior_removal_event_seq: int,
) -> CorrectionEvent:
    payload = {
        "bulk_restoration": True,
        "bulk_task_id": task.task_id.encode(),
        "expected_label": LABEL_UNDEFINED_VALUE,
        "expected_undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
        "original_automated_label": task.behavior_name,
        "prior_approval_epoch_id": prior_epoch_id,
        "prior_removal_event_seq": int(prior_removal_event_seq),
        "label_reconstruction": LABEL_RECONSTRUCTION_MANUAL,
        "restoration_representation": dict(BULK_RESTORATION_REPRESENTATION),
    }
    event = session._make_event(  # noqa: SLF001
        OP_SET_EXCLUSIVE_LABEL,
        channel=CHANNEL_EXCLUSIVE,
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        label=task.behavior_name,
        payload_json=json.dumps(payload, sort_keys=True),
    )
    event.event_seq = int(event_seq)
    event.undo_group_id = undo_group_id
    return event


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _assert_common_authorization(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> None:
    session._require_editing_gate(require_draft=True)  # noqa: SLF001
    draft = session.draft
    assert draft is not None
    if not draft.lock.is_held or draft.lock.holder_id is None:
        raise BulkApprovalError(
            "Bulk reopen/reapprove requires a live held WriterLock."
        )
    on_disk = draft.lock.read()
    if on_disk is None or on_disk.holder_id != draft.lock.holder_id:
        raise BulkApprovalError(
            "Bulk reopen/reapprove requires live on-disk WriterLock ownership."
        )
    if store.authorized_holder_id != draft.lock.holder_id:
        raise BulkApprovalError(
            "BulkDecisionStore is not authorized by the current WriterLock acquisition."
        )
    if store.draft is not draft:
        raise BulkApprovalError(
            "BulkDecisionStore is not bound to the session working draft."
        )
    if inventory.package_run_id != store.inventory.package_run_id:
        raise BulkApprovalError(
            "Provided inventory package_run_id does not match the decision store."
        )
    store_task_ids = tuple(t.task_id.encode() for t in store.inventory.tasks)
    provided_task_ids = tuple(t.task_id.encode() for t in inventory.tasks)
    if store_task_ids != provided_task_ids:
        raise BulkApprovalError(
            "Provided inventory does not match the decision-store inventory."
        )
    if inventory.package_run_id != draft.parent_package_run_id:
        raise BulkApprovalError(
            "Inventory package_run_id does not match the draft parent package."
        )
    live_pins = pins_from_working_draft(draft)
    if store.pins != live_pins:
        raise BulkApprovalError(
            "Decision store digest pins are stale relative to the working draft."
        )
    _assert_live_parent_authorization(session, draft)
    if not is_bulk_reviewable_behavior(behavior_name, channel=CHANNEL_EXCLUSIVE):
        raise BulkApprovalError(
            f"Behavior {behavior_name!r} is not bulk-reviewable."
        )
    if not inventory.by_label(behavior_name):
        raise BulkApprovalError(
            f"Behavior {behavior_name!r} is not present in the complete inventory."
        )


def _undone_approval_epochs(
    events: Sequence[CorrectionEvent],
    *,
    cursor_event_seq: int,
    redo_high_water_seq: int,
    inventory: BulkTaskInventory,
    draft_pins: Any,
) -> dict[str, AuthoritativeApprovalEpoch]:
    """Map behavior -> highest undone (redo-branch) authoritative epoch."""

    if int(redo_high_water_seq) <= int(cursor_event_seq):
        return {}
    # Extract without cursor filter, then keep those beyond the active cursor.
    all_epochs = extract_authoritative_approval_epochs(
        events,
        inventory=inventory,
        draft_pins=draft_pins,
        cursor_event_seq=redo_high_water_seq,
        superseded_event_seqs=(),
    )
    out: dict[str, AuthoritativeApprovalEpoch] = {}
    for epoch in all_epochs:
        if int(epoch.first_event_seq) <= int(cursor_event_seq):
            continue
        if int(epoch.last_event_seq) > int(redo_high_water_seq):
            continue
        current = out.get(epoch.behavior_name)
        if current is None or int(epoch.marker_event_seq) < int(
            current.marker_event_seq
        ):
            # Prefer the epoch that would redo first (lowest seq beyond cursor).
            out[epoch.behavior_name] = epoch
    return out


def _conflict_item(
    task: BulkTask,
    reason: str,
    *,
    conflict_class: str,
    resolution_path: str,
    conflicting_event_seq: int | None = None,
    conflicting_event_op: str | None = None,
) -> BulkConflictItem:
    return BulkConflictItem(
        task_id=task.task_id.encode(),
        behavior_name=task.behavior_name,
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        reason=reason,
        conflict_class=conflict_class,
        resolution_path=resolution_path,
        conflicting_event_seq=conflicting_event_seq,
        conflicting_event_op=conflicting_event_op,
    )


def _intervals_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return int(a0) <= int(b1) and int(b0) <= int(a1)


def _payload(event: CorrectionEvent) -> dict[str, Any]:
    if not event.payload_json:
        return {}
    try:
        raw = json.loads(event.payload_json)
    except json.JSONDecodeError:
        return {}
    return raw if isinstance(raw, dict) else {}
