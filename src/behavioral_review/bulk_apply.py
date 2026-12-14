"""First-time whole-label bulk approval (Increment 1C).

Consumes the complete source-bound inventory and durable pending decisions,
validates first-approval conflicts, then commits scientific removals + retained
acceptances + an authoritative approval marker as one journal undo group.
Pending sidecar reconciliation runs only after the scientific commit boundary.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import pandas as pd  # type: ignore[import-untyped]

from behavioral_review.apply import (
    DEFAULT_REGENERATION_STRATEGY,
    RegenerationStrategy,
    replay_active_correction_chain,
)
from behavioral_review.bulk_decisions import (
    AuthoritativeApprovalEpoch,
    BulkDecisionStore,
    assert_candidate_approval_events_authoritative,
    build_proposed_approval_marker_payload,
    derive_scientific_approval,
    extract_authoritative_approval_epochs,
    pins_from_working_draft,
)
from behavioral_review.bulk_tasks import (
    BulkTask,
    BulkTaskInventory,
    build_bulk_task_inventory,
    is_bulk_reviewable_behavior,
)
from behavioral_review.contracts import (
    BOUT_ID_KIND_PACKAGE,
    BOUT_ID_KIND_SOURCE_S8,
    BULK_APPROVAL_RESIDUAL_REPRESENTATION,
    CHANNEL_EXCLUSIVE,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    STATUS_ACCEPTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    BulkApprovalError,
    BulkDecisionError,
    EditingError,
)
from behavioral_review.editing import EditingSession
from behavioral_review.eligibility import verify_parent_pins
from behavioral_review.events import CorrectionEvent, new_undo_group_id, validate_event
from behavioral_review.journal import EventJournal


@dataclass(frozen=True, slots=True)
class BulkApprovalConflict:
    """One first-approval conflict that blocks the entire label."""

    task_id: str
    behavior_name: str
    focal_id: int
    partner_id: int
    start_sample_idx: int
    end_sample_idx: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "behavior_name": self.behavior_name,
            "focal_id": int(self.focal_id),
            "partner_id": int(self.partner_id),
            "start_sample_idx": int(self.start_sample_idx),
            "end_sample_idx": int(self.end_sample_idx),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BulkLabelApprovalResult:
    """Structured outcome for one whole-label Approve / Reapprove attempt."""

    ok: bool
    behavior_name: str
    epoch_id: str | None
    n_tasks: int
    n_rejected: int
    n_retained: int
    affected_samples_by_direction: Mapping[str, int]
    undo_group_id: str | None
    first_event_seq: int | None
    last_event_seq: int | None
    scientifically_committed: bool
    sidecar_reconciled: bool
    sidecar_error: str | None
    conflicts: tuple[BulkApprovalConflict, ...]
    validation_error: str | None
    timing_ms: Mapping[str, float]
    regeneration_count_estimate: int
    committed_event_ops: tuple[str, ...] = ()
    operation_kind: str = "first_approval"
    prior_epoch_id: str | None = None
    restored_task_ids: tuple[str, ...] = ()
    newly_removed_task_ids: tuple[str, ...] = ()
    regeneration_count_measured: int = 0
    regeneration_strategy: str = DEFAULT_REGENERATION_STRATEGY

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "behavior_name": self.behavior_name,
            "epoch_id": self.epoch_id,
            "n_tasks": int(self.n_tasks),
            "n_rejected": int(self.n_rejected),
            "n_retained": int(self.n_retained),
            "affected_samples_by_direction": dict(self.affected_samples_by_direction),
            "undo_group_id": self.undo_group_id,
            "first_event_seq": self.first_event_seq,
            "last_event_seq": self.last_event_seq,
            "scientifically_committed": self.scientifically_committed,
            "sidecar_reconciled": self.sidecar_reconciled,
            "sidecar_error": self.sidecar_error,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "validation_error": self.validation_error,
            "timing_ms": dict(self.timing_ms),
            "regeneration_count_estimate": int(self.regeneration_count_estimate),
            "committed_event_ops": list(self.committed_event_ops),
            "operation_kind": self.operation_kind,
            "prior_epoch_id": self.prior_epoch_id,
            "restored_task_ids": list(self.restored_task_ids),
            "newly_removed_task_ids": list(self.newly_removed_task_ids),
            "regeneration_count_measured": int(self.regeneration_count_measured),
            "regeneration_strategy": self.regeneration_strategy,
        }


@dataclass
class _ApprovalPlan:
    behavior_name: str
    label_tasks: tuple[BulkTask, ...]
    rejected: tuple[BulkTask, ...]
    retained: tuple[BulkTask, ...]
    epoch_id: str
    expected_cursor_event_seq: int
    expected_redo_high_water_seq: int
    conflicts: list[BulkApprovalConflict] = field(default_factory=list)
    retained_targets: dict[str, tuple[str, str]] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    regeneration_count_estimate: int = 0
    regeneration_count_measured: int = 0
    regeneration_strategy: str = DEFAULT_REGENERATION_STRATEGY


def approve_bulk_label(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> BulkLabelApprovalResult:
    """Approve one reviewable label across the complete inventory (both focals).

    Approval scope is always the complete label inventory bound to ``inventory``,
    never a GUI-filtered subset. Pending decisions remain intact on any
    pre-commit failure. After a successful journal commit, sidecar cache
    reconciliation is best-effort and cannot erase committed science.
    """

    label = str(behavior_name)
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        plan = _validate_and_plan(session, store, inventory, behavior_name=label)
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
            conflicts=tuple(plan.conflicts),
            validation_error=(
                f"Whole-label approval blocked by {len(plan.conflicts)} conflict(s)."
            ),
            timing_ms=dict(plan.timing_ms),
            regeneration_count_estimate=0,
        )

    t_compile = time.perf_counter()
    group_id = new_undo_group_id()
    draft = session.draft
    assert draft is not None
    # Bind the prepared operation to the journal high-water observed at compile.
    plan.expected_cursor_event_seq = int(draft.journal.cursor.cursor_event_seq)
    plan.expected_redo_high_water_seq = int(draft.journal.cursor.redo_high_water_seq)
    n_events = len(plan.rejected) + len(plan.retained) + 1
    seqs = draft.journal.allocate_seq_block(n_events)
    first_seq = int(seqs[0])
    last_seq = int(seqs[-1])
    events = _compile_approval_events(
        session,
        plan,
        undo_group_id=group_id,
        seqs=seqs,
        inventory_package_run_id=inventory.package_run_id,
    )
    plan.timing_ms["compile_ms"] = (time.perf_counter() - t_compile) * 1000.0
    plan.regeneration_count_estimate = len(plan.rejected)
    plan.regeneration_strategy = _session_regeneration_strategy(session)

    try:
        assert_candidate_approval_events_authoritative(
            active_events=draft.journal.active_events(),
            candidate_events=events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            expected_epoch_id=plan.epoch_id,
        )
    except BulkDecisionError as exc:
        return _failure_result(
            behavior_name=label,
            n_tasks=len(plan.label_tasks),
            n_rejected=len(plan.rejected),
            n_retained=len(plan.retained),
            validation_error=(
                "Candidate approval group failed semantic authority "
                f"validation before scientific commit: {exc}"
            ),
            timing_ms=plan.timing_ms,
            regeneration_count_estimate=plan.regeneration_count_estimate,
            regeneration_strategy=plan.regeneration_strategy,
        )

    t_proj = time.perf_counter()
    try:
        preview_regens = _dry_run_projection(session, events)
    except Exception as exc:  # noqa: BLE001 - fail closed before commit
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
    # Re-check live parent authorization after potentially expensive preview work.
    try:
        _assert_live_parent_authorization(session, draft)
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
                affected_samples_by_direction=_affected_samples(plan.rejected),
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
        store.apply_approval_cache_reconciliation(
            authoritative_epochs=epochs,
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
            persist=True,
        )
        sidecar_ok = True
    except Exception as exc:  # noqa: BLE001 - journal remains authoritative
        sidecar_error = f"Sidecar reconciliation failed after scientific commit: {exc}"
    plan.timing_ms["sidecar_reconcile_ms"] = (time.perf_counter() - t_side) * 1000.0

    return BulkLabelApprovalResult(
        ok=True,
        behavior_name=label,
        epoch_id=plan.epoch_id,
        n_tasks=len(plan.label_tasks),
        n_rejected=len(plan.rejected),
        n_retained=len(plan.retained),
        affected_samples_by_direction=_affected_samples(plan.rejected),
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
        regeneration_count_measured=measured_total,
        regeneration_strategy=plan.regeneration_strategy,
    )


def journal_authoritative_epochs_for_session(
    session: EditingSession,
    inventory: BulkTaskInventory | None = None,
) -> tuple[AuthoritativeApprovalEpoch, ...]:
    """Extract semantically authoritative approval epochs from the open draft."""

    if session.draft is None:
        return ()
    resolved = inventory
    if resolved is None:
        resolved = build_bulk_task_inventory(
            session.inspection.source.behavior_bouts,
            package_run_id=session.draft.parent_package_run_id,
            package_dir=str(session.inspection.source.package_dir),
        )
    return extract_authoritative_approval_epochs(
        session.draft.journal.events,
        inventory=resolved,
        draft_pins=pins_from_working_draft(session.draft),
        cursor_event_seq=session.draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=session.draft.journal.cursor.superseded_event_seqs,
    )


def active_scientific_approval_for_label(
    session: EditingSession,
    *,
    behavior_name: str,
    inventory: BulkTaskInventory | None = None,
) -> AuthoritativeApprovalEpoch | None:
    """Return the active journal-derived approval for a label, if any."""

    if session.draft is None:
        return None
    epochs = journal_authoritative_epochs_for_session(session, inventory=inventory)
    return derive_scientific_approval(
        behavior_name=behavior_name,
        authoritative_epochs=epochs,
        cursor_event_seq=session.draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=session.draft.journal.cursor.superseded_event_seqs,
    )


def _validate_and_plan(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: BulkTaskInventory,
    *,
    behavior_name: str,
) -> _ApprovalPlan:
    session._require_editing_gate(require_draft=True)  # noqa: SLF001
    draft = session.draft
    assert draft is not None
    assert session.reviewer_id is not None

    if not draft.lock.is_held or draft.lock.holder_id is None:
        raise BulkApprovalError(
            "Bulk approval requires a live held WriterLock on the working draft."
        )  # EditingSession gate may raise first; keep explicit domain error.
    on_disk = draft.lock.read()
    if on_disk is None or on_disk.holder_id != draft.lock.holder_id:
        raise BulkApprovalError(
            "Bulk approval requires live on-disk ownership of the draft WriterLock."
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
    if store.pins.parent_package_run_id != draft.parent_package_run_id:
        raise BulkApprovalError(
            "Decision store parent package does not match the working draft."
        )
    if store.pins.review_run_id != draft.review_run_id:
        raise BulkApprovalError(
            "Decision store review_run_id does not match the working draft."
        )
    live_pins = pins_from_working_draft(draft)
    if store.pins != live_pins:
        raise BulkApprovalError(
            "Decision store digest pins are stale relative to the working draft."
        )
    _assert_live_parent_authorization(session, draft)
    if not is_bulk_reviewable_behavior(behavior_name, channel=CHANNEL_EXCLUSIVE):
        raise BulkApprovalError(
            f"Behavior {behavior_name!r} is not bulk-reviewable "
            "(Contact/SBS/undefined excluded)."
        )

    label_tasks = inventory.by_label(behavior_name)
    if not label_tasks:
        raise BulkApprovalError(
            f"Behavior {behavior_name!r} is not present in the complete inventory."
        )
    encoded = [t.task_id.encode() for t in label_tasks]
    if len(encoded) != len(set(encoded)):
        raise BulkApprovalError(
            f"Duplicate or ambiguous task identity in inventory for {behavior_name!r}."
        )

    marked_ids = store.marked_task_ids(behavior_name)
    label_id_set = set(encoded)
    foreign = [tid for tid in marked_ids if tid not in label_id_set]
    if foreign:
        raise BulkApprovalError(
            "Rejected task ids are not within the complete label inventory: "
            f"{foreign!r}."
        )
    if len(marked_ids) != len(set(marked_ids)):
        raise BulkApprovalError("Duplicate rejected task ids in decision store.")

    existing = active_scientific_approval_for_label(
        session, behavior_name=behavior_name
    )
    if existing is not None:
        raise BulkApprovalError(
            "Label already has an active applied bulk approval; "
            "scientific reopen/reapprove is Increment 1D scope "
            f"(epoch_id={existing.epoch_id!r})."
        )

    rejected = tuple(store.marked_tasks(behavior_name))
    retained = tuple(store.retained_candidates(behavior_name))
    if len(rejected) + len(retained) != len(label_tasks):
        raise BulkApprovalError(
            "Retained/rejected partition does not cover the complete label inventory."
        )

    if session.working_states is None:
        session._rebuild_working_projection()  # noqa: SLF001
    assert session.working_states is not None
    working = session.working_states
    active = draft.journal.active_events()

    plan = _ApprovalPlan(
        behavior_name=behavior_name,
        label_tasks=label_tasks,
        rejected=rejected,
        retained=retained,
        epoch_id=f"bulk_epoch_{uuid4().hex}",
        expected_cursor_event_seq=int(draft.journal.cursor.cursor_event_seq),
        expected_redo_high_water_seq=int(draft.journal.cursor.redo_high_water_seq),
    )

    # First-approval conflict scan (fail closed; whole label).
    for task in label_tasks:
        plan.conflicts.extend(
            _scan_task_conflicts(
                task,
                working_states=working,
                active_events=active,
                is_rejected=task.task_id.encode() in set(marked_ids),
            )
        )

    # Resolve retained status targets against post-removal projection preview.
    if not plan.conflicts:
        if session.baseline_states is None:
            session._load_baseline_states()  # noqa: SLF001
        assert session.baseline_states is not None
        if rejected:
            removal_events = [
                _build_removal_event(
                    session,
                    task,
                    event_seq=10_000 + index,
                    undo_group_id="preview",
                )
                for index, task in enumerate(rejected)
            ]
            try:
                _post_states, reviewed, _changed, _n = replay_active_correction_chain(
                    session.baseline_states,
                    [*active, *removal_events],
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
                    "Unable to preview post-removal projection for retained "
                    f"targets: {exc}"
                ) from exc
        else:
            reviewed = session.reviewed_bouts
            if reviewed is None:
                session._rebuild_working_projection()  # noqa: SLF001
                reviewed = session.reviewed_bouts
        assert reviewed is not None
        for task in retained:
            target = _resolve_retained_status_target(
                task,
                reviewed_bouts=reviewed,
                automated_bouts=session.inspection.source.behavior_bouts,
            )
            if target is None:
                plan.conflicts.append(
                    _conflict(
                        task,
                        "Ambiguous or missing retained status target after removals.",
                    )
                )
            else:
                plan.retained_targets[task.task_id.encode()] = target

    return plan


def _scan_task_conflicts(
    task: BulkTask,
    *,
    working_states: pd.DataFrame,
    active_events: Sequence[CorrectionEvent],
    is_rejected: bool,
) -> list[BulkApprovalConflict]:
    conflicts: list[BulkApprovalConflict] = []
    mask = _direction_interval_mask(
        working_states,
        focal_id=task.focal_id,
        partner_id=task.partner_id,
        start=task.start_sample_idx,
        end=task.end_sample_idx,
    )
    expected_rows = int(task.end_sample_idx) - int(task.start_sample_idx) + 1
    if int(mask.sum()) != expected_rows:
        conflicts.append(
            _conflict(
                task,
                "Intended exclusive cells are missing or ambiguous in the working "
                f"projection (expected {expected_rows} rows, found {int(mask.sum())}).",
            )
        )
        return conflicts
    labels = sorted({str(x) for x in working_states.loc[mask, "behavior_label"].tolist()})
    if labels != [task.behavior_name]:
        conflicts.append(
            _conflict(
                task,
                "Expected automated exclusive label no longer matches current cells "
                f"(expected {task.behavior_name!r}, found {labels!r}).",
            )
        )
    overlapping = _overlapping_exclusive_edits(active_events, task)
    if overlapping:
        conflicts.append(
            _conflict(
                task,
                "Conflicting prior exclusive edit overlaps the task interval "
                f"(event_seq={overlapping.event_seq}, label={overlapping.label!r}).",
            )
        )
    if is_rejected and overlapping is None:
        # rejected path requires expected_label match; already checked above.
        pass
    return conflicts


def _overlapping_exclusive_edits(
    active_events: Sequence[CorrectionEvent],
    task: BulkTask,
) -> CorrectionEvent | None:
    for event in active_events:
        if event.op != OP_SET_EXCLUSIVE_LABEL:
            continue
        if event.focal_id is None or event.partner_id is None:
            continue
        if int(event.focal_id) != int(task.focal_id):
            continue
        if int(event.partner_id) != int(task.partner_id):
            continue
        if event.start_sample_idx is None or event.end_sample_idx is None:
            continue
        if _intervals_overlap(
            int(event.start_sample_idx),
            int(event.end_sample_idx),
            int(task.start_sample_idx),
            int(task.end_sample_idx),
        ):
            return event
    return None


def _resolve_retained_status_target(
    task: BulkTask,
    *,
    reviewed_bouts: pd.DataFrame,
    automated_bouts: pd.DataFrame | None,
) -> tuple[str, str] | None:
    """Prefer stable source_s8_bout_id when unambiguous."""

    if task.source_s8_bout_id:
        source_id = str(task.source_s8_bout_id)
        auto_hits = 0
        if (
            automated_bouts is not None
            and not automated_bouts.empty
            and "source_s8_bout_id" in automated_bouts.columns
        ):
            auto_hits = int(
                (automated_bouts["source_s8_bout_id"].astype(str) == source_id).sum()
            )
        if auto_hits > 1:
            return None
        # Geometry still supports acceptance when reviewed lineage matches.
        if not reviewed_bouts.empty and "source_s8_bout_id" in reviewed_bouts.columns:
            rev = reviewed_bouts[
                reviewed_bouts["source_s8_bout_id"].astype(str) == source_id
            ]
            if len(rev) > 1:
                return None
            if len(rev) == 1:
                row = rev.iloc[0]
                if str(row.get("behavior_name")) != task.behavior_name:
                    return None
                if int(row["start_sample_idx"]) != int(task.start_sample_idx):
                    return None
                if int(row["end_sample_idx"]) != int(task.end_sample_idx):
                    return None
                if int(row["focal_id"]) != int(task.focal_id):
                    return None
                if int(row["partner_id"]) != int(task.partner_id):
                    return None
            elif len(rev) == 0:
                # Lineage gap: require automated geometry still present.
                if auto_hits != 1:
                    return None
        return source_id, BOUT_ID_KIND_SOURCE_S8

    package_id = str(task.package_bout_id)
    if not package_id:
        return None
    if automated_bouts is not None and not automated_bouts.empty:
        hits = automated_bouts[automated_bouts["bout_id"].astype(str) == package_id]
        if len(hits) != 1:
            return None
    return package_id, BOUT_ID_KIND_PACKAGE


def _compile_approval_events(
    session: EditingSession,
    plan: _ApprovalPlan,
    *,
    undo_group_id: str,
    seqs: Sequence[int],
    inventory_package_run_id: str,
) -> list[CorrectionEvent]:
    assert session.draft is not None
    events: list[CorrectionEvent] = []
    seq_iter = iter(int(s) for s in seqs)
    for task in plan.rejected:
        events.append(
            _build_removal_event(
                session,
                task,
                event_seq=next(seq_iter),
                undo_group_id=undo_group_id,
            )
        )
    for task in plan.retained:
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
        }
        events.append(
            session._make_event(  # noqa: SLF001
                OP_SET_BOUT_REVIEW_STATUS,
                target_bout_id=target_id,
                target_bout_id_kind=target_kind,
                status=STATUS_ACCEPTED,
                channel=CHANNEL_EXCLUSIVE,
                payload_json=json.dumps(accept_payload, sort_keys=True),
            )
        )
        events[-1].event_seq = next(seq_iter)
        events[-1].undo_group_id = undo_group_id
    marker_seq = next(seq_iter)
    draft = session.draft
    payload = build_proposed_approval_marker_payload(
        epoch_id=plan.epoch_id,
        behavior_name=plan.behavior_name,
        review_run_id=draft.review_run_id,
        parent_package_run_id=draft.parent_package_run_id,
        undo_group_id=undo_group_id,
        rejected_task_ids=[t.task_id.encode() for t in plan.rejected],
        retained_task_ids=[t.task_id.encode() for t in plan.retained],
        first_event_seq=int(seqs[0]),
        last_event_seq=int(marker_seq),
        inventory_package_run_id=inventory_package_run_id,
        residual_representation=BULK_APPROVAL_RESIDUAL_REPRESENTATION,
    )
    marker = session._make_event(  # noqa: SLF001
        OP_BULK_LABEL_APPROVAL,
        payload_json=json.dumps(payload.to_dict(), sort_keys=True),
    )
    marker.event_seq = int(marker_seq)
    marker.undo_group_id = undo_group_id
    events.append(marker)
    return events


def _build_removal_event(
    session: EditingSession,
    task: BulkTask,
    *,
    event_seq: int,
    undo_group_id: str,
) -> CorrectionEvent:
    payload = {
        "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
        "expected_label": task.behavior_name,
        "bulk_removal": True,
        "bulk_task_id": task.task_id.encode(),
        "residual_representation": dict(BULK_APPROVAL_RESIDUAL_REPRESENTATION),
    }
    event = session._make_event(  # noqa: SLF001
        OP_SET_EXCLUSIVE_LABEL,
        channel=CHANNEL_EXCLUSIVE,
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(payload, sort_keys=True),
    )
    event.event_seq = int(event_seq)
    event.undo_group_id = undo_group_id
    return event


def _session_regeneration_strategy(session: EditingSession) -> RegenerationStrategy:
    strategy = getattr(
        session, "projection_regeneration_strategy", DEFAULT_REGENERATION_STRATEGY
    )
    if strategy not in (
        "sequential",
        "batch_bulk_framewise",
    ):
        return DEFAULT_REGENERATION_STRATEGY
    return strategy


def _dry_run_projection(
    session: EditingSession,
    events: Sequence[CorrectionEvent],
) -> int:
    """Validate + preview replay without advancing the durable cursor.

    Returns the measured ``regenerate_reviewed_bouts`` invocation count for this
    preview replay (inclusive of nested regenerations inside the chain).
    """

    assert session.draft is not None
    if session.baseline_states is None:
        session._load_baseline_states()  # noqa: SLF001
    assert session.baseline_states is not None
    for event in events:
        validate_event(event, n_dense=session.n_dense_samples, allow_reciprocal=False)
    active = list(session.draft.journal.active_events()) + list(events)
    regeneration_count = 0

    def _count() -> None:
        nonlocal regeneration_count
        regeneration_count += 1

    replay_active_correction_chain(
        session.baseline_states,
        active,
        review_run_id=session.draft.review_run_id,
        parent_package_run_id=session.package_run_id,
        source_s8_run_id=session.inspection.source.source_s8.run_id,
        source_s7_run_id=session.inspection.source.source_s7_run_id,
        source_s6_run_id=session.inspection.source.source_s6_run_id,
        automated_bouts=session.inspection.source.behavior_bouts,
        sync_index=session.inspection.source.sync_index,
        regeneration_strategy=_session_regeneration_strategy(session),
        on_regeneration=_count,
    )
    return int(regeneration_count)


def _direction_interval_mask(
    states: pd.DataFrame,
    *,
    focal_id: int,
    partner_id: int,
    start: int,
    end: int,
) -> pd.Series:
    return (
        (states["dense_frame_idx"] >= int(start))
        & (states["dense_frame_idx"] <= int(end))
        & (states["focal_id"] == int(focal_id))
        & (states["partner_id"] == int(partner_id))
    )


def _intervals_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return int(a0) <= int(b1) and int(b0) <= int(a1)


def _conflict(task: BulkTask, reason: str) -> BulkApprovalConflict:
    return BulkApprovalConflict(
        task_id=task.task_id.encode(),
        behavior_name=task.behavior_name,
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        reason=reason,
    )


def _affected_samples(rejected: Sequence[BulkTask]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in rejected:
        key = f"{int(task.focal_id)}->{int(task.partner_id)}"
        n = int(task.end_sample_idx) - int(task.start_sample_idx) + 1
        counts[key] = counts.get(key, 0) + n
    return counts


def _group_present(events: Sequence[CorrectionEvent], undo_group_id: str) -> bool:
    return any(e.undo_group_id == undo_group_id for e in events)


def _assert_live_parent_authorization(
    session: EditingSession,
    draft: Any,
) -> None:
    """Fail closed on live parent eligibility / pin mismatches (no text filters)."""

    source = session.inspection.source
    if not source.currently_eligible:
        raise BulkApprovalError(
            "Parent S9 source is not currently eligible for bulk approval."
        )
    pin_report = verify_parent_pins(draft, source)
    mismatches = list(pin_report.get("mismatches") or [])
    if pin_report.get("parent_currently_eligible") is not True:
        # Fail closed on False or indeterminate eligibility evidence.
        mismatches.append(
            "Parent S9 parent_currently_eligible is False or indeterminate."
        )
    if mismatches:
        raise BulkApprovalError(
            "Source/parent digest pins are stale, mismatched, or currently "
            f"ineligible: {mismatches!r}."
        )
    if pin_report.get("pins_match") is not True:
        raise BulkApprovalError(
            "Source/parent pin report is indeterminate; refusing bulk approval."
        )


def _scientific_commit_outcome(
    journal: EventJournal,
    *,
    undo_group_id: str,
    last_event_seq: int,
) -> str:
    """Classify durable scientific commit as committed / failed / uncertain.

    The durable on-disk cursor (not an optimistic in-memory cursor) is the
    scientific commit boundary. When disk evidence cannot be read reliably,
    fail closed as ``uncertain``.
    """

    try:
        disk_cursor = _read_durable_cursor(journal)
    except Exception:  # noqa: BLE001 - fail closed on indeterminate durable state
        return "uncertain"
    if disk_cursor is None:
        mem_advanced = int(journal.cursor.cursor_event_seq) >= int(last_event_seq)
        if mem_advanced and _group_present(journal.events, undo_group_id):
            return "uncertain"
        return "failed"
    disk_seq = int(disk_cursor.cursor_event_seq)
    disk_high = int(disk_cursor.redo_high_water_seq)
    if disk_seq >= int(last_event_seq) and disk_high >= int(last_event_seq):
        if _group_present(journal.active_events(), undo_group_id) or _group_present(
            journal.events, undo_group_id
        ):
            return "committed"
        return "uncertain"
    return "failed"


def _read_durable_cursor(journal: EventJournal) -> Any | None:
    from behavioral_review.journal import JournalCursor

    path = journal.cursor_path
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise BulkApprovalError("Durable journal cursor is not an object.")
    return JournalCursor.from_dict(raw)


def _failure_result(
    *,
    behavior_name: str,
    n_tasks: int,
    n_rejected: int,
    n_retained: int,
    validation_error: str,
    timing_ms: Mapping[str, float],
    regeneration_count_estimate: int = 0,
    regeneration_count_measured: int = 0,
    regeneration_strategy: str = DEFAULT_REGENERATION_STRATEGY,
    conflicts: Sequence[BulkApprovalConflict] = (),
) -> BulkLabelApprovalResult:
    return BulkLabelApprovalResult(
        ok=False,
        behavior_name=behavior_name,
        epoch_id=None,
        n_tasks=n_tasks,
        n_rejected=n_rejected,
        n_retained=n_retained,
        affected_samples_by_direction={},
        undo_group_id=None,
        first_event_seq=None,
        last_event_seq=None,
        scientifically_committed=False,
        sidecar_reconciled=False,
        sidecar_error=None,
        conflicts=tuple(conflicts),
        validation_error=validation_error,
        timing_ms=dict(timing_ms),
        regeneration_count_estimate=regeneration_count_estimate,
        regeneration_count_measured=regeneration_count_measured,
        regeneration_strategy=regeneration_strategy,
    )
