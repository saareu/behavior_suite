"""Qt-free Bulk Review presentation-state helpers (Sprint 3).

Derives UI presentation state (per-card display kind, label aggregates, enabled
commands, presentation filters) from accepted Core APIs: the immutable
``BulkTaskInventory``, the pending-decision ``BulkDecisionStore`` sidecar, and
the journal-derived ``BulkLabelReviewState`` (applied approval / current
validity / pending reopened staging).

This module is a *projection only*. It never invents scientific statuses, never
mutates the correction journal, pending decisions, source artifacts, or any
schema, and never claims scientific acceptance for merely-unreviewed bouts. All
scientific authority stays in ``bulk_apply`` / ``bulk_reopen`` / ``bulk_decisions``.
No Qt dependency.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from behavioral_review.bulk_decisions import (
    AuthoritativeApprovalEpoch,
    BulkDecisionStore,
)
from behavioral_review.bulk_gallery import (
    BulkGalleryCardBinding,
    display_label_for_behavior,
)
from behavioral_review.bulk_reopen import (
    BulkApprovalValidityResult,
    BulkLabelReviewState,
    BulkPendingReopenState,
)
from behavioral_review.bulk_tasks import BulkTask, BulkTaskInventory
from behavioral_review.contracts import (
    BULK_APPROVAL_STATE_PENDING,
    BULK_CARD_PRESENTATION_APPLIED_ACCEPTED,
    BULK_CARD_PRESENTATION_APPLIED_REMOVED,
    BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE,
    BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
    BULK_CARD_PRESENTATION_PENDING_RESTORATION,
    BULK_CARD_PRESENTATION_READ_ONLY,
    BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED,
    BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED,
    BULK_CARD_PRESENTATION_RETAINED_CANDIDATE,
    BULK_CARD_PRESENTATION_VALIDITY_CONFLICT,
    BULK_PRESENTATION_FILTER_ALL,
    BULK_PRESENTATION_FILTER_CONFLICTING,
    BULK_PRESENTATION_FILTER_MARKED,
    BULK_PRESENTATION_FILTER_RETAINED,
    BULK_PRESENTATION_FILTERS,
    BULK_STAGING_MODE_INITIAL,
    BULK_STAGING_MODE_REOPENED,
    InspectionError,
)

# Whole-label approval workflow command projected for the current label state.
BULK_APPROVAL_COMMAND_APPROVE = "approve"
BULK_APPROVAL_COMMAND_REOPEN = "reopen"
BULK_APPROVAL_COMMAND_REAPPROVE = "reapprove"
BULK_APPROVAL_COMMAND_NONE = "none"
BULK_APPROVAL_COMMANDS = frozenset(
    {
        BULK_APPROVAL_COMMAND_APPROVE,
        BULK_APPROVAL_COMMAND_REOPEN,
        BULK_APPROVAL_COMMAND_REAPPROVE,
        BULK_APPROVAL_COMMAND_NONE,
    }
)

# Card kinds that read as "retained-looking" vs "marked-looking" for filtering.
_RETAINED_LOOKING_KINDS = frozenset(
    {
        BULK_CARD_PRESENTATION_RETAINED_CANDIDATE,
        BULK_CARD_PRESENTATION_APPLIED_ACCEPTED,
        BULK_CARD_PRESENTATION_PENDING_RESTORATION,
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED,
    }
)
_MARKED_LOOKING_KINDS = frozenset(
    {
        BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE,
        BULK_CARD_PRESENTATION_APPLIED_REMOVED,
        BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED,
    }
)


# ---------------------------------------------------------------------------
# Presentation-state contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BulkCardPresentationState:
    """Derived display state for one bulk-review card (one immutable task)."""

    task_id_encoded: str
    presentation_kind: str
    marked_pending: bool
    historically_removed: bool
    historically_accepted: bool
    pending_restoration: bool
    pending_new_removal: bool
    validity_conflict: bool
    conflict_reason: str | None
    editing_enabled: bool
    checkbox_checked: bool
    checkbox_enabled: bool
    summary_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id_encoded": self.task_id_encoded,
            "presentation_kind": self.presentation_kind,
            "marked_pending": self.marked_pending,
            "historically_removed": self.historically_removed,
            "historically_accepted": self.historically_accepted,
            "pending_restoration": self.pending_restoration,
            "pending_new_removal": self.pending_new_removal,
            "validity_conflict": self.validity_conflict,
            "conflict_reason": self.conflict_reason,
            "editing_enabled": self.editing_enabled,
            "checkbox_checked": self.checkbox_checked,
            "checkbox_enabled": self.checkbox_enabled,
            "summary_text": self.summary_text,
        }


@dataclass(frozen=True, slots=True)
class BulkLabelAggregateCounts:
    """Whole-label tallies computed over the COMPLETE inventory, not a view."""

    label_task_count: int
    visible_task_count: int
    pending_rejected_count: int
    retained_candidate_count: int
    applied_removed_count: int
    applied_accepted_count: int
    pending_restoration_count: int
    pending_new_removal_count: int
    conflict_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_task_count": int(self.label_task_count),
            "visible_task_count": int(self.visible_task_count),
            "pending_rejected_count": int(self.pending_rejected_count),
            "retained_candidate_count": int(self.retained_candidate_count),
            "applied_removed_count": int(self.applied_removed_count),
            "applied_accepted_count": int(self.applied_accepted_count),
            "pending_restoration_count": int(self.pending_restoration_count),
            "pending_new_removal_count": int(self.pending_new_removal_count),
            "conflict_count": int(self.conflict_count),
        }


@dataclass(frozen=True, slots=True)
class BulkLabelPresentationState:
    """Projected presentation state for one reviewable label."""

    behavior_name: str
    editing_available: bool
    editing_unavailable_reason: str | None
    historically_applied: bool
    applied_epoch_id: str | None
    current_validity_ok: bool
    pending_reopened: bool
    staging_mode: str
    reconciliation_actions: tuple[Mapping[str, Any], ...]
    aggregates: BulkLabelAggregateCounts
    card_states: dict[str, BulkCardPresentationState]
    conflicts: tuple[Mapping[str, Any], ...]
    review_state: BulkLabelReviewState | None
    approval_command: str
    approval_command_enabled: bool
    approval_command_reason: str | None

    def card_for_task(self, task_id_encoded: str) -> BulkCardPresentationState:
        state = self.card_states.get(str(task_id_encoded))
        if state is None:
            raise InspectionError(
                f"No presentation card for task_id={task_id_encoded!r}."
            )
        return state

    def to_dict(self) -> dict[str, Any]:
        return {
            "behavior_name": self.behavior_name,
            "editing_available": self.editing_available,
            "editing_unavailable_reason": self.editing_unavailable_reason,
            "historically_applied": self.historically_applied,
            "applied_epoch_id": self.applied_epoch_id,
            "current_validity_ok": self.current_validity_ok,
            "pending_reopened": self.pending_reopened,
            "staging_mode": self.staging_mode,
            "reconciliation_actions": [dict(a) for a in self.reconciliation_actions],
            "aggregates": self.aggregates.to_dict(),
            "card_states": {
                tid: card.to_dict() for tid, card in self.card_states.items()
            },
            "conflicts": [dict(c) for c in self.conflicts],
            "approval_command": self.approval_command,
            "approval_command_enabled": self.approval_command_enabled,
            "approval_command_reason": self.approval_command_reason,
        }


# ---------------------------------------------------------------------------
# Build the per-label presentation state
# ---------------------------------------------------------------------------


def build_bulk_label_presentation_state(
    *,
    inventory: BulkTaskInventory,
    behavior_name: str,
    store: BulkDecisionStore | None,
    review_state: BulkLabelReviewState | None,
    editing_available: bool,
    editing_unavailable_reason: str | None = None,
    reconciliation_label_report: Mapping[str, Any] | None = None,
) -> BulkLabelPresentationState:
    """Derive display state for one label from accepted Core inputs.

    ``review_state`` carries journal-derived authority (applied approval epoch,
    current validity, pending reopened staging). ``store`` carries the pending
    sidecar marks. This helper never establishes scientific authority: an
    unmarked bout is a *retained candidate*, never a claimed acceptance. All
    aggregates are computed over the complete label inventory (``inventory``),
    independent of any GUI-visible/filtered subset.
    """

    if inventory is None:
        raise InspectionError("BulkTaskInventory is required for presentation state.")
    label = str(behavior_name)
    label_tasks = inventory.by_label(label)

    validity: BulkApprovalValidityResult | None = (
        review_state.current_validity if review_state is not None else None
    )
    applied: AuthoritativeApprovalEpoch | None = (
        review_state.applied_approval if review_state is not None else None
    )
    pending_reopened_state: BulkPendingReopenState | None = (
        review_state.pending_reopened if review_state is not None else None
    )
    historically_applied = (
        bool(validity.historically_applied)
        if validity is not None
        else applied is not None
    )
    applied_epoch_id = (
        validity.applied_epoch_id
        if validity is not None
        else (applied.epoch_id if applied is not None else None)
    )
    pending_reopened_flag = pending_reopened_state is not None

    applied_rejected = (
        set(applied.rejected_task_ids) if applied is not None else set()
    )
    applied_retained = (
        set(applied.retained_task_ids) if applied is not None else set()
    )

    # Currently-marked (uncommitted) rejection intent. Prefer reopened staging
    # intent (authoritative for a reopen context), else the live sidecar marks.
    store_marked_ids = (
        set(store.marked_task_ids(label)) if store is not None else set()
    )
    if pending_reopened_state is not None:
        marked_ids = set(pending_reopened_state.rejected_task_ids)
    else:
        marked_ids = set(store_marked_ids)

    conflict_reason_by_task, conflict_dicts = _conflicts_by_task(validity)

    store_writable = bool(store is not None and store.writable)
    editing_enabled = bool(editing_available and store_writable)
    checkbox_enabled = editing_enabled

    card_states: dict[str, BulkCardPresentationState] = {}
    for task in label_tasks:
        tid = task.task_id.encode()
        historically_removed = tid in applied_rejected
        historically_accepted = tid in applied_retained
        currently_marked = tid in marked_ids
        conflict_reason = conflict_reason_by_task.get(tid)
        validity_conflict = conflict_reason is not None
        pending_restoration = False
        pending_new_removal = False

        if historically_applied and applied is not None and not pending_reopened_flag:
            # Applied approval epoch, not currently reopened for editing.
            if historically_removed:
                kind = BULK_CARD_PRESENTATION_APPLIED_REMOVED
            elif historically_accepted:
                kind = BULK_CARD_PRESENTATION_APPLIED_ACCEPTED
            else:
                # Defensive: a complete epoch partitions the whole inventory.
                kind = BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
            marked_pending = False
            if validity_conflict:
                kind = BULK_CARD_PRESENTATION_VALIDITY_CONFLICT
        elif historically_applied and applied is not None and pending_reopened_flag:
            # Editable reopened staging relative to the applied epoch.
            if currently_marked and historically_accepted:
                kind = BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL
                pending_new_removal = True
            elif not currently_marked and historically_removed:
                kind = BULK_CARD_PRESENTATION_PENDING_RESTORATION
                pending_restoration = True
            elif currently_marked and historically_removed:
                kind = BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED
            elif not currently_marked and historically_accepted:
                kind = BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED
            else:
                # Defensive: task outside the epoch partition — classify by mark.
                kind = (
                    BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE
                    if currently_marked
                    else BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
                )
            marked_pending = currently_marked
            if validity_conflict:
                kind = BULK_CARD_PRESENTATION_VALIDITY_CONFLICT
        else:
            # No applied scientific history for this label (initial staging).
            if store is None:
                # Not readable → read-only retained-looking without a checkbox.
                kind = BULK_CARD_PRESENTATION_READ_ONLY
                marked_pending = False
            elif currently_marked:
                kind = BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE
                marked_pending = True
            else:
                # Never claim scientific acceptance for an unreviewed bout.
                kind = BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
                marked_pending = False

        card_states[tid] = BulkCardPresentationState(
            task_id_encoded=tid,
            presentation_kind=kind,
            marked_pending=marked_pending,
            historically_removed=historically_removed,
            historically_accepted=historically_accepted,
            pending_restoration=pending_restoration,
            pending_new_removal=pending_new_removal,
            validity_conflict=validity_conflict,
            conflict_reason=conflict_reason,
            editing_enabled=editing_enabled,
            checkbox_checked=tid in store_marked_ids,
            checkbox_enabled=checkbox_enabled,
            summary_text=_summary_text_for_card(
                kind=kind, behavior_name=label, conflict_reason=conflict_reason
            ),
        )

    aggregates = _aggregate_counts(label_tasks, card_states)
    current_validity_ok = _current_validity_ok(validity)
    staging_mode = _staging_mode(pending_reopened_state, store, label)
    command, command_enabled, command_reason = _approval_command(
        store=store,
        historically_applied=historically_applied,
        pending_reopened_flag=pending_reopened_flag,
        editing_available=editing_available,
        editing_unavailable_reason=editing_unavailable_reason,
        store_writable=store_writable,
        validity=validity,
    )

    return BulkLabelPresentationState(
        behavior_name=label,
        editing_available=bool(editing_available),
        editing_unavailable_reason=editing_unavailable_reason,
        historically_applied=historically_applied,
        applied_epoch_id=applied_epoch_id,
        current_validity_ok=current_validity_ok,
        pending_reopened=pending_reopened_flag,
        staging_mode=staging_mode,
        reconciliation_actions=_extract_reconciliation_actions(
            reconciliation_label_report, label
        ),
        aggregates=aggregates,
        card_states=card_states,
        conflicts=tuple(conflict_dicts),
        review_state=review_state,
        approval_command=command,
        approval_command_enabled=command_enabled,
        approval_command_reason=command_reason,
    )


# ---------------------------------------------------------------------------
# Presentation filtering
# ---------------------------------------------------------------------------


def normalize_bulk_presentation_filter(value: str | None) -> str:
    """Normalize a presentation filter; raise InspectionError on bad values."""

    key = str(value or BULK_PRESENTATION_FILTER_ALL).strip().lower()
    if key not in BULK_PRESENTATION_FILTERS:
        raise InspectionError(
            f"Unsupported bulk presentation filter={value!r}. "
            f"Supported: {sorted(BULK_PRESENTATION_FILTERS)}."
        )
    return key


def filter_bindings_by_presentation(
    *,
    bindings: Sequence[BulkGalleryCardBinding],
    card_states: Mapping[str, BulkCardPresentationState],
    presentation_filter: str,
) -> tuple[BulkGalleryCardBinding, ...]:
    """Filter gallery card bindings by a presentation filter (display only).

    ``all`` is pass-through. ``retained`` / ``marked`` select by presentation
    kind; ``conflicting`` selects any card flagged with a validity conflict.
    Input ordering is preserved. Bindings without a matching presentation card
    are dropped for non-``all`` filters (they cannot be classified).
    """

    pf = normalize_bulk_presentation_filter(presentation_filter)
    if pf == BULK_PRESENTATION_FILTER_ALL:
        return tuple(bindings)

    out: list[BulkGalleryCardBinding] = []
    for binding in bindings:
        state = card_states.get(binding.task_id_encoded)
        if state is None:
            continue
        kind = state.presentation_kind
        if pf == BULK_PRESENTATION_FILTER_RETAINED:
            matched = kind in _RETAINED_LOOKING_KINDS
        elif pf == BULK_PRESENTATION_FILTER_MARKED:
            matched = kind in _MARKED_LOOKING_KINDS
        elif pf == BULK_PRESENTATION_FILTER_CONFLICTING:
            matched = (
                state.validity_conflict
                or kind == BULK_CARD_PRESENTATION_VALIDITY_CONFLICT
            )
        else:  # pragma: no cover - normalize guarantees membership
            matched = False
        if matched:
            out.append(binding)
    return tuple(out)


# ---------------------------------------------------------------------------
# Publish-time pending-decision warnings
# ---------------------------------------------------------------------------


def summarize_pending_bulk_decisions_for_publish(
    store: BulkDecisionStore | None,
    inventory: BulkTaskInventory,
) -> tuple[str, ...]:
    """Warn about labels with unapplied pending marks / reopened staging.

    Reopened staging and uncommitted pending rejection marks represent review
    intent that has not been scientifically applied (approved/reapproved).
    Labels whose sidecar cache reflects a committed approval are not warned.
    """

    if store is None:
        return ()
    behaviors = sorted(set(inventory.available_labels) | set(store.label_states()))
    warnings: list[str] = []
    for behavior in behaviors:
        state = store.label_state(behavior)
        if state is None:
            continue
        marked = store.marked_task_ids(behavior)
        display = display_label_for_behavior(behavior)
        if state.staging_mode == BULK_STAGING_MODE_REOPENED:
            warnings.append(
                f"Label {display!r} has reopened bulk staging that is not yet "
                f"reapplied ({len(marked)} pending rejection mark(s)); reapprove "
                "or discard before publishing."
            )
        elif state.approval_state_cache == BULK_APPROVAL_STATE_PENDING and marked:
            warnings.append(
                f"Label {display!r} has {len(marked)} pending bulk rejection "
                "mark(s) not yet applied; approve or clear before publishing."
            )
    return tuple(warnings)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _conflicts_by_task(
    validity: BulkApprovalValidityResult | None,
) -> tuple[dict[str, str], list[Mapping[str, Any]]]:
    reason_by_task: dict[str, str] = {}
    conflict_dicts: list[Mapping[str, Any]] = []
    if validity is None:
        return reason_by_task, conflict_dicts
    for item in (*validity.later_corrections, *validity.blocking_reapproval_conflicts):
        reason_by_task.setdefault(item.task_id, item.reason)
        conflict_dicts.append(item.to_dict())
    return reason_by_task, conflict_dicts


def _aggregate_counts(
    label_tasks: Sequence[BulkTask],
    card_states: Mapping[str, BulkCardPresentationState],
) -> BulkLabelAggregateCounts:
    label_task_count = len(label_tasks)
    pending_rejected = 0
    retained_candidate = 0
    applied_removed = 0
    applied_accepted = 0
    pending_restoration = 0
    pending_new_removal = 0
    conflict = 0
    for task in label_tasks:
        state = card_states[task.task_id.encode()]
        if state.marked_pending:
            pending_rejected += 1
        if state.presentation_kind == BULK_CARD_PRESENTATION_RETAINED_CANDIDATE:
            retained_candidate += 1
        if state.presentation_kind == BULK_CARD_PRESENTATION_APPLIED_REMOVED:
            applied_removed += 1
        if state.presentation_kind == BULK_CARD_PRESENTATION_APPLIED_ACCEPTED:
            applied_accepted += 1
        if state.pending_restoration:
            pending_restoration += 1
        if state.pending_new_removal:
            pending_new_removal += 1
        if state.validity_conflict:
            conflict += 1
    return BulkLabelAggregateCounts(
        label_task_count=label_task_count,
        visible_task_count=label_task_count,
        pending_rejected_count=pending_rejected,
        retained_candidate_count=retained_candidate,
        applied_removed_count=applied_removed,
        applied_accepted_count=applied_accepted,
        pending_restoration_count=pending_restoration,
        pending_new_removal_count=pending_new_removal,
        conflict_count=conflict,
    )


def _current_validity_ok(validity: BulkApprovalValidityResult | None) -> bool:
    if validity is not None and validity.historically_applied:
        return bool(validity.projection_satisfies_applied_intent) and not bool(
            validity.blocking_reapproval_conflicts
        )
    # No applied approval → no applied intent to be invalidated.
    return True


def _staging_mode(
    pending_reopened_state: BulkPendingReopenState | None,
    store: BulkDecisionStore | None,
    behavior_name: str,
) -> str:
    if pending_reopened_state is not None:
        return pending_reopened_state.staging_mode
    if store is not None:
        state = store.label_state(behavior_name)
        if state is not None:
            return state.staging_mode
    return BULK_STAGING_MODE_INITIAL


def _approval_command(
    *,
    store: BulkDecisionStore | None,
    historically_applied: bool,
    pending_reopened_flag: bool,
    editing_available: bool,
    editing_unavailable_reason: str | None,
    store_writable: bool,
    validity: BulkApprovalValidityResult | None,
) -> tuple[str, bool, str | None]:
    if store is None:
        return (
            BULK_APPROVAL_COMMAND_NONE,
            False,
            editing_unavailable_reason or "No writable decision store (read-only view).",
        )
    if not historically_applied:
        command = BULK_APPROVAL_COMMAND_APPROVE
    elif not pending_reopened_flag:
        command = BULK_APPROVAL_COMMAND_REOPEN
    else:
        command = BULK_APPROVAL_COMMAND_REAPPROVE

    if not editing_available:
        return command, False, (editing_unavailable_reason or "Editing is not available.")
    if not store_writable:
        return command, False, "Decision store is read-only."
    if command == BULK_APPROVAL_COMMAND_REAPPROVE and validity is not None:
        blocking = validity.blocking_reapproval_conflicts
        if blocking:
            return (
                command,
                False,
                f"Reapproval blocked by {len(blocking)} validity conflict(s).",
            )
    return command, True, None


def _extract_reconciliation_actions(
    report: Mapping[str, Any] | None,
    behavior_name: str,
) -> tuple[Mapping[str, Any], ...]:
    if not report:
        return ()
    actions = report.get("actions")
    if isinstance(actions, list):
        return tuple(
            dict(a)
            for a in actions
            if isinstance(a, Mapping)
            and str(a.get("behavior_name")) == str(behavior_name)
        )
    # Treat as a single per-label report mapping.
    item = dict(report)
    item.setdefault("behavior_name", str(behavior_name))
    return (item,)


def _summary_text_for_card(
    *,
    kind: str,
    behavior_name: str,
    conflict_reason: str | None,
) -> str:
    display = display_label_for_behavior(behavior_name)
    if kind == BULK_CARD_PRESENTATION_VALIDITY_CONFLICT:
        base = f"{display}: validity conflict"
        return f"{base}: {conflict_reason}" if conflict_reason else base
    phrases = {
        BULK_CARD_PRESENTATION_RETAINED_CANDIDATE: (
            "retained candidate (unreviewed; not a scientific acceptance)"
        ),
        BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE: (
            "marked as false positive (pending removal)"
        ),
        BULK_CARD_PRESENTATION_APPLIED_ACCEPTED: "accepted by applied bulk approval",
        BULK_CARD_PRESENTATION_APPLIED_REMOVED: "removed by applied bulk approval",
        BULK_CARD_PRESENTATION_PENDING_RESTORATION: (
            "pending restoration (reopened staging)"
        ),
        BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL: (
            "pending new removal (reopened staging)"
        ),
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED: (
            "reopened; carried rejection"
        ),
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED: (
            "reopened; carried retention"
        ),
        BULK_CARD_PRESENTATION_READ_ONLY: (
            "read-only (no editable decision store)"
        ),
    }
    return f"{display}: {phrases.get(kind, kind)}"
