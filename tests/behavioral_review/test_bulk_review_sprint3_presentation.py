"""Sprint 3 Bulk Review presentation-state helpers (Qt-free projection).

These tests exercise ``behavioral_review.bulk_interactive`` only: deriving UI
presentation state from accepted Core inputs (immutable inventory, pending
decision store, journal-derived review state). They never run scientific
approval/reopen algorithms and never assert scientific authority. Inventories
are lightweight synthetic DataFrames; review state is constructed manually.
"""

from __future__ import annotations

import pandas as pd
import pytest

from behavioral_review.bulk_decisions import (
    AuthoritativeApprovalEpoch,
    BulkDecisionPins,
    BulkDecisionStore,
    LabelDecisionState,
)
from behavioral_review.bulk_gallery import (
    BulkGalleryCardBinding,
    bulk_gallery_card_id,
)
from behavioral_review.bulk_interactive import (
    BULK_APPROVAL_COMMAND_APPROVE,
    BULK_APPROVAL_COMMAND_NONE,
    BULK_APPROVAL_COMMAND_REAPPROVE,
    BULK_APPROVAL_COMMAND_REOPEN,
    BulkCardPresentationState,
    build_bulk_label_presentation_state,
    filter_bindings_by_presentation,
    normalize_bulk_presentation_filter,
    summarize_pending_bulk_decisions_for_publish,
)
from behavioral_review.bulk_reopen import (
    BulkApprovalValidityResult,
    BulkConflictItem,
    BulkLabelReviewState,
    BulkPendingReopenState,
)
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_APPROVAL_STATE_APPROVED,
    BULK_APPROVAL_STATE_PENDING,
    BULK_APPROVAL_STATE_REOPENED,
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
    BULK_STAGING_MODE_INITIAL,
    BULK_STAGING_MODE_REOPENED,
    CHANNEL_EXCLUSIVE,
    InspectionError,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row

PKG = "results_package__bulk_sprint3"
REVIEW_RUN_ID = "behavioral_review__sprint3"


# ---------------------------------------------------------------------------
# Lightweight synthetic fixtures
# ---------------------------------------------------------------------------


def _approach_rows(pkg: str = PKG) -> list[dict]:
    """Two approach tasks, one per focal direction."""

    return [
        _bout_row(
            package_run_id=pkg,
            bout_key="approach_f0",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=0,
            end=1,
        ),
        _bout_row(
            package_run_id=pkg,
            bout_key="approach_f1",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=10,
            end=11,
        ),
    ]


def _four_approach_rows(pkg: str = PKG) -> list[dict]:
    rows = []
    for i in range(4):
        rows.append(
            _bout_row(
                package_run_id=pkg,
                bout_key=f"approach_{i}",
                behavior_name="approach",
                channel=CHANNEL_EXCLUSIVE,
                focal_id=i % 2,
                partner_id=1 - (i % 2),
                start=i * 10,
                end=i * 10 + 1,
            )
        )
    return rows


def _multi_label_rows(pkg: str = PKG) -> list[dict]:
    return [
        _bout_row(
            package_run_id=pkg,
            bout_key="approach_f0",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=0,
            end=1,
        ),
        _bout_row(
            package_run_id=pkg,
            bout_key="approach_f1",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=10,
            end=11,
        ),
        _bout_row(
            package_run_id=pkg,
            bout_key="engaged_f0",
            behavior_name="engaged",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=20,
            end=21,
        ),
        _bout_row(
            package_run_id=pkg,
            bout_key="md_f1",
            behavior_name="mutually_disengaged",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=30,
            end=31,
        ),
    ]


def _inventory(rows: list[dict], pkg: str = PKG):
    return build_bulk_task_inventory(pd.DataFrame(rows), package_run_id=pkg)


def _pins(pkg: str = PKG) -> BulkDecisionPins:
    return BulkDecisionPins(
        review_run_id=REVIEW_RUN_ID,
        parent_package_run_id=pkg,
        parent_package_manifest_sha256="a" * 64,
        parent_sync_index_sha256=None,
        parent_behavior_bouts_sha256=None,
    )


def _store(inventory, *, labels=None, writable: bool = False) -> BulkDecisionStore:
    return BulkDecisionStore(
        pins=_pins(inventory.package_run_id),
        inventory=inventory,
        labels=labels or {},
        writable=writable,
    )


def _label_state(
    behavior: str,
    rejected_ids=(),
    *,
    staging_mode: str = BULK_STAGING_MODE_INITIAL,
    relative_epoch: str | None = None,
    cache: str = "unreviewed",
) -> LabelDecisionState:
    return LabelDecisionState(
        behavior_name=behavior,
        rejected_task_ids=set(rejected_ids),
        staging_mode=staging_mode,
        relative_to_approval_epoch_id=relative_epoch,
        approval_state_cache=cache,
    )


def _tid(inventory, behavior: str, *, focal_id=None, start=None) -> str:
    for task in inventory.by_label(behavior):
        if focal_id is not None and task.focal_id != focal_id:
            continue
        if start is not None and task.start_sample_idx != start:
            continue
        return task.task_id.encode()
    raise AssertionError(f"task not found for {behavior!r} focal={focal_id} start={start}")


def _epoch(behavior: str, *, rejected, retained, pkg: str = PKG):
    return AuthoritativeApprovalEpoch(
        epoch_id=f"ep_{behavior}",
        behavior_name=behavior,
        undo_group_id=f"ug_{behavior}",
        marker_event_seq=3,
        first_event_seq=1,
        last_event_seq=3,
        rejected_task_ids=tuple(rejected),
        retained_task_ids=tuple(retained),
        parent_package_run_id=pkg,
        review_run_id=REVIEW_RUN_ID,
    )


def _validity(
    behavior: str,
    *,
    applied_epoch_id: str,
    satisfies: bool = True,
    pending_reopened: bool = False,
    later=(),
    blocking=(),
) -> BulkApprovalValidityResult:
    return BulkApprovalValidityResult(
        behavior_name=behavior,
        historically_applied=True,
        applied_epoch_id=applied_epoch_id,
        projection_satisfies_applied_intent=satisfies,
        pending_reopened=pending_reopened,
        later_corrections=tuple(later),
        blocking_reapproval_conflicts=tuple(blocking),
    )


def _review_state(behavior, *, applied, validity, pending=None) -> BulkLabelReviewState:
    return BulkLabelReviewState(
        behavior_name=behavior,
        applied_approval=applied,
        current_validity=validity,
        pending_reopened=pending,
    )


def _binding(task) -> BulkGalleryCardBinding:
    return BulkGalleryCardBinding(
        card_id=bulk_gallery_card_id(task),
        task_id_encoded=task.task_id.encode(),
        task=task,
        start_time_sec=float(task.start_sample_idx) / 120.0,
        display_id=task.package_bout_id,
    )


def _conflict(task_id: str, reason: str) -> BulkConflictItem:
    return BulkConflictItem(
        task_id=task_id,
        behavior_name="approach",
        focal_id=0,
        partner_id=1,
        start_sample_idx=0,
        end_sample_idx=1,
        reason=reason,
        conflict_class="resolvable_by_detailed_or_undo",
        resolution_path="use_detailed_review_or_undo",
    )


# ---------------------------------------------------------------------------
# Retained-candidate vs marked-false-positive (initial staging)
# ---------------------------------------------------------------------------


def test_unmarked_task_is_retained_candidate_not_accepted() -> None:
    inv = _inventory(_approach_rows())
    store = _store(inv, writable=True)  # no pending marks
    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=store,
        review_state=None,
        editing_available=True,
    )
    tid0 = _tid(inv, "approach", focal_id=0)
    card = state.card_states[tid0]
    assert card.presentation_kind == BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
    # A retained candidate is NOT a scientific acceptance.
    assert card.historically_accepted is False
    assert card.historically_removed is False
    assert card.marked_pending is False
    assert card.checkbox_checked is False
    assert card.checkbox_enabled is True
    assert "not a scientific acceptance" in card.summary_text.lower()
    assert state.historically_applied is False
    assert state.aggregates.retained_candidate_count == 2
    assert state.aggregates.applied_accepted_count == 0
    assert state.aggregates.pending_rejected_count == 0
    assert state.approval_command == BULK_APPROVAL_COMMAND_APPROVE
    assert state.approval_command_enabled is True


def test_marked_task_is_false_positive() -> None:
    inv = _inventory(_approach_rows())
    tid0 = _tid(inv, "approach", focal_id=0)
    tid1 = _tid(inv, "approach", focal_id=1)
    store = _store(
        inv,
        labels={
            "approach": _label_state(
                "approach", {tid0}, cache=BULK_APPROVAL_STATE_PENDING
            )
        },
        writable=True,
    )
    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=store,
        review_state=None,
        editing_available=True,
    )
    marked = state.card_states[tid0]
    assert marked.presentation_kind == BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE
    assert marked.marked_pending is True
    assert marked.checkbox_checked is True
    assert marked.checkbox_enabled is True
    assert (
        state.card_states[tid1].presentation_kind
        == BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
    )
    assert state.aggregates.pending_rejected_count == 1
    assert state.aggregates.retained_candidate_count == 1


# ---------------------------------------------------------------------------
# Applied epoch projection (no pending claim)
# ---------------------------------------------------------------------------


def test_applied_accepted_and_removed_without_claiming_pending() -> None:
    inv = _inventory(_approach_rows())
    rejected = _tid(inv, "approach", focal_id=0)
    retained = _tid(inv, "approach", focal_id=1)
    epoch = _epoch("approach", rejected=[rejected], retained=[retained])
    validity = _validity("approach", applied_epoch_id=epoch.epoch_id)
    review_state = _review_state("approach", applied=epoch, validity=validity)

    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=None,
        review_state=review_state,
        editing_available=False,
    )

    removed = state.card_states[rejected]
    accepted = state.card_states[retained]
    assert removed.presentation_kind == BULK_CARD_PRESENTATION_APPLIED_REMOVED
    assert removed.historically_removed is True
    assert accepted.presentation_kind == BULK_CARD_PRESENTATION_APPLIED_ACCEPTED
    assert accepted.historically_accepted is True
    # Applied is not "pending": no pending/restoration/new-removal is claimed.
    for card in (removed, accepted):
        assert card.marked_pending is False
        assert card.pending_restoration is False
        assert card.pending_new_removal is False

    agg = state.aggregates
    assert agg.applied_removed_count == 1
    assert agg.applied_accepted_count == 1
    assert agg.pending_rejected_count == 0
    assert agg.pending_restoration_count == 0
    assert agg.pending_new_removal_count == 0

    assert state.historically_applied is True
    assert state.pending_reopened is False
    assert state.current_validity_ok is True
    assert state.applied_epoch_id == epoch.epoch_id
    assert state.approval_command == BULK_APPROVAL_COMMAND_NONE  # store is None


# ---------------------------------------------------------------------------
# Reopen: restoration vs new removal vs carried intent
# ---------------------------------------------------------------------------


def test_reopen_restoration_and_new_removal_distinction() -> None:
    inv = _inventory(_four_approach_rows())
    t0 = _tid(inv, "approach", start=0)  # hist rejected, now unmarked
    t1 = _tid(inv, "approach", start=10)  # hist retained, now marked
    t2 = _tid(inv, "approach", start=20)  # hist rejected, still marked
    t3 = _tid(inv, "approach", start=30)  # hist retained, still unmarked
    epoch = _epoch("approach", rejected=[t0, t2], retained=[t1, t3])
    pending = BulkPendingReopenState(
        behavior_name="approach",
        relative_to_approval_epoch_id=epoch.epoch_id,
        rejected_task_ids=(t1, t2),
        retained_task_ids=(t0, t3),
    )
    validity = _validity(
        "approach", applied_epoch_id=epoch.epoch_id, pending_reopened=True
    )
    review_state = _review_state(
        "approach", applied=epoch, validity=validity, pending=pending
    )

    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=None,
        review_state=review_state,
        editing_available=True,
    )

    assert (
        state.card_states[t0].presentation_kind
        == BULK_CARD_PRESENTATION_PENDING_RESTORATION
    )
    assert state.card_states[t0].pending_restoration is True
    assert state.card_states[t0].historically_removed is True
    assert state.card_states[t0].marked_pending is False

    assert (
        state.card_states[t1].presentation_kind
        == BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL
    )
    assert state.card_states[t1].pending_new_removal is True
    assert state.card_states[t1].historically_accepted is True
    assert state.card_states[t1].marked_pending is True

    assert (
        state.card_states[t2].presentation_kind
        == BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED
    )
    assert (
        state.card_states[t3].presentation_kind
        == BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED
    )

    agg = state.aggregates
    assert agg.label_task_count == 4
    assert agg.pending_restoration_count == 1
    assert agg.pending_new_removal_count == 1
    assert agg.pending_rejected_count == 2  # t1 + t2 currently marked
    assert state.pending_reopened is True
    assert state.staging_mode == BULK_STAGING_MODE_REOPENED


# ---------------------------------------------------------------------------
# Validity conflict overlay
# ---------------------------------------------------------------------------


def test_validity_conflict_overlays_applied_card_and_counts() -> None:
    inv = _inventory(_approach_rows())
    rejected = _tid(inv, "approach", focal_id=0)
    retained = _tid(inv, "approach", focal_id=1)
    epoch = _epoch("approach", rejected=[rejected], retained=[retained])
    conflict = _conflict(
        rejected, "Later exclusive correction affects an applied-approval task."
    )
    validity = _validity(
        "approach",
        applied_epoch_id=epoch.epoch_id,
        satisfies=False,
        later=[conflict],
    )
    review_state = _review_state("approach", applied=epoch, validity=validity)

    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=None,
        review_state=review_state,
        editing_available=False,
    )

    card = state.card_states[rejected]
    assert card.presentation_kind == BULK_CARD_PRESENTATION_VALIDITY_CONFLICT
    assert card.validity_conflict is True
    assert card.conflict_reason and "applied-approval" in card.conflict_reason
    # Base applied fact is still exposed even though the display kind overlays.
    assert card.historically_removed is True

    assert state.aggregates.conflict_count == 1
    assert state.aggregates.applied_removed_count == 0
    assert state.current_validity_ok is False
    assert len(state.conflicts) == 1

    bindings = tuple(_binding(t) for t in inv.by_label("approach"))
    conflicting = filter_bindings_by_presentation(
        bindings=bindings,
        card_states=state.card_states,
        presentation_filter="conflicting",
    )
    assert {b.task_id_encoded for b in conflicting} == {rejected}


# ---------------------------------------------------------------------------
# Aggregates independent of presentation filter / visible subset
# ---------------------------------------------------------------------------


def test_aggregates_use_complete_inventory_independent_of_filter() -> None:
    inv = _inventory(_approach_rows())
    marked_tid = _tid(inv, "approach", focal_id=0)
    store = _store(
        inv,
        labels={
            "approach": _label_state(
                "approach", {marked_tid}, cache=BULK_APPROVAL_STATE_PENDING
            )
        },
        writable=True,
    )
    state = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=store,
        review_state=None,
        editing_available=True,
    )

    bindings = tuple(_binding(t) for t in inv.by_label("approach"))
    marked_view = filter_bindings_by_presentation(
        bindings=bindings, card_states=state.card_states, presentation_filter="marked"
    )
    retained_view = filter_bindings_by_presentation(
        bindings=bindings,
        card_states=state.card_states,
        presentation_filter="retained",
    )

    # The filtered (visible) views are strict subsets...
    assert len(marked_view) == 1
    assert len(retained_view) == 1
    # ...but the aggregates are computed over the COMPLETE label inventory and
    # retain tallies for cards hidden by any single filter.
    assert state.aggregates.label_task_count == 2
    assert state.aggregates.visible_task_count == 2
    assert state.aggregates.pending_rejected_count == 1
    assert state.aggregates.retained_candidate_count == 1


# ---------------------------------------------------------------------------
# Presentation filter helpers
# ---------------------------------------------------------------------------


def _mk_card(task_id: str, kind: str, *, validity_conflict: bool = False):
    return BulkCardPresentationState(
        task_id_encoded=task_id,
        presentation_kind=kind,
        marked_pending=kind
        in (
            BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE,
            BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
        ),
        historically_removed=kind == BULK_CARD_PRESENTATION_APPLIED_REMOVED,
        historically_accepted=kind == BULK_CARD_PRESENTATION_APPLIED_ACCEPTED,
        pending_restoration=kind == BULK_CARD_PRESENTATION_PENDING_RESTORATION,
        pending_new_removal=kind == BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
        validity_conflict=validity_conflict,
        conflict_reason="conflict" if validity_conflict else None,
        editing_enabled=True,
        checkbox_checked=False,
        checkbox_enabled=True,
        summary_text="",
    )


def test_filter_bindings_by_presentation_selects_expected_kinds() -> None:
    rows = [
        _bout_row(
            package_run_id=PKG,
            bout_key=f"k{i}",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=i % 2,
            partner_id=1 - (i % 2),
            start=i * 4,
            end=i * 4 + 1,
        )
        for i in range(6)
    ]
    inv = _inventory(rows)
    tasks = list(inv.by_label("approach"))
    kinds = [
        BULK_CARD_PRESENTATION_RETAINED_CANDIDATE,  # retained
        BULK_CARD_PRESENTATION_APPLIED_ACCEPTED,  # retained
        BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE,  # marked
        BULK_CARD_PRESENTATION_APPLIED_REMOVED,  # marked
        BULK_CARD_PRESENTATION_PENDING_RESTORATION,  # retained
        BULK_CARD_PRESENTATION_VALIDITY_CONFLICT,  # conflicting
    ]
    card_states = {}
    bindings = []
    for task, kind in zip(tasks, kinds, strict=True):
        tid = task.task_id.encode()
        card_states[tid] = _mk_card(
            tid, kind, validity_conflict=(kind == BULK_CARD_PRESENTATION_VALIDITY_CONFLICT)
        )
        bindings.append(_binding(task))
    bindings = tuple(bindings)
    ids = [t.task_id.encode() for t in tasks]

    assert (
        filter_bindings_by_presentation(
            bindings=bindings, card_states=card_states, presentation_filter="all"
        )
        == bindings
    )

    retained = filter_bindings_by_presentation(
        bindings=bindings, card_states=card_states, presentation_filter="retained"
    )
    assert [b.task_id_encoded for b in retained] == [ids[0], ids[1], ids[4]]

    marked = filter_bindings_by_presentation(
        bindings=bindings, card_states=card_states, presentation_filter="marked"
    )
    assert {b.task_id_encoded for b in marked} == {ids[2], ids[3]}

    conflicting = filter_bindings_by_presentation(
        bindings=bindings, card_states=card_states, presentation_filter="conflicting"
    )
    assert {b.task_id_encoded for b in conflicting} == {ids[5]}


def test_conflicting_filter_also_catches_overlay_flag_on_base_kind() -> None:
    # A card can keep its base (marked-looking) kind while flagging a conflict;
    # the conflicting filter must still catch it via the flag.
    rows = _approach_rows()
    inv = _inventory(rows)
    tasks = list(inv.by_label("approach"))
    flagged = tasks[0].task_id.encode()
    plain = tasks[1].task_id.encode()
    card_states = {
        flagged: _mk_card(
            flagged, BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL, validity_conflict=True
        ),
        plain: _mk_card(plain, BULK_CARD_PRESENTATION_RETAINED_CANDIDATE),
    }
    bindings = tuple(_binding(t) for t in tasks)
    conflicting = filter_bindings_by_presentation(
        bindings=bindings, card_states=card_states, presentation_filter="conflicting"
    )
    assert {b.task_id_encoded for b in conflicting} == {flagged}
    # The flagged card is also "marked-looking" by its base kind.
    marked = filter_bindings_by_presentation(
        bindings=bindings, card_states=card_states, presentation_filter="marked"
    )
    assert {b.task_id_encoded for b in marked} == {flagged}


def test_normalize_bulk_presentation_filter() -> None:
    assert normalize_bulk_presentation_filter(None) == "all"
    assert normalize_bulk_presentation_filter("ALL") == "all"
    assert normalize_bulk_presentation_filter(" Retained ") == "retained"
    assert normalize_bulk_presentation_filter("marked") == "marked"
    assert normalize_bulk_presentation_filter("conflicting") == "conflicting"
    with pytest.raises(InspectionError):
        normalize_bulk_presentation_filter("bogus")
    with pytest.raises(InspectionError):
        filter_bindings_by_presentation(
            bindings=(), card_states={}, presentation_filter="nope"
        )


# ---------------------------------------------------------------------------
# Checkbox / command gating
# ---------------------------------------------------------------------------


def test_checkbox_and_command_gating() -> None:
    inv = _inventory(_approach_rows())
    tid0 = _tid(inv, "approach", focal_id=0)

    # Editing unavailable (e.g., bulk op busy) → checkbox disabled; approve blocked.
    busy = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=_store(inv, writable=True),
        review_state=None,
        editing_available=False,
        editing_unavailable_reason="bulk op busy",
    )
    assert busy.card_states[tid0].checkbox_enabled is False
    assert busy.card_states[tid0].editing_enabled is False
    assert busy.approval_command == BULK_APPROVAL_COMMAND_APPROVE
    assert busy.approval_command_enabled is False
    assert busy.approval_command_reason == "bulk op busy"

    # Read-only store (not writable) still shows retained/marked but no editing.
    read_only = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=_store(inv, writable=False),
        review_state=None,
        editing_available=True,
    )
    assert (
        read_only.card_states[tid0].presentation_kind
        == BULK_CARD_PRESENTATION_RETAINED_CANDIDATE
    )
    assert read_only.card_states[tid0].checkbox_enabled is False
    assert read_only.approval_command_enabled is False
    assert read_only.approval_command_reason == "Decision store is read-only."

    # No store at all → READ_ONLY cards and no actionable command.
    none_store = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=None,
        review_state=None,
        editing_available=True,
    )
    assert (
        none_store.card_states[tid0].presentation_kind
        == BULK_CARD_PRESENTATION_READ_ONLY
    )
    assert none_store.card_states[tid0].checkbox_enabled is False
    assert none_store.approval_command == BULK_APPROVAL_COMMAND_NONE
    assert none_store.approval_command_enabled is False


def test_approval_command_transitions() -> None:
    inv = _inventory(_approach_rows())
    tid0 = _tid(inv, "approach", focal_id=0)
    tid1 = _tid(inv, "approach", focal_id=1)

    # Not applied → approve enabled.
    approve = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=_store(inv, writable=True),
        review_state=None,
        editing_available=True,
    )
    assert approve.approval_command == BULK_APPROVAL_COMMAND_APPROVE
    assert approve.approval_command_enabled is True

    # Applied, not reopened → reopen enabled.
    epoch = _epoch("approach", rejected=[tid0], retained=[tid1])
    applied_state = _review_state(
        "approach", applied=epoch, validity=_validity("approach", applied_epoch_id=epoch.epoch_id)
    )
    reopen = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=_store(
            inv,
            labels={
                "approach": _label_state(
                    "approach", {tid0}, cache=BULK_APPROVAL_STATE_APPROVED
                )
            },
            writable=True,
        ),
        review_state=applied_state,
        editing_available=True,
    )
    assert reopen.approval_command == BULK_APPROVAL_COMMAND_REOPEN
    assert reopen.approval_command_enabled is True

    # Applied + reopened with a blocking conflict → reapprove is disabled.
    pending = BulkPendingReopenState(
        behavior_name="approach",
        relative_to_approval_epoch_id=epoch.epoch_id,
        rejected_task_ids=(tid1,),
        retained_task_ids=(tid0,),
    )
    reopened_state = _review_state(
        "approach",
        applied=epoch,
        validity=_validity(
            "approach",
            applied_epoch_id=epoch.epoch_id,
            pending_reopened=True,
            blocking=[_conflict(tid0, "blocked by later correction")],
        ),
        pending=pending,
    )
    reapprove = build_bulk_label_presentation_state(
        inventory=inv,
        behavior_name="approach",
        store=_store(
            inv,
            labels={
                "approach": _label_state(
                    "approach",
                    {tid1},
                    staging_mode=BULK_STAGING_MODE_REOPENED,
                    relative_epoch=epoch.epoch_id,
                    cache=BULK_APPROVAL_STATE_REOPENED,
                )
            },
            writable=True,
        ),
        review_state=reopened_state,
        editing_available=True,
    )
    assert reapprove.approval_command == BULK_APPROVAL_COMMAND_REAPPROVE
    assert reapprove.approval_command_enabled is False
    assert "conflict" in (reapprove.approval_command_reason or "").lower()


# ---------------------------------------------------------------------------
# Publish-time pending-decision warnings
# ---------------------------------------------------------------------------


def test_summarize_pending_bulk_decisions_for_publish() -> None:
    inv = _inventory(_multi_label_rows())
    approach_tid = _tid(inv, "approach", focal_id=0)
    engaged_tid = _tid(inv, "engaged", focal_id=0)
    md_tid = _tid(inv, "mutually_disengaged", focal_id=1)
    labels = {
        # Uncommitted pending marks → must warn.
        "approach": _label_state(
            "approach", {approach_tid}, cache=BULK_APPROVAL_STATE_PENDING
        ),
        # Reopened (unapplied) staging → must warn.
        "engaged": _label_state(
            "engaged",
            {engaged_tid},
            staging_mode=BULK_STAGING_MODE_REOPENED,
            relative_epoch="ep_engaged",
            cache=BULK_APPROVAL_STATE_REOPENED,
        ),
        # Committed approval cache (applied science) → no warning.
        "mutually_disengaged": _label_state(
            "mutually_disengaged", {md_tid}, cache=BULK_APPROVAL_STATE_APPROVED
        ),
    }
    store = _store(inv, labels=labels)

    warnings = summarize_pending_bulk_decisions_for_publish(store, inv)
    assert len(warnings) == 2
    assert any("Approach" in w for w in warnings)
    assert any("Engaged" in w and "reopened" in w.lower() for w in warnings)
    assert not any("Mutually disengaged" in w for w in warnings)

    # No store → nothing to warn about.
    assert summarize_pending_bulk_decisions_for_publish(None, inv) == ()
    # Store without any decisions → no warnings.
    assert summarize_pending_bulk_decisions_for_publish(_store(inv), inv) == ()
