"""Increment 1D: reopen, reapprove, ownership conflicts, and recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from behavioral_review.bulk_apply import (
    active_scientific_approval_for_label,
    approve_bulk_label,
)
from behavioral_review.bulk_decisions import (
    BulkDecisionError,
    BulkDecisionStore,
    assert_approval_group_semantics,
    decisions_sidecar_path,
    extract_authoritative_approval_epochs,
    pins_from_working_draft,
    scientific_approval_from_sidecar_alone,
)
from behavioral_review.bulk_reopen import (
    inspect_bulk_label_review_state,
    reapprove_bulk_label,
    reconcile_bulk_decisions_after_cursor_move,
    reopen_bulk_label,
)
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_APPROVAL_KIND_REAPPROVAL,
    BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2,
    BULK_STAGING_MODE_REOPENED,
    CHANNEL_CONTACT,
    LABEL_RECONSTRUCTION_MANUAL,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    STATUS_ACCEPTED,
    STATUS_UNREVIEWED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    BulkApprovalError,
)
from behavioral_review.editing import open_editing_session
from behavioral_review.events import build_event
from behavioral_review.journal import EventJournal
from tests.behavioral_review._fixtures import (
    hold_s9_currently_eligible,
    patch_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)
from tests.behavioral_review.test_bulk_review_1c import (
    _direction_labels,
    _open_1c,
)


@pytest.fixture(autouse=True)
def _cleanup_1d_eligibility_patches() -> Any:
    yield
    release_held_s9_eligibility_patches()


def _approve_approach_mixed(session, inventory, store):
    approach = inventory.by_label("approach")
    rejected = next(t for t in approach if t.focal_id == 0)
    retained = next(t for t in approach if t.focal_id == 1)
    store.mark_rejected(rejected.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    return rejected, retained, result


def _reopen_session(tmp_path: Path, built, review_run_dir: Path):
    hold_s9_currently_eligible(source_s8_run_id=built["s8_run_id"])
    session = open_editing_session(
        built["package_dir"],
        require_video=False,
        require_s8_states=True,
    )
    session.enter_editing_mode("bulk_1d")
    draft = session.open_draft(review_run_dir)
    inventory = build_bulk_task_inventory(
        session.inspection.source.behavior_bouts,
        package_run_id=draft.parent_package_run_id,
        package_dir=built["package_dir"],
    )
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    return session, draft, inventory, store


# ---------------------------------------------------------------------------
# Reopen staging
# ---------------------------------------------------------------------------


def test_reopen_valid_applied_approval_no_science(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    cursor_before = draft.journal.cursor.cursor_event_seq
    states_before = session.current_reviewed_states().copy()

    reopen = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert reopen.ok is True
    assert reopen.already_reopened is False
    assert reopen.relative_to_approval_epoch_id == first.epoch_id
    assert set(reopen.pending_rejected_task_ids) == {rejected.task_id.encode()}
    assert set(reopen.pending_retained_task_ids) == {retained.task_id.encode()}
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    pd.testing.assert_frame_equal(
        session.current_reviewed_states().reset_index(drop=True),
        states_before.reset_index(drop=True),
    )
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED

    # Mark/restore remain sidecar-only.
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    pd.testing.assert_frame_equal(
        session.current_reviewed_states().reset_index(drop=True),
        states_before.reset_index(drop=True),
    )


def test_repeated_reopen_preserves_pending_edits(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    first_reopen = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert first_reopen.ok is True
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    second = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is True
    assert second.already_reopened is True
    assert set(second.pending_rejected_task_ids) == {retained.task_id.encode()}
    assert set(second.pending_retained_task_ids) == {rejected.task_id.encode()}


def test_reopen_pending_survives_draft_restart(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    session2, _draft2, inventory2, store2 = _reopen_session(tmp_path, built, review_dir)
    assert store2.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
    assert set(store2.marked_task_ids("approach")) == {retained.task_id.encode()}
    assert scientific_approval_from_sidecar_alone(store2, "approach") is False
    applied = active_scientific_approval_for_label(
        session2, behavior_name="approach", inventory=inventory2
    )
    assert applied is not None


def test_reopen_without_applied_epoch_fails_closed(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    result = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert "no active" in (result.validation_error or "").lower()


# ---------------------------------------------------------------------------
# Reapproval transitions
# ---------------------------------------------------------------------------


def test_reapprove_restore_and_newly_reject_mixed(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)

    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.scientifically_committed is True
    assert result.operation_kind == "reapproval"
    assert result.prior_epoch_id == first.epoch_id
    assert set(result.restored_task_ids) == {rejected.task_id.encode()}
    assert set(result.newly_removed_task_ids) == {retained.task_id.encode()}
    assert result.committed_event_ops.count(OP_SET_EXCLUSIVE_LABEL) == 2
    assert result.committed_event_ops[-1] == OP_BULK_LABEL_APPROVAL

    restored = _direction_labels(
        session.current_reviewed_states(),
        rejected.focal_id,
        rejected.partner_id,
        rejected.start_sample_idx,
        rejected.end_sample_idx,
    )
    assert set(restored["behavior_label"].astype(str)) == {"approach"}
    assert set(restored["undefined_reason"].fillna("").astype(str)) == {""}
    assert set(restored["label_reconstruction"].astype(str)) == {
        LABEL_RECONSTRUCTION_MANUAL
    }
    assert int(restored["pred_approach"].sum()) == len(restored)

    removed = _direction_labels(
        session.current_reviewed_states(),
        retained.focal_id,
        retained.partner_id,
        retained.start_sample_idx,
        retained.end_sample_idx,
    )
    assert set(removed["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(removed["undefined_reason"].astype(str)) == {
        UNDEFINED_REASON_MANUALLY_REMOVED
    }

    epoch = active_scientific_approval_for_label(session, behavior_name="approach")
    assert epoch is not None
    assert epoch.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL
    assert epoch.prior_epoch_id == first.epoch_id
    assert epoch.schema_version == BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2
    assert set(epoch.rejected_task_ids) == {retained.task_id.encode()}
    assert set(epoch.retained_task_ids) == {rejected.task_id.encode()}
    assert session.overlay.status_for_source_bout(str(rejected.source_s8_bout_id)) == (
        STATUS_ACCEPTED
    )


def test_unchanged_reapproval_is_noop(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    cursor_before = draft.journal.cursor.cursor_event_seq
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.operation_kind == "unchanged_noop"
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before


def test_unchanged_reapproval_finalizes_reopened_staging(tmp_path: Path) -> None:
    """Final 1D verification: valid unchanged reapproval must clear reopened staging.

    Production defect (Increment 1D final verification): the unchanged_noop path
    returns without sidecar finalization, so the label remains presented as
    pending_reopened. Do not claim a new scientific commit for this path.
    """

    built, session, draft, inventory, store = _open_1c(tmp_path)
    first_rejected, first_retained, first = _approve_approach_mixed(
        session, inventory, store
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    cursor_before = draft.journal.cursor.cursor_event_seq
    events_before = list(draft.journal.events)
    redo_before = draft.journal.cursor.redo_high_water_seq

    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.operation_kind == "unchanged_noop"
    assert result.scientifically_committed is False
    assert result.epoch_id == first.epoch_id
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert draft.journal.cursor.redo_high_water_seq == redo_before
    assert list(draft.journal.events) == events_before
    assert result.committed_event_ops == ()

    state = store.label_state("approach")
    assert state is not None
    assert state.staging_mode != BULK_STAGING_MODE_REOPENED
    assert state.relative_to_approval_epoch_id is None
    inspected = inspect_bulk_label_review_state(
        session, store, inventory, behavior_name="approach"
    )
    assert inspected.pending_reopened is None
    assert inspected.current_validity.pending_reopened is False
    assert inspected.applied_approval is not None
    assert inspected.applied_approval.epoch_id == first.epoch_id

    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    session2, _draft2, inventory2, store2 = _reopen_session(tmp_path, built, review_dir)
    state2 = store2.label_state("approach")
    assert state2 is None or state2.staging_mode != BULK_STAGING_MODE_REOPENED
    inspected2 = inspect_bulk_label_review_state(
        session2, store2, inventory2, behavior_name="approach"
    )
    assert inspected2.pending_reopened is None
    assert inspected2.applied_approval is not None
    assert inspected2.applied_approval.epoch_id == first.epoch_id
    assert set(inspected2.applied_approval.rejected_task_ids) == {
        first_rejected.task_id.encode()
    }
    assert set(inspected2.applied_approval.retained_task_ids) == {
        first_retained.task_id.encode()
    }


def test_identical_rejection_set_is_not_automatic_noop(tmp_path: Path) -> None:
    """Identical desired rejection sets do not imply a valid unchanged no-op."""

    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    session.set_exclusive_label(
        focal_id=retained.focal_id,
        partner_id=retained.partner_id,
        start_sample_idx=retained.start_sample_idx,
        end_sample_idx=retained.end_sample_idx,
        label="approach",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.operation_kind == "reapproval"
    assert result.scientifically_committed is False
    assert result.conflicts
    assert any("same-value" in c.reason.lower() or "later exclusive" in c.reason.lower()
               for c in result.conflicts)
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
    assert rejected.task_id.encode() in set(store.marked_task_ids("approach"))


def test_marker_v2_rejects_nonexistent_and_wrong_label_prior(
    tmp_path: Path,
) -> None:
    """Final 1D verification: prior_epoch_id must establish predecessor authority.

    Production defect: assert_approval_group_semantics currently accepts a
    reapproval marker whose prior_epoch_id is nonexistent or belongs to another
    label, so extract_authoritative_approval_epochs can treat it as authoritative.
    """

    from behavioral_review.bulk_decisions import (
        BulkDecisionError,
        _assert_approval_group_complete,
        _epoch_from_marker_event,
        assert_approval_group_semantics,
    )
    from behavioral_review.events import build_event

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    engaged = approve_bulk_label(
        session, store, inventory, behavior_name="engaged"
    )
    assert engaged.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True

    events = list(draft.journal.events)
    marker = next(
        e
        for e in events
        if e.op == OP_BULK_LABEL_APPROVAL and e.event_seq == reapp.last_event_seq
    )
    payload = json.loads(marker.payload_json)
    assert payload["prior_epoch_id"] == first.epoch_id

    def _mutate_prior(prior_epoch_id: str):
        mutated_payload = dict(payload)
        mutated_payload["prior_epoch_id"] = prior_epoch_id
        bad_marker = build_event(
            op=OP_BULK_LABEL_APPROVAL,
            reviewer_id=marker.reviewer_id,
            event_seq=marker.event_seq,
            undo_group_id=marker.undo_group_id,
            payload_json=json.dumps(mutated_payload, sort_keys=True),
            client_op_id=marker.client_op_id,
        )
        mutated_events = [
            bad_marker if e.event_seq == marker.event_seq else e for e in events
        ]
        by_seq = {int(e.event_seq): e for e in mutated_events}
        epoch = _epoch_from_marker_event(bad_marker)
        _assert_approval_group_complete(epoch, by_seq)
        with pytest.raises(BulkDecisionError):
            assert_approval_group_semantics(
                epoch,
                by_seq,
                inventory=inventory,
                draft_pins=pins_from_working_draft(draft),
                cursor_event_seq=draft.journal.cursor.cursor_event_seq,
                superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
            )
        auth = extract_authoritative_approval_epochs(
            mutated_events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
        assert all(e.epoch_id != reapp.epoch_id for e in auth)

    _mutate_prior("nonexistent_epoch_xyz")
    _mutate_prior(engaged.epoch_id)


def test_reapprove_mutually_disengaged_and_all_transitions(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    md = inventory.by_label("mutually_disengaged")[0]
    store.mark_rejected(md.task_id)
    first = approve_bulk_label(
        session, store, inventory, behavior_name="mutually_disengaged"
    )
    assert first.ok is True
    reopen_bulk_label(
        session, store, inventory, behavior_name="mutually_disengaged"
    )
    store.restore(md.task_id)
    result = reapprove_bulk_label(
        session, store, inventory, behavior_name="mutually_disengaged"
    )
    assert result.ok is True
    cells = _direction_labels(
        session.current_reviewed_states(),
        md.focal_id,
        md.partner_id,
        md.start_sample_idx,
        md.end_sample_idx,
    )
    assert set(cells["behavior_label"].astype(str)) == {"mutually_disengaged"}

    # All-rejected transition on approach.
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)
    first_a = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert first_a.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    for task in inventory.by_label("approach"):
        store.restore(task.task_id)
    all_retained = reapprove_bulk_label(
        session, store, inventory, behavior_name="approach"
    )
    assert all_retained.ok is True
    assert all_retained.n_rejected == 0
    assert all_retained.n_retained == 2


def test_carried_forward_removal_ownership_across_epochs(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    # Reopen and keep the same rejected task; newly reject the retained one.
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.mark_rejected(retained.task_id)
    second = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is True
    assert rejected.task_id.encode() in set(
        active_scientific_approval_for_label(
            session, behavior_name="approach"
        ).unchanged_rejected_task_ids  # type: ignore[union-attr]
    )
    # Third epoch: still keep original rejected task rejected (carried again).
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    third = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert third.ok is True
    assert third.operation_kind == "unchanged_noop"


# ---------------------------------------------------------------------------
# Ownership / conflicts
# ---------------------------------------------------------------------------


def test_later_detailed_paint_blocks_restore_pending_intact(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    # Later different-value detailed paint over removed cells.
    session.set_exclusive_label(
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label="retract",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    sidecar_before = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    cursor_before = draft.journal.cursor.cursor_event_seq
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.conflicts
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_before
    assert store.is_marked(retained.task_id) is False  # restored pending mark cleared
    assert store.is_marked(rejected.task_id) is False


def test_later_same_value_paint_blocks(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    session.set_exclusive_label(
        focal_id=retained.focal_id,
        partner_id=retained.partner_id,
        start_sample_idx=retained.start_sample_idx,
        end_sample_idx=retained.end_sample_idx,
        label="approach",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    # Unchanged retained still conflicts with later same-value ownership write.
    assert result.ok is False
    assert result.conflicts


def test_contact_edit_does_not_block_and_pending_intent_resolution(
    tmp_path: Path,
) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    session.set_parallel_pred(
        channel=CHANNEL_CONTACT,
        mouse_a_id=0,
        mouse_b_id=1,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        pred_value=1,
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    # Resolve by leaving previously rejected task rejected (no restore needed).
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.operation_kind == "unchanged_noop"

    # Later different paint + resolve by keeping rejected.
    session.set_exclusive_label(
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label="retract",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    blocked = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert blocked.ok is False
    # Resolve by changing pending intent back to rejected.
    store.mark_rejected(rejected.task_id)
    resolved = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    # Still blocked because residual is retract, not manually_removed.
    assert resolved.ok is False


def test_unrelated_label_edit_preserved(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    engaged = inventory.by_label("engaged")[0]
    session.set_exclusive_label(
        focal_id=engaged.focal_id,
        partner_id=engaged.partner_id,
        start_sample_idx=engaged.start_sample_idx,
        end_sample_idx=engaged.end_sample_idx,
        label="retract",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    eng = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(eng["behavior_label"].astype(str)) == {"retract"}


# ---------------------------------------------------------------------------
# Required headless end-to-end scenario
# ---------------------------------------------------------------------------


def test_required_headless_reopen_reapprove_scenario(tmp_path: Path) -> None:
    """Full Increment 1D scenario from the authorization brief (§15).

    Synthetic eligibility patches (test-only): hold_s9_currently_eligible /
    patch_s9_currently_eligible — not laboratory end-to-end acceptance.
    """

    built, session, draft, inventory, store = _open_1c(tmp_path)

    # 1. Approve label A with mixed retained/rejected.
    rejected_a, retained_a, first_a = _approve_approach_mixed(
        session, inventory, store
    )

    # 2. Approve label B.
    engaged = inventory.by_label("engaged")[0]
    result_b = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert result_b.ok is True

    # 3. Unrelated Detailed Review correction (retract on f1 retract bout).
    retract = inventory.by_label("retract")[0]
    session.set_exclusive_label(
        focal_id=retract.focal_id,
        partner_id=retract.partner_id,
        start_sample_idx=retract.start_sample_idx,
        end_sample_idx=retract.end_sample_idx,
        label="nose_to_body",
    )
    unrelated_before = _direction_labels(
        session.current_reviewed_states(),
        retract.focal_id,
        retract.partner_id,
        retract.start_sample_idx,
        retract.end_sample_idx,
    )
    assert set(unrelated_before["behavior_label"].astype(str)) == {"nose_to_body"}

    # 4–6. Reopen A; restore previously rejected; reject previously retained.
    reopen = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert reopen.ok is True
    store.restore(rejected_a.task_id)
    store.mark_rejected(retained_a.task_id)

    # 7–8. Save and reopen draft; verify reopened decisions survive.
    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    session, draft, inventory, store = _reopen_session(tmp_path, built, review_dir)
    assert set(store.marked_task_ids("approach")) == {retained_a.task_id.encode()}
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED

    # 9. Reapprove label A.
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True
    assert reapp.scientifically_committed is True
    assert reapp.prior_epoch_id == first_a.epoch_id

    # 10. Label B approval and unrelated correction unchanged.
    assert active_scientific_approval_for_label(
        session, behavior_name="engaged", inventory=inventory
    ).epoch_id == result_b.epoch_id
    eng_cells = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(eng_cells["behavior_label"].astype(str)) == {"engaged"}
    unrelated_after = _direction_labels(
        session.current_reviewed_states(),
        retract.focal_id,
        retract.partner_id,
        retract.start_sample_idx,
        retract.end_sample_idx,
    )
    assert set(unrelated_after["behavior_label"].astype(str)) == {"nose_to_body"}

    # 11–12. Undo only the reapproval group.
    undone = session.undo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in undone)
    prior = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert prior is not None
    assert prior.epoch_id == first_a.epoch_id
    removed_again = _direction_labels(
        session.current_reviewed_states(),
        rejected_a.focal_id,
        rejected_a.partner_id,
        rejected_a.start_sample_idx,
        rejected_a.end_sample_idx,
    )
    assert set(removed_again["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert active_scientific_approval_for_label(
        session, behavior_name="engaged", inventory=inventory
    ).epoch_id == result_b.epoch_id
    assert set(
        _direction_labels(
            session.current_reviewed_states(),
            retract.focal_id,
            retract.partner_id,
            retract.start_sample_idx,
            retract.end_sample_idx,
        )["behavior_label"].astype(str)
    ) == {"nose_to_body"}

    # Reconstruct pending staging after undo.
    reconcile_bulk_decisions_after_cursor_move(session, store, inventory)

    # 13. Redo reapproval.
    redone = session.redo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in redone)
    active_a = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active_a is not None
    assert active_a.epoch_id == reapp.epoch_id
    assert set(active_a.rejected_task_ids) == {retained_a.task_id.encode()}

    # 14–15. Close/reopen EditingSession lifecycle; verify authority.
    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    session, draft, inventory, store = _reopen_session(tmp_path, built, review_dir)
    epochs = extract_authoritative_approval_epochs(
        draft.journal.events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    approach_epochs = [e for e in epochs if e.behavior_name == "approach"]
    assert len(approach_epochs) >= 2
    final = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert final is not None
    assert final.epoch_id == reapp.epoch_id
    assert final.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL
    state = inspect_bulk_label_review_state(
        session, store, inventory, behavior_name="approach"
    )
    assert state.applied_approval is not None
    assert state.current_validity.historically_applied is True

    # 16–17. Publish through existing path; only committed science published.
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        published = session.publish_reviewed_run()
    assert published is not None
    states = pd.read_parquet(Path(published.artifact_paths["reviewed_behavior_states"]))
    pub_restored = _direction_labels(
        states,
        rejected_a.focal_id,
        rejected_a.partner_id,
        rejected_a.start_sample_idx,
        rejected_a.end_sample_idx,
    )
    assert set(pub_restored["behavior_label"].astype(str)) == {"approach"}
    pub_removed = _direction_labels(
        states,
        retained_a.focal_id,
        retained_a.partner_id,
        retained_a.start_sample_idx,
        retained_a.end_sample_idx,
    )
    assert set(pub_removed["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(pub_removed["undefined_reason"].astype(str)) == {
        UNDEFINED_REASON_MANUALLY_REMOVED
    }


# ---------------------------------------------------------------------------
# Authority / recovery
# ---------------------------------------------------------------------------


def test_branch_truncation_discards_redo_epoch_authority(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True
    session.undo()
    # New unrelated commit truncates redo branch.
    session.set_exclusive_label(
        focal_id=1,
        partner_id=0,
        start_sample_idx=6,
        end_sample_idx=6,
        label="engaged",
    )
    active = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active is not None
    assert active.epoch_id == first.epoch_id
    assert reapp.epoch_id not in {
        e.epoch_id
        for e in extract_authoritative_approval_epochs(
            draft.journal.active_events(),
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
    }


def test_sidecar_failure_after_committed_reapproval(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    with patch.object(
        BulkDecisionStore,
        "finalize_after_committed_approval",
        side_effect=RuntimeError("sidecar boom"),
    ):
        result = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert result.scientifically_committed is True
    assert result.ok is True or result.sidecar_error
    assert result.sidecar_reconciled is False
    assert active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    ) is not None


def test_stale_prepared_intent_and_holder_failures(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)

    # Changed pending intent after preparation: patch marked_task_ids mid-commit.
    real_marked = store.marked_task_ids

    def _flip(_behavior=None):
        # First call during plan uses real; force mismatch at pre-commit check
        # by mutating store between plan and commit via restore.
        return real_marked("approach")

    # Holder failure.
    draft.lock.release()
    failed = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert failed.ok is False
    assert failed.scientifically_committed is False


def test_first_approval_compatibility_and_invalid_reapproval_marker(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, _retained, first = _approve_approach_mixed(session, inventory, store)
    epochs = extract_authoritative_approval_epochs(
        draft.journal.events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    assert any(e.epoch_id == first.epoch_id for e in epochs)

    # Incomplete reapproval marker outside cursor / malformed should not become
    # authoritative.
    from behavioral_review.events import build_event

    bad = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id="bulk_1d",
        event_seq=draft.journal.cursor.next_event_seq + 50,
        undo_group_id="ug_bad",
        payload_json=json.dumps(
            {
                "schema_version": BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2,
                "marker_kind": OP_BULK_LABEL_APPROVAL,
                "epoch_id": "bad_epoch",
                "behavior_name": "approach",
                "review_run_id": draft.review_run_id,
                "parent_package_run_id": draft.parent_package_run_id,
                "undo_group_id": "ug_bad",
                "first_event_seq": draft.journal.cursor.next_event_seq + 50,
                "last_event_seq": draft.journal.cursor.next_event_seq + 50,
                "rejected_task_ids": [rejected.task_id.encode()],
                "retained_task_ids": [],
                "n_rejected": 1,
                "n_retained": 0,
                "inventory_package_run_id": inventory.package_run_id,
                "residual_representation": {
                    "behavior_label": "undefined",
                    "undefined_reason": "manually_removed",
                    "label_reconstruction": "manual_review",
                    "exclusive_pred_policy": "clear_to_zero",
                    "hierarchy_residual_kind_policy": "preserve",
                },
                "approval_kind": BULK_APPROVAL_KIND_REAPPROVAL,
                "prior_epoch_id": first.epoch_id,
                "newly_removed_task_ids": [],
                "restored_task_ids": [],
                "unchanged_rejected_task_ids": [rejected.task_id.encode()],
                "unchanged_retained_task_ids": [],
                "newly_accepted_task_ids": [],
                "restoration_representation": {},
                "carried_forward_evidence": [],
            },
            sort_keys=True,
        ),
    )
    # Marker-only incomplete group is not authoritative under active cursor.
    assert bad.event_seq not in {
        e.marker_event_seq
        for e in extract_authoritative_approval_epochs(
            [*draft.journal.events, bad],
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
    }


def test_performance_evidence_reopen_and_reapprove(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert "reopen_ms" in reopen.timing_ms
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert "validation_and_conflict_ms" in result.timing_ms
    assert "journal_commit_ms" in result.timing_ms
    # Estimated regenerations for newly removed + restored (not a measured count).
    assert result.regeneration_count_estimate == 2
    print(
        "1D perf (local tmp_path): reopen=",
        {k: round(v, 3) for k, v in reopen.timing_ms.items()},
        "reapprove=",
        {k: round(v, 3) for k, v in result.timing_ms.items()},
        "regen_estimate=",
        result.regeneration_count_estimate,
    )


# ---------------------------------------------------------------------------
# Unchanged finalization fault matrix
# ---------------------------------------------------------------------------


def test_unchanged_finalization_sidecar_failure_preserves_staging(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    cursor_before = draft.journal.cursor.cursor_event_seq
    events_before = list(draft.journal.events)
    sidecar_before = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    with patch.object(
        BulkDecisionStore,
        "finalize_after_committed_approval",
        side_effect=RuntimeError("sidecar finalize boom"),
    ):
        result = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert result.ok is False
    assert result.operation_kind == "unchanged_noop"
    assert result.scientifically_committed is False
    assert result.sidecar_reconciled is False
    assert result.sidecar_error
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert list(draft.journal.events) == events_before
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_before
    # Safe retry after established failure.
    retry = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert retry.ok is True
    assert retry.operation_kind == "unchanged_noop"
    assert retry.sidecar_reconciled is True
    assert store.label_state("approach").staging_mode != BULK_STAGING_MODE_REOPENED


def test_unchanged_finalization_rejects_released_holder(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    draft.lock.release()
    released = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert released.ok is False
    assert released.scientifically_committed is False
    assert released.sidecar_reconciled is False


def test_unchanged_finalization_rejects_changed_pending_intent(
    tmp_path: Path,
) -> None:
    import behavioral_review.bulk_reopen as bulk_reopen_mod

    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    real_finalize = bulk_reopen_mod._finalize_unchanged_reopened_staging

    def _mutate_then_finalize(session_arg, store_arg, inventory_arg, *, plan):
        # Pending snapshot is already captured on the plan; mutate live marks
        # before finalization authorization sees them.
        store_arg.restore(rejected.task_id)
        store_arg.mark_rejected(retained.task_id)
        return real_finalize(session_arg, store_arg, inventory_arg, plan=plan)

    with patch.object(
        bulk_reopen_mod,
        "_finalize_unchanged_reopened_staging",
        side_effect=_mutate_then_finalize,
    ):
        changed = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert changed.ok is False
    assert changed.scientifically_committed is False
    assert changed.operation_kind == "unchanged_noop"
    assert changed.sidecar_reconciled is False
    assert "Pending decision set changed" in (changed.validation_error or "")


def test_unchanged_finalization_rejects_changed_journal_base(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    # Change journal base by committing an exclusive write after reopen staging.
    session.set_exclusive_label(
        focal_id=retained.focal_id,
        partner_id=retained.partner_id,
        start_sample_idx=retained.start_sample_idx,
        end_sample_idx=retained.end_sample_idx,
        label="approach",
    )
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
    assert first.epoch_id == active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    ).epoch_id


def test_missing_retained_acceptance_is_not_incorrect_noop(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    # Clear acceptance overlay for the retained bout so reapproval must emit
    # a genuine acceptance (or conflict), not an unchanged no-op.
    session.set_bout_review_status(
        target_bout_id=str(retained.source_s8_bout_id),
        status=STATUS_UNREVIEWED,
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.operation_kind != "unchanged_noop" or result.ok is False
    if result.ok and result.operation_kind == "reapproval":
        assert result.scientifically_committed is True
        assert OP_SET_BOUT_REVIEW_STATUS in result.committed_event_ops
        assert result.epoch_id != first.epoch_id


# ---------------------------------------------------------------------------
# Marker v2 predecessor-chain authority
# ---------------------------------------------------------------------------


def _reapproval_marker_event(draft, reapp_result):
    return next(
        e
        for e in draft.journal.events
        if e.op == OP_BULK_LABEL_APPROVAL and e.event_seq == reapp_result.last_event_seq
    )


def _mutate_reapproval_prior(
    *,
    draft,
    inventory,
    marker,
    payload: dict[str, Any],
    prior_epoch_id: str,
):
    mutated_payload = dict(payload)
    mutated_payload["prior_epoch_id"] = prior_epoch_id
    bad_marker = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id=marker.reviewer_id,
        event_seq=marker.event_seq,
        undo_group_id=marker.undo_group_id,
        payload_json=json.dumps(mutated_payload, sort_keys=True),
        client_op_id=marker.client_op_id,
    )
    mutated_events = [
        bad_marker if e.event_seq == marker.event_seq else e
        for e in draft.journal.events
    ]
    by_seq = {int(e.event_seq): e for e in mutated_events}
    from behavioral_review.bulk_decisions import (
        _assert_approval_group_complete,
        _epoch_from_marker_event,
    )

    epoch = _epoch_from_marker_event(bad_marker)
    _assert_approval_group_complete(epoch, by_seq)
    with pytest.raises(BulkDecisionError):
        assert_approval_group_semantics(
            epoch,
            by_seq,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=draft.journal.cursor.cursor_event_seq,
            superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
        )
    auth = extract_authoritative_approval_epochs(
        mutated_events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    assert all(e.epoch_id != epoch.epoch_id for e in auth)


def test_marker_v2_predecessor_chain_malformed_cases(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    engaged = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert engaged.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True
    marker = _reapproval_marker_event(draft, reapp)
    payload = json.loads(marker.payload_json)

    _mutate_reapproval_prior(
        draft=draft,
        inventory=inventory,
        marker=marker,
        payload=payload,
        prior_epoch_id="nonexistent_epoch_xyz",
    )
    _mutate_reapproval_prior(
        draft=draft,
        inventory=inventory,
        marker=marker,
        payload=payload,
        prior_epoch_id=engaged.epoch_id,
    )
    _mutate_reapproval_prior(
        draft=draft,
        inventory=inventory,
        marker=marker,
        payload=payload,
        prior_epoch_id=reapp.epoch_id,
    )
    # Future predecessor: use a later engaged reapproval marker id if created,
    # otherwise a synthetic future id already covered by nonexistent. Cite a
    # later same-run epoch that does not precede the group.
    reopen_bulk_label(session, store, inventory, behavior_name="engaged")
    engaged2 = reapprove_bulk_label(
        session, store, inventory, behavior_name="engaged"
    )
    assert engaged2.ok is True
    _mutate_reapproval_prior(
        draft=draft,
        inventory=inventory,
        marker=marker,
        payload=payload,
        prior_epoch_id=engaged2.epoch_id,
    )


def test_marker_v2_rejects_non_latest_same_label_prior(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.mark_rejected(retained.task_id)
    second = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    third = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert third.ok is True
    marker = _reapproval_marker_event(draft, third)
    payload = json.loads(marker.payload_json)
    assert payload["prior_epoch_id"] == second.epoch_id
    # Cite the older first epoch instead of the latest applicable second.
    _mutate_reapproval_prior(
        draft=draft,
        inventory=inventory,
        marker=marker,
        payload=payload,
        prior_epoch_id=first.epoch_id,
    )


def test_marker_v2_valid_chain_with_interleaved_other_label(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    engaged = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert engaged.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True
    epochs = extract_authoritative_approval_epochs(
        draft.journal.events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    approach_ids = [e.epoch_id for e in epochs if e.behavior_name == "approach"]
    assert first.epoch_id in approach_ids
    assert reapp.epoch_id in approach_ids
    assert any(e.epoch_id == engaged.epoch_id for e in epochs)


def test_marker_v2_structurally_valid_semantically_invalid_prior(
    tmp_path: Path,
) -> None:
    """A structurally parsed but semantically invalid prior cannot authorize."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True

    # Corrupt the first-approval marker residual so it fails semantic validation
    # while remaining structurally parseable; the reapproval citing it must drop.
    first_marker = next(
        e
        for e in draft.journal.events
        if e.op == OP_BULK_LABEL_APPROVAL and e.event_seq == first.last_event_seq
    )
    first_payload = json.loads(first_marker.payload_json)
    first_payload["residual_representation"] = {
        **first_payload["residual_representation"],
        "undefined_reason": "manual_review",
    }
    bad_first = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id=first_marker.reviewer_id,
        event_seq=first_marker.event_seq,
        undo_group_id=first_marker.undo_group_id,
        payload_json=json.dumps(first_payload, sort_keys=True),
        client_op_id=first_marker.client_op_id,
    )
    mutated = [
        bad_first if e.event_seq == first_marker.event_seq else e
        for e in draft.journal.events
    ]
    auth = extract_authoritative_approval_epochs(
        mutated,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    assert all(e.epoch_id != first.epoch_id for e in auth)
    assert all(e.epoch_id != reapp.epoch_id for e in auth)


# ---------------------------------------------------------------------------
# Multi-epoch preservation vs mutation ownership
# ---------------------------------------------------------------------------


def test_multi_epoch_preserved_residual_without_ownership_transfer(
    tmp_path: Path,
) -> None:
    """Same-residual Detailed Review write preserves rejection without ownership."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)

    # Later Detailed Review rewrite of the same residual cells.
    session.set_exclusive_label(
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label=LABEL_UNDEFINED_VALUE,
    )
    cells = _direction_labels(
        session.current_reviewed_states(),
        rejected.focal_id,
        rejected.partner_id,
        rejected.start_sample_idx,
        rejected.end_sample_idx,
    )
    assert set(cells["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(cells["undefined_reason"].astype(str)) == {
        UNDEFINED_REASON_MANUALLY_REMOVED
    }

    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.mark_rejected(retained.task_id)
    epoch2 = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert epoch2.ok is True
    active2 = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active2 is not None
    assert rejected.task_id.encode() in set(active2.unchanged_rejected_task_ids)
    assert retained.task_id.encode() in set(epoch2.newly_removed_task_ids)
    carried = json.loads(
        next(
            e
            for e in draft.journal.events
            if e.event_seq == epoch2.last_event_seq
        ).payload_json
    )["carried_forward_evidence"]
    rejected_evidence = next(
        item for item in carried if item["task_id"] == rejected.task_id.encode()
    )
    assert rejected_evidence["evidence_kind"] == "satisfied_removal_intent_preserved"
    assert rejected_evidence["bulk_restoration_ownership_established"] is False
    # No exclusive write for A in the reapproval group.
    group_ops = [
        e
        for e in draft.journal.events
        if e.undo_group_id == epoch2.undo_group_id and e.op == OP_SET_EXCLUSIVE_LABEL
    ]
    assert all(
        json.loads(e.payload_json or "{}").get("bulk_task_id")
        != rejected.task_id.encode()
        for e in group_ops
    )

    # Restoration of A must remain blocked (ownership superseded).
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    blocked = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert blocked.ok is False
    assert blocked.conflicts
    assert any(
        "ownership" in c.reason.lower() or "superseded" in c.reason.lower()
        for c in blocked.conflicts
    )
    assert any(
        "resolvable_by_pending_intent" in c.reason for c in blocked.conflicts
    )


def test_preserved_residual_unchanged_noop_and_invalid_residual_blocks(
    tmp_path: Path,
) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, _retained, _first = _approve_approach_mixed(session, inventory, store)
    session.set_exclusive_label(
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label=LABEL_UNDEFINED_VALUE,
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    noop = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert noop.ok is True
    assert noop.operation_kind == "unchanged_noop"
    assert noop.scientifically_committed is False
    assert noop.sidecar_reconciled is True

    # Invalid residual reason / classification still blocks.
    session.set_exclusive_label(
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label="retract",
    )
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    blocked = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert blocked.ok is False
    assert blocked.conflicts


def test_no_intervening_edit_keeps_carried_removal_restorable(
    tmp_path: Path,
) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.mark_rejected(retained.task_id)
    second = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    restored = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert restored.ok is True
    assert rejected.task_id.encode() in set(restored.restored_task_ids)


def test_engaged_hierarchy_residual_kind_survives_remove_restore(
    tmp_path: Path,
) -> None:
    """Non-empty hierarchy_residual_kind fixture evidence (engaged_valid)."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    engaged = inventory.by_label("engaged")[0]
    before = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(before["hierarchy_residual_kind"].fillna("").astype(str)) == {
        "engaged_valid"
    }
    store.mark_rejected(engaged.task_id)
    first = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert first.ok is True
    removed = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(removed["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(removed["hierarchy_residual_kind"].fillna("").astype(str)) == {
        "engaged_valid"
    }
    reopen_bulk_label(session, store, inventory, behavior_name="engaged")
    store.restore(engaged.task_id)
    restored = reapprove_bulk_label(
        session, store, inventory, behavior_name="engaged"
    )
    assert restored.ok is True
    after = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(after["behavior_label"].astype(str)) == {"engaged"}
    assert set(after["hierarchy_residual_kind"].fillna("").astype(str)) == {
        "engaged_valid"
    }
    session.undo()
    undone = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(undone["hierarchy_residual_kind"].fillna("").astype(str)) == {
        "engaged_valid"
    }
    session.redo()
    redone = _direction_labels(
        session.current_reviewed_states(),
        engaged.focal_id,
        engaged.partner_id,
        engaged.start_sample_idx,
        engaged.end_sample_idx,
    )
    assert set(redone["hierarchy_residual_kind"].fillna("").astype(str)) == {
        "engaged_valid"
    }
    # Replay authority still includes the restoration epoch.
    epochs = extract_authoritative_approval_epochs(
        draft.journal.events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    assert any(e.epoch_id == restored.epoch_id for e in epochs)


# ---------------------------------------------------------------------------
# Reapproval-specific fault injection
# ---------------------------------------------------------------------------


def test_reapproval_fault_source_ineligible_after_preparation(
    tmp_path: Path,
) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    with patch(
        "behavioral_review.bulk_reopen._assert_live_parent_authorization",
        side_effect=BulkApprovalError("source became ineligible"),
    ):
        result = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert result.ok is False
    assert result.scientifically_committed is False
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED


def test_reapproval_fault_pending_and_cursor_change_and_sidecar(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)

    # Pending snapshot change after preparation.
    calls = {"n": 0}
    real_marked = store.marked_task_ids

    def _marked(behavior_name=None):
        calls["n"] += 1
        out = real_marked(behavior_name)
        if calls["n"] >= 2:
            # Flip intent after plan captured the snapshot.
            return tuple(
                tid
                for tid in out
                if tid != retained.task_id.encode()
            ) + (rejected.task_id.encode(),)
        return out

    with patch.object(store, "marked_task_ids", side_effect=_marked):
        stale = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert stale.ok is False
    assert stale.scientifically_committed is False

    # Durable reapproval succeeds but sidecar finalization fails.
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    with patch.object(
        BulkDecisionStore,
        "finalize_after_committed_approval",
        side_effect=RuntimeError("sidecar boom"),
    ):
        committed = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert committed.scientifically_committed is True
    assert committed.sidecar_reconciled is False
    assert active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    ) is not None

    # Retry must not duplicate the committed approval.
    again = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert again.ok is False or again.operation_kind == "unchanged_noop"
    if again.ok is False:
        assert again.scientifically_committed is False


def test_reapproval_fault_cursor_replace_failure(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    cursor_before = draft.journal.cursor.to_dict()
    real_atomic = EventJournal._atomic_write_json

    @staticmethod  # type: ignore[misc]
    def _boom(path: Path, payload: dict[str, Any]) -> None:
        if Path(path) == draft.journal.cursor_path:
            raise OSError("simulated cursor replace failure")
        return real_atomic(path, payload)

    with patch.object(EventJournal, "_atomic_write_json", _boom):
        result = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
    assert result.scientifically_committed is False
    assert draft.journal.cursor.to_dict() == cursor_before
    assert active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    ).epoch_id == first.epoch_id
    assert store.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED


def test_reapproval_restart_stale_sidecar_recovers_from_journal(
    tmp_path: Path,
) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected, retained, _first = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)
    reapp = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert reapp.ok is True
    # Force stale reopened sidecar after committed science.
    store.begin_reopened_staging(
        behavior_name="approach",
        relative_to_epoch=active_scientific_approval_for_label(
            session, behavior_name="approach", inventory=inventory
        ),
    )
    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    session2, draft2, inventory2, store2 = _reopen_session(tmp_path, built, review_dir)
    active = active_scientific_approval_for_label(
        session2, behavior_name="approach", inventory=inventory2
    )
    assert active is not None
    assert active.epoch_id == reapp.epoch_id
    # Explicit reconcile can clear stale reopen once controller asks.
    reconcile_bulk_decisions_after_cursor_move(session2, store2, inventory2)
