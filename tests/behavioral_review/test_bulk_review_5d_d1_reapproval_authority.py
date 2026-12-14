"""Sprint 5D — D1 reapproval carried_forward_evidence / authority regressions.

Reproduces the genuine Session E structural failure: reapproval with multiple
unchanged retained tasks plus compensating mutations must emit unique
carried_forward_evidence and become the authoritative active epoch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from behavioral_review.bulk_apply import (
    active_scientific_approval_for_label,
    approve_bulk_label,
)
from behavioral_review.bulk_decisions import (
    BulkDecisionStore,
    extract_authoritative_approval_epochs,
    pins_from_working_draft,
)
from behavioral_review.bulk_reopen import (
    reapprove_bulk_label,
    reconcile_bulk_decisions_after_cursor_move,
    reopen_bulk_label,
)
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_APPROVAL_KIND_REAPPROVAL,
    OP_BULK_LABEL_APPROVAL,
)
from behavioral_review.editing import open_editing_session
from tests.behavioral_review._bulk_1e_fixtures import open_scaled_bulk_session
from tests.behavioral_review._fixtures import (
    hold_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)


@pytest.fixture(autouse=True)
def _cleanup_5d_eligibility_patches() -> Any:
    yield
    release_held_s9_eligibility_patches()


def _marker_payload(draft, event_seq: int) -> dict[str, Any]:
    event = next(e for e in draft.journal.events if int(e.event_seq) == int(event_seq))
    assert event.op == OP_BULK_LABEL_APPROVAL
    return json.loads(event.payload_json)


def _assert_unique_carried_forward(payload: dict[str, Any]) -> list[dict[str, Any]]:
    carried = payload.get("carried_forward_evidence")
    assert isinstance(carried, list)
    ids = [str(item.get("task_id") or "") for item in carried]
    assert all(ids), "carried_forward_evidence items require task_id"
    assert len(ids) == len(set(ids)), (
        f"duplicate carried_forward_evidence task identities: "
        f"{len(ids)} items / {len(set(ids))} unique"
    )
    expected = set(payload.get("unchanged_rejected_task_ids") or []) | set(
        payload.get("unchanged_retained_task_ids") or []
    )
    assert set(ids) == expected
    return carried


def _approve_then_mixed_reapprove(
    session,
    inventory,
    store,
    *,
    n_initial_reject: int = 2,
):
    """First-approve with mixed reject/retain, then reapprove with restore+remove.

    Leaves multiple unchanged retained tasks — the D1 structural condition.
    """

    tasks = list(inventory.by_label("approach"))
    assert len(tasks) >= n_initial_reject + 3
    initial_rejected = tasks[:n_initial_reject]
    for task in initial_rejected:
        store.mark_rejected(task.task_id)
    first = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert first.ok is True
    assert first.scientifically_committed is True

    reopen = reopen_bulk_label(session, store, inventory, behavior_name="approach")
    assert reopen.ok is True
    restore_task = initial_rejected[0]
    keep_rejected = initial_rejected[1:]
    newly_remove = next(
        t for t in tasks[n_initial_reject:] if t.task_id != restore_task.task_id
    )
    store.restore(restore_task.task_id)
    store.mark_rejected(newly_remove.task_id)
    # keep_rejected remain marked from reopen staging
    for task in keep_rejected:
        assert store.is_marked(task.task_id)

    result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    return first, result, restore_task, newly_remove, keep_rejected


def test_d1_minimal_reapproval_unique_carried_forward_and_authority(
    tmp_path: Path,
) -> None:
    """Minimal fixture: several unchanged retained + restore/remove reapproval."""

    _built, session, draft, inventory, store = open_scaled_bulk_session(
        tmp_path,
        n_approach_tasks_per_focal=3,
        bout_len=2,
    )
    first, result, _restore, _newly, _keep = _approve_then_mixed_reapprove(
        session, inventory, store, n_initial_reject=2
    )
    assert result.ok is True, result.validation_error
    assert result.scientifically_committed is True
    assert result.operation_kind == "reapproval"
    assert result.epoch_id is not None
    assert result.epoch_id != first.epoch_id

    payload = _marker_payload(draft, int(result.last_event_seq))
    assert payload["approval_kind"] == BULK_APPROVAL_KIND_REAPPROVAL
    unchanged_retained = list(payload.get("unchanged_retained_task_ids") or [])
    assert len(unchanged_retained) >= 2
    carried = _assert_unique_carried_forward(payload)
    retained_kinds = {
        item["evidence_kind"]
        for item in carried
        if item.get("decision") == "retained"
    }
    assert retained_kinds <= {
        "unchanged_classification_valid",
        "prior_acceptance_still_valid",
    }
    # Happy path with still-valid prior acceptance should prefer the stronger claim.
    assert "prior_acceptance_still_valid" in retained_kinds

    auth = extract_authoritative_approval_epochs(
        draft.journal.events,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=draft.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft.journal.cursor.superseded_event_seqs,
    )
    assert any(e.epoch_id == result.epoch_id for e in auth)
    active = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active is not None
    assert active.epoch_id == result.epoch_id
    assert active.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL


def test_d1_larger_inventory_reapproval_authority(tmp_path: Path) -> None:
    """Representative larger inventory reflecting Session E-scale unchanged retained."""

    _built, session, draft, inventory, store = open_scaled_bulk_session(
        tmp_path,
        n_approach_tasks_per_focal=25,
        bout_len=2,
    )
    tasks = inventory.by_label("approach")
    assert len(tasks) == 50
    first, result, _restore, _newly, _keep = _approve_then_mixed_reapprove(
        session, inventory, store, n_initial_reject=3
    )
    assert result.ok is True, result.validation_error
    payload = _marker_payload(draft, int(result.last_event_seq))
    unchanged_retained = list(payload.get("unchanged_retained_task_ids") or [])
    assert len(unchanged_retained) >= 40
    carried = _assert_unique_carried_forward(payload)
    assert len(carried) == len(unchanged_retained) + len(
        payload.get("unchanged_rejected_task_ids") or []
    )

    active = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active is not None
    assert active.epoch_id == result.epoch_id
    assert active.epoch_id != first.epoch_id


def test_d1_precommit_rejects_duplicate_carried_forward_before_commit(
    tmp_path: Path,
) -> None:
    """Malformed candidate carried_forward_evidence must fail before journal commit."""

    _built, session, draft, inventory, store = open_scaled_bulk_session(
        tmp_path,
        n_approach_tasks_per_focal=3,
        bout_len=2,
    )
    tasks = list(inventory.by_label("approach"))
    for task in tasks[:2]:
        store.mark_rejected(task.task_id)
    first = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert first.ok is True
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    store.restore(tasks[0].task_id)
    store.mark_rejected(tasks[2].task_id)

    cursor_before = int(draft.journal.cursor.cursor_event_seq)
    next_before = int(draft.journal.cursor.next_event_seq)
    redo_before = int(draft.journal.cursor.redo_high_water_seq)
    n_events_before = len(draft.journal.events)
    pending_before = set(store.marked_task_ids("approach"))
    states_before = session.current_reviewed_states().copy()

    from dataclasses import replace

    from behavioral_review import bulk_reopen as bulk_reopen_mod

    real_build = bulk_reopen_mod.build_reapproval_marker_payload

    def _duplicate_carried(*args: Any, **kwargs: Any):
        payload = real_build(*args, **kwargs)
        carried = [dict(item) for item in payload.carried_forward_evidence]
        retained_item = next(
            (item for item in carried if item.get("decision") == "retained"),
            None,
        )
        if retained_item is not None:
            dup = dict(retained_item)
            dup["evidence_kind"] = (
                "prior_acceptance_still_valid"
                if dup.get("evidence_kind") == "unchanged_classification_valid"
                else "unchanged_classification_valid"
            )
            carried.append(dup)
        elif carried:
            carried.append(dict(carried[0]))
        return replace(payload, carried_forward_evidence=tuple(carried))

    with patch.object(
        bulk_reopen_mod, "build_reapproval_marker_payload", side_effect=_duplicate_carried
    ):
        failed = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )

    assert failed.ok is False
    assert failed.scientifically_committed is False
    assert failed.validation_error is not None
    assert "semantic authority" in failed.validation_error.lower() or (
        "carried_forward" in failed.validation_error.lower()
        or "duplicated" in failed.validation_error.lower()
    )
    assert int(draft.journal.cursor.cursor_event_seq) == cursor_before
    assert int(draft.journal.cursor.next_event_seq) == next_before
    assert int(draft.journal.cursor.redo_high_water_seq) == redo_before
    assert len(draft.journal.events) == n_events_before
    assert set(store.marked_task_ids("approach")) == pending_before
    active = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active is not None
    assert active.epoch_id == first.epoch_id
    import pandas as pd

    pd.testing.assert_frame_equal(
        session.current_reviewed_states().reset_index(drop=True),
        states_before.reset_index(drop=True),
    )


def test_d1_successful_reapproval_undo_redo_reopen_replay(tmp_path: Path) -> None:
    """Lifecycle: authority after commit, undo, redo, draft reopen, and replay."""

    built, session, draft, inventory, store = open_scaled_bulk_session(
        tmp_path,
        n_approach_tasks_per_focal=3,
        bout_len=2,
    )
    first, result, _restore, _newly, _keep = _approve_then_mixed_reapprove(
        session, inventory, store, n_initial_reject=2
    )
    assert result.ok is True
    reapp_epoch = result.epoch_id
    assert reapp_epoch is not None

    active = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert active is not None and active.epoch_id == reapp_epoch

    session.undo()
    reconcile_bulk_decisions_after_cursor_move(session, store, inventory)
    after_undo = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert after_undo is not None
    assert after_undo.epoch_id == first.epoch_id

    session.redo()
    reconcile_bulk_decisions_after_cursor_move(session, store, inventory)
    after_redo = active_scientific_approval_for_label(
        session, behavior_name="approach", inventory=inventory
    )
    assert after_redo is not None
    assert after_redo.epoch_id == reapp_epoch

    review_run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    hold_s9_currently_eligible(source_s8_run_id=built["s8_run_id"])
    session2 = open_editing_session(
        built["package_dir"],
        require_video=False,
        require_s8_states=True,
    )
    session2.enter_editing_mode("bulk_5d_d1")
    draft2 = session2.open_draft(review_run_dir)
    inventory2 = build_bulk_task_inventory(
        session2.inspection.source.behavior_bouts,
        package_run_id=draft2.parent_package_run_id,
        package_dir=built["package_dir"],
    )
    store2 = BulkDecisionStore.open_for_draft(draft2, inventory2)
    after_reopen = active_scientific_approval_for_label(
        session2, behavior_name="approach", inventory=inventory2
    )
    assert after_reopen is not None
    assert after_reopen.epoch_id == reapp_epoch
    auth = extract_authoritative_approval_epochs(
        draft2.journal.events,
        inventory=inventory2,
        draft_pins=pins_from_working_draft(draft2),
        cursor_event_seq=draft2.journal.cursor.cursor_event_seq,
        superseded_event_seqs=draft2.journal.cursor.superseded_event_seqs,
    )
    assert any(e.epoch_id == reapp_epoch for e in auth)
    _assert_unique_carried_forward(
        _marker_payload(draft2, int(after_reopen.marker_event_seq))
    )
    del store2
