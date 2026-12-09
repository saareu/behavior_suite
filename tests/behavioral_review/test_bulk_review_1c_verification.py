"""Increment 1C final architectural verification (focused gates).

These tests document required production semantics for integration review.
Failures that assert INTEGRATION BLOCKER indicate withheld integration authority.
"""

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
    AuthoritativeApprovalEpoch,
    _assert_approval_group_complete,
    decisions_sidecar_path,
    extract_authoritative_approval_epochs,
)
from behavioral_review.contracts import (
    CHANNEL_EXCLUSIVE,
    CORRECTION_EVENTS_FILENAME,
    JOURNAL_CURSOR_FILENAME,
    LABEL_RECONSTRUCTION_MANUAL,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    STATUS_ACCEPTED,
    STATUS_REJECTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
)
from behavioral_review.editing import open_editing_session
from behavioral_review.events import build_event
from behavioral_review.locks import WriterLockInfo
from project.file_digest import sha256_file
from results_packaging.publication import ProvenanceError
from tests.behavioral_review._fixtures import (
    patch_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)
from tests.behavioral_review.test_bulk_review_1c import (
    _direction_labels,
    _open_1c,
)


@pytest.fixture(autouse=True)
def _cleanup_1c_verification_eligibility_patches() -> Any:
    yield
    release_held_s9_eligibility_patches()

# ---------------------------------------------------------------------------
# 1. Live-source eligibility / stale-parent blocking
# ---------------------------------------------------------------------------


def test_fresh_s9_eligibility_failure_must_block_approval(tmp_path: Path) -> None:
    """Production must not filter live 'current eligibility failed' mismatches."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected = inventory.by_label("approach")[0]
    store.mark_rejected(rejected.task_id)
    cursor_before = draft.journal.cursor.cursor_event_seq
    sidecar_text = decisions_sidecar_path(draft).read_text(encoding="utf-8")

    with (
        patch(
            "behavioral_review.eligibility.validate_s9_run_for_downstream",
            side_effect=ProvenanceError("genuine live stale-parent failure"),
        ),
        patch(
            "behavioral_review.eligibility.is_s9_run_eligible_for_downstream",
            return_value=False,
        ),
    ):
        result = approve_bulk_label(
            session, store, inventory, behavior_name="approach"
        )

    assert result.ok is False, (
        "INTEGRATION BLOCKER: production filtered a live eligibility failure "
        f"and reported ok={result.ok} scientifically_committed="
        f"{result.scientifically_committed} error={result.validation_error!r}"
    )
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_text
    assert store.is_marked(rejected.task_id) is True
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None


def test_live_s8_states_digest_drift_blocks_approval(tmp_path: Path) -> None:
    """Live S8 states rehash mismatch must block before scientific commit."""

    built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected = inventory.by_label("approach")[0]
    store.mark_rejected(rejected.task_id)
    cursor_before = draft.journal.cursor.cursor_event_seq
    sidecar_text = decisions_sidecar_path(draft).read_text(encoding="utf-8")

    states_path = session.inspection.source.source_s8.states_path
    assert states_path is not None and states_path.is_file()
    states = pd.read_parquet(states_path).copy()
    if "behavior_label" in states.columns:
        states.loc[states.index[0], "behavior_label"] = "engaged"
    else:
        states["__drift__"] = 1
    states.to_parquet(states_path, index=False)
    assert sha256_file(states_path) != draft.working_manifest.get(
        "source_s8_states_sha256_recorded"
    )

    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    err = (result.validation_error or "").lower()
    assert any(token in err for token in ("digest", "pin", "mismatch", "drift"))
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_text
    assert store.is_marked(rejected.task_id) is True
    _ = built


# ---------------------------------------------------------------------------
# 2. Authoritative marker semantic binding
# ---------------------------------------------------------------------------


def test_count_matched_unrelated_events_must_not_establish_authority() -> None:
    """Marker authority requires semantic binding, not mere operation counts."""

    undo = "ug_fake"
    rejected_id = "pkg__approach__0__1__10__20"
    retained_id = "pkg__approach__1__0__30__40"
    marker_payload = {
        "schema_version": "behavioral_review_bulk_label_approval_marker_v1",
        "marker_kind": "bulk_label_approval",
        "op": OP_BULK_LABEL_APPROVAL,
        "epoch_id": "epoch_fake",
        "behavior_name": "approach",
        "review_run_id": "review_x",
        "parent_package_run_id": "pkg",
        "undo_group_id": undo,
        "first_event_seq": 1,
        "last_event_seq": 3,
        "rejected_task_ids": [rejected_id],
        "retained_task_ids": [retained_id],
        "n_rejected": 1,
        "n_retained": 1,
        "inventory_package_run_id": "pkg",
        "residual_representation": {
            "behavior_label": "undefined",
            "undefined_reason": "manually_removed",
            "label_reconstruction": "manual_review",
        },
    }
    removal = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="v",
        event_seq=1,
        undo_group_id=undo,
        channel=CHANNEL_EXCLUSIVE,
        focal_id=9,
        partner_id=8,
        start_sample_idx=0,
        end_sample_idx=1,
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(
            {
                "expected_label": "engaged",
                "bulk_task_id": "totally_unrelated_task",
                "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
            },
            sort_keys=True,
        ),
    )
    accept = build_event(
        op=OP_SET_BOUT_REVIEW_STATUS,
        reviewer_id="v",
        event_seq=2,
        undo_group_id=undo,
        target_bout_id="wrong_bout",
        target_bout_id_kind="source_s8_bout_id",
        status=STATUS_ACCEPTED,
        channel=CHANNEL_EXCLUSIVE,
    )
    marker = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id="v",
        event_seq=3,
        undo_group_id=undo,
        payload_json=json.dumps(marker_payload, sort_keys=True),
    )
    epochs = extract_authoritative_approval_epochs([removal, accept, marker])
    assert epochs == (), (
        "INTEGRATION BLOCKER: count-matched unrelated events established "
        f"authoritative approval epochs={epochs!r}"
    )


def test_zero_rejection_and_all_rejected_marker_shapes_are_structurally_valid(
    tmp_path: Path,
) -> None:
    """Valid extremes must still establish authority through the real path."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    zero = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert zero.ok is True
    assert zero.n_rejected == 0
    assert zero.n_retained > 0
    assert active_scientific_approval_for_label(session, behavior_name="approach")

    for task in inventory.by_label("engaged"):
        store.mark_rejected(task.task_id)
    all_rej = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert all_rej.ok is True
    assert all_rej.n_retained == 0
    assert all_rej.n_rejected > 0
    assert active_scientific_approval_for_label(session, behavior_name="engaged")
    _ = draft


def test_assert_group_complete_is_count_based_only() -> None:
    """Document current structural validator boundary for architectural review."""

    epoch = AuthoritativeApprovalEpoch(
        epoch_id="e1",
        behavior_name="approach",
        undo_group_id="ug",
        marker_event_seq=3,
        first_event_seq=1,
        last_event_seq=3,
        rejected_task_ids=("a",),
        retained_task_ids=("b",),
        parent_package_run_id="pkg",
        review_run_id="rev",
    )
    by_seq = {
        1: build_event(
            op=OP_SET_EXCLUSIVE_LABEL,
            reviewer_id="v",
            event_seq=1,
            undo_group_id="ug",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start_sample_idx=0,
            end_sample_idx=1,
            label=LABEL_UNDEFINED_VALUE,
        ),
        2: build_event(
            op=OP_SET_BOUT_REVIEW_STATUS,
            reviewer_id="v",
            event_seq=2,
            undo_group_id="ug",
            target_bout_id="x",
            target_bout_id_kind="source_s8_bout_id",
            status=STATUS_ACCEPTED,
            channel=CHANNEL_EXCLUSIVE,
        ),
        3: build_event(
            op=OP_BULK_LABEL_APPROVAL,
            reviewer_id="v",
            event_seq=3,
            undo_group_id="ug",
            payload_json="{}",
        ),
    }
    _assert_approval_group_complete(epoch, by_seq)


# ---------------------------------------------------------------------------
# 3. Replay-time expected_label guard
# ---------------------------------------------------------------------------


def test_expected_label_mismatch_blocks_whole_projection_preview(tmp_path: Path) -> None:
    """A mismatched removal precondition must fail before journal commit."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    cursor_before = draft.journal.cursor.cursor_event_seq
    # Conflict scan / planning reads working_states (not the public accessor alone).
    assert session.working_states is not None
    states = session.working_states
    mask = (
        (states["dense_frame_idx"] >= task.start_sample_idx)
        & (states["dense_frame_idx"] <= task.end_sample_idx)
        & (states["focal_id"] == task.focal_id)
        & (states["partner_id"] == task.partner_id)
    )
    states.loc[mask, "behavior_label"] = "engaged"
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert store.is_marked(task.task_id) is True
    assert result.conflicts or result.validation_error


# ---------------------------------------------------------------------------
# 4. Commit-boundary: cursor replace failure
# ---------------------------------------------------------------------------


def test_cursor_replace_failure_must_not_report_scientific_commit(
    tmp_path: Path,
) -> None:
    """If durable cursor replace fails, approval must not claim committed science."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    cursor_path = draft.working_dir / JOURNAL_CURSOR_FILENAME
    disk_before = cursor_path.read_text(encoding="utf-8")

    from behavioral_review.journal import EventJournal

    real_atomic = EventJournal._atomic_write_json

    @staticmethod  # type: ignore[misc]
    def _boom(path: Path, payload: dict[str, Any]) -> None:
        if Path(path) == cursor_path:
            raise PermissionError("simulated Windows cursor replace contention")
        return real_atomic(path, payload)

    with patch.object(EventJournal, "_atomic_write_json", _boom):
        result = approve_bulk_label(
            session, store, inventory, behavior_name="approach"
        )

    disk_after = cursor_path.read_text(encoding="utf-8")
    assert disk_after == disk_before
    assert result.scientifically_committed is False, (
        "INTEGRATION BLOCKER: cursor replace failed but result claimed "
        f"scientifically_committed={result.scientifically_committed} "
        f"ok={result.ok} mem_cursor={draft.journal.cursor.cursor_event_seq}"
    )


# ---------------------------------------------------------------------------
# 5. Final ownership check at journal write boundary
# ---------------------------------------------------------------------------


def test_superseded_holder_before_commit_must_block(tmp_path: Path) -> None:
    """Ownership must be revalidated at the final durable write boundary."""

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    cursor_before = draft.journal.cursor.cursor_event_seq
    original_holder = draft.lock.holder_id
    assert original_holder
    events_path = draft.working_dir / CORRECTION_EVENTS_FILENAME
    events_before = (
        events_path.read_text(encoding="utf-8") if events_path.is_file() else ""
    )

    real_append = draft.journal.append_events

    def _append_after_steal(events):
        # Simulate another process taking ownership after preview, before durable write.
        record = WriterLockInfo(
            holder_id="stolen_holder",
            pid=1,
            reviewer_id="intruder",
            acquired_at_utc="2099-01-01T00:00:00Z",
            hostname="evil",
            review_run_id=draft.review_run_id,
        )
        draft.lock.lock_path.write_text(
            json.dumps(record.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        assert draft.lock.is_held
        assert draft.lock.holder_id == original_holder
        on_disk = draft.lock.read()
        assert on_disk is not None and on_disk.holder_id == "stolen_holder"
        return real_append(events)

    with patch.object(draft.journal, "append_events", side_effect=_append_after_steal):
        result = approve_bulk_label(
            session, store, inventory, behavior_name="approach"
        )

    events_after = (
        events_path.read_text(encoding="utf-8") if events_path.is_file() else ""
    )
    assert result.ok is False and result.scientifically_committed is False, (
        "INTEGRATION BLOCKER: superseded on-disk holder_id still allowed "
        f"scientific commit ok={result.ok} scientifically_committed="
        f"{result.scientifically_committed} events_grew="
        f"{len(events_after) > len(events_before)}"
    )
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert events_after == events_before


# ---------------------------------------------------------------------------
# 6. Full draft/session reopen (not EventJournal.open alone)
# ---------------------------------------------------------------------------


def test_full_editing_session_draft_reopen_after_approval(tmp_path: Path) -> None:
    """Supported EditingSession.open_draft must reconstruct science + approval."""

    built, session, draft, inventory, store = _open_1c(tmp_path)
    rejected = inventory.by_label("approach")[0]
    store.mark_rejected(rejected.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]

    session.close_draft(release_lock=True)

    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session2 = open_editing_session(
            package_dir,
            require_video=False,
            require_s8_states=True,
        )
    session2.enter_editing_mode("bulk_1c_reopen")
    try:
        session2.open_draft(review_run_dir)
    except OSError as exc:
        pytest.fail(
            f"Full draft reopen failed with OSError (Windows contention?): {exc}"
        )

    cells = _direction_labels(
        session2.current_reviewed_states(),
        rejected.focal_id,
        rejected.partner_id,
        rejected.start_sample_idx,
        rejected.end_sample_idx,
    )
    assert set(cells["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(cells["undefined_reason"].astype(str)) == {
        UNDEFINED_REASON_MANUALLY_REMOVED
    }
    assert set(cells["label_reconstruction"].astype(str)) == {
        LABEL_RECONSTRUCTION_MANUAL
    }
    assert (
        active_scientific_approval_for_label(session2, behavior_name="approach")
        is not None
    )
    session2.close_draft(release_lock=True)
    _ = inventory


# ---------------------------------------------------------------------------
# 7. Later detailed edits after bulk approval
# ---------------------------------------------------------------------------


def test_detailed_reject_after_bulk_approval_preserves_journal_epoch(
    tmp_path: Path,
) -> None:
    """Historical bulk approval evidence can remain while later edits proceed."""

    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    active = active_scientific_approval_for_label(session, behavior_name="approach")
    assert active is not None

    retained_task = inventory.by_label("approach")[0]
    bout_id = str(retained_task.source_s8_bout_id)
    session.set_bout_review_status(
        target_bout_id=bout_id,
        target_bout_id_kind="source_s8_bout_id",
        status=STATUS_REJECTED,
        channel=CHANNEL_EXCLUSIVE,
    )
    still_active = active_scientific_approval_for_label(session, behavior_name="approach")
    assert still_active is not None
    assert still_active.epoch_id == active.epoch_id
    assert session.overlay.status_for_source_bout(bout_id) == STATUS_REJECTED
