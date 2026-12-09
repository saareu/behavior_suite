"""Increment 1C production-defect regressions (D1–D4).

Keeps the focused verification blockers intact and adds the authorized
fault-injection / semantic-binding coverage required for architectural review.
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
    assert_approval_group_semantics,
    decisions_sidecar_path,
    extract_authoritative_approval_epochs,
    extract_structural_approval_epochs,
    pins_from_working_draft,
)
from behavioral_review.contracts import (
    CHANNEL_EXCLUSIVE,
    CORRECTION_EVENTS_FILENAME,
    JOURNAL_CURSOR_FILENAME,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    STATUS_ACCEPTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    BulkDecisionError,
)
from behavioral_review.editing import open_editing_session
from behavioral_review.events import build_event
from behavioral_review.journal import EventJournal, JournalCursor
from tests.behavioral_review._fixtures import (
    patch_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)
from tests.behavioral_review.test_bulk_review_1c import _open_1c


@pytest.fixture(autouse=True)
def _cleanup_defect_eligibility_patches() -> Any:
    yield
    release_held_s9_eligibility_patches()


def _mark_one_approach(store, inventory):
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    return task


def _disk_cursor(draft) -> JournalCursor:
    raw = json.loads((draft.working_dir / JOURNAL_CURSOR_FILENAME).read_text(encoding="utf-8"))
    return JournalCursor.from_dict(raw)


# ---------------------------------------------------------------------------
# D1 — eligibility
# ---------------------------------------------------------------------------


def test_d1_initially_eligible_source_becomes_ineligible(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    task = _mark_one_approach(store, inventory)
    cursor_before = draft.journal.cursor.cursor_event_seq
    sidecar_before = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    object.__setattr__(session.inspection.source, "currently_eligible", False)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_before
    assert store.is_marked(task.task_id) is True


def test_d1_parent_validation_failure_after_preview_blocks(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    task = _mark_one_approach(store, inventory)
    cursor_before = draft.journal.cursor.cursor_event_seq
    sidecar_before = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    calls = {"n": 0}
    real_verify = __import__(
        "behavioral_review.bulk_apply", fromlist=["verify_parent_pins"]
    ).verify_parent_pins

    def _verify_then_fail(draft_arg, source_arg):
        calls["n"] += 1
        report = real_verify(draft_arg, source_arg)
        if calls["n"] >= 2:
            report = dict(report)
            report["mismatches"] = list(report.get("mismatches") or []) + [
                "Parent S9 current eligibility failed: prep-to-commit drift"
            ]
            report["parent_currently_eligible"] = False
            report["pins_match"] = False
        return report

    with patch("behavioral_review.bulk_apply.verify_parent_pins", side_effect=_verify_then_fail):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_before
    assert store.is_marked(task.task_id) is True
    assert calls["n"] >= 2


def test_d1_relevant_parent_pin_mismatch_blocks(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    draft.working_manifest["parent_package_manifest_sha256"] = "0" * 64
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    err = (result.validation_error or "").lower()
    assert any(token in err for token in ("pin", "mismatch", "digest", "stale"))


# ---------------------------------------------------------------------------
# D4 — ownership / prepared staleness
# ---------------------------------------------------------------------------


def test_d4_lock_released_after_planning_blocks(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    cursor_before = draft.journal.cursor.cursor_event_seq
    events_path = draft.working_dir / CORRECTION_EVENTS_FILENAME
    before = events_path.read_text(encoding="utf-8") if events_path.is_file() else ""
    real_append = draft.journal.append_events

    def _release_then_append(events):
        draft.lock.release()
        return real_append(events)

    with patch.object(draft.journal, "append_events", side_effect=_release_then_append):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    after = events_path.read_text(encoding="utf-8") if events_path.is_file() else ""
    assert result.ok is False
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert after == before


def test_d4_release_reacquire_same_lock_object_blocks_store(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    original = draft.lock.holder_id
    draft.lock.release()
    draft.lock.acquire(reviewer_id="bulk_1c")
    assert draft.lock.holder_id != original
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert "WriterLock" in (result.validation_error or "") or "authoriz" in (
        result.validation_error or ""
    ).lower()


def test_d4_stale_decision_store_blocks(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    store._authorized_holder_id = "not-the-holder"  # noqa: SLF001
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False


def test_d4_obsolete_journal_state_blocks_prepared_commit(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    # Create a prior undoable edit so redo high-water can diverge.
    bout = inventory.by_label("approach")[0]
    session.set_bout_review_status(
        target_bout_id=str(bout.source_s8_bout_id),
        target_bout_id_kind="source_s8_bout_id",
        status="rejected",
        channel=CHANNEL_EXCLUSIVE,
    )
    session.undo()
    assert draft.journal.cursor.redo_high_water_seq > draft.journal.cursor.cursor_event_seq

    real_authorize = session._assert_final_write_authorization  # noqa: SLF001

    def _stale_then_authorize(**kwargs):
        # Intervening redo changes prepared journal binding before final auth.
        session.redo()
        return real_authorize(**kwargs)

    with patch.object(
        session, "_assert_final_write_authorization", side_effect=_stale_then_authorize
    ):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert "stale" in (result.validation_error or "").lower() or "Prepared" in (
        result.validation_error or ""
    )


# ---------------------------------------------------------------------------
# D3 — durable cursor / commit reporting
# ---------------------------------------------------------------------------


def test_d3_failure_before_append_reports_uncommitted(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    disk_before = _disk_cursor(draft)
    with patch.object(
        draft.journal,
        "append_events",
        side_effect=RuntimeError("append refused before write"),
    ):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.scientifically_committed is False
    assert _disk_cursor(draft).to_dict() == disk_before.to_dict()
    assert draft.journal.cursor.to_dict() == disk_before.to_dict()


def test_d3_cursor_tmp_write_failure_restores_memory(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    disk_before = _disk_cursor(draft)
    mem_before = draft.journal.cursor.to_dict()
    events_before = (
        (draft.working_dir / CORRECTION_EVENTS_FILENAME).read_text(encoding="utf-8")
        if (draft.working_dir / CORRECTION_EVENTS_FILENAME).is_file()
        else ""
    )
    real_atomic = EventJournal._atomic_write_json

    @staticmethod  # type: ignore[misc]
    def _boom(path: Path, payload: dict[str, Any]) -> None:
        if Path(path) == draft.journal.cursor_path:
            raise OSError("simulated cursor temp write failure")
        return real_atomic(path, payload)

    with patch.object(EventJournal, "_atomic_write_json", _boom):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.scientifically_committed is False
    assert draft.journal.cursor.to_dict() == mem_before
    assert _disk_cursor(draft).to_dict() == disk_before.to_dict()
    events_after = (
        (draft.working_dir / CORRECTION_EVENTS_FILENAME).read_text(encoding="utf-8")
        if (draft.working_dir / CORRECTION_EVENTS_FILENAME).is_file()
        else ""
    )
    assert events_after == events_before


def test_d3_post_commit_projection_failure_reports_committed(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    real_rebuild = session._rebuild_working_projection  # noqa: SLF001

    def _rebuild_boom() -> None:
        raise RuntimeError("projection boom after durable cursor")

    with patch.object(session, "_rebuild_working_projection", side_effect=_rebuild_boom):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.scientifically_committed is True
    assert result.ok is False
    assert "post-commit" in (result.validation_error or "").lower()
    disk = _disk_cursor(draft)
    assert disk.cursor_event_seq == result.last_event_seq
    assert draft.journal.cursor.cursor_event_seq == result.last_event_seq
    # Retry must not duplicate science once durable commit is confirmed.
    session._rebuild_working_projection = real_rebuild  # noqa: SLF001
    again = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert again.ok is False
    assert "already has an active applied bulk approval" in (again.validation_error or "")


def test_d3_retry_after_unsuccessful_commit(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    task = _mark_one_approach(store, inventory)
    with patch.object(EventJournal, "_atomic_write_json", side_effect=PermissionError("nope")):
        first = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert first.scientifically_committed is False
    assert store.is_marked(task.task_id) is True
    second = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is True
    assert second.scientifically_committed is True
    assert active_scientific_approval_for_label(session, behavior_name="approach")


def test_d3_reopen_orphan_tail_and_undo_redo(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    _mark_one_approach(store, inventory)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    working_dir = draft.working_dir
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]
    # Inject orphan beyond durable high-water.
    next_seq = draft.journal.cursor.next_event_seq
    orphan = build_event(
        op=OP_SET_BOUT_REVIEW_STATUS,
        reviewer_id="bulk_1c",
        event_seq=next_seq,
        undo_group_id="ug_orphan",
        target_bout_id="x",
        target_bout_id_kind="source_s8_bout_id",
        status=STATUS_ACCEPTED,
        channel=CHANNEL_EXCLUSIVE,
    )
    with (working_dir / CORRECTION_EVENTS_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(orphan.to_json_line() + "\n")
    session.close_draft(release_lock=True)
    recovered = EventJournal.open(working_dir)
    assert any("interrupted append" in w for w in recovered.recovery_warnings)
    assert recovered.cursor.cursor_event_seq == result.last_event_seq
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session2 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session2.enter_editing_mode("bulk_1c_orphan")
    session2.open_draft(review_run_dir)
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    session2.undo()
    assert active_scientific_approval_for_label(session2, behavior_name="approach") is None
    session2.redo()
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    session2.close_draft(release_lock=True)


def test_d3_existing_redo_branch_then_failed_new_commit(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    bout = inventory.by_label("approach")[0]
    session.set_bout_review_status(
        target_bout_id=str(bout.source_s8_bout_id),
        target_bout_id_kind="source_s8_bout_id",
        status="rejected",
        channel=CHANNEL_EXCLUSIVE,
    )
    session.undo()
    disk_before = _disk_cursor(draft)
    store.mark_rejected(inventory.by_label("approach")[1].task_id)
    with patch.object(EventJournal, "_atomic_write_json", side_effect=PermissionError("fail")):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.scientifically_committed is False
    assert _disk_cursor(draft).to_dict() == disk_before.to_dict()
    assert draft.journal.cursor.to_dict() == disk_before.to_dict()
    # Legitimate redo history preserved.
    assert draft.journal.can_redo()


# ---------------------------------------------------------------------------
# D2 — semantic marker authority
# ---------------------------------------------------------------------------


def _marker_payload(
    *,
    undo: str,
    rejected: list[str],
    retained: list[str],
    first: int,
    last: int,
    behavior: str = "approach",
    package: str = "pkg",
    review: str = "rev",
) -> dict[str, Any]:
    return {
        "schema_version": "behavioral_review_bulk_label_approval_marker_v1",
        "marker_kind": "bulk_label_approval",
        "op": OP_BULK_LABEL_APPROVAL,
        "epoch_id": "epoch_sem",
        "behavior_name": behavior,
        "review_run_id": review,
        "parent_package_run_id": package,
        "undo_group_id": undo,
        "first_event_seq": first,
        "last_event_seq": last,
        "rejected_task_ids": rejected,
        "retained_task_ids": retained,
        "n_rejected": len(rejected),
        "n_retained": len(retained),
        "inventory_package_run_id": package,
        "residual_representation": {
            "behavior_label": "undefined",
            "undefined_reason": "manually_removed",
            "label_reconstruction": "manual_review",
            "exclusive_pred_policy": "clear_to_zero",
            "hierarchy_residual_kind_policy": "preserve",
        },
    }


def test_d2_count_matched_unrelated_events_fail_closed(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    label_tasks = inventory.by_label("approach")
    rejected = label_tasks[0]
    retained = label_tasks[1]
    undo = "ug_bad"
    payload = _marker_payload(
        undo=undo,
        rejected=[rejected.task_id.encode()],
        retained=[retained.task_id.encode()],
        first=1,
        last=3,
        package=inventory.package_run_id,
        review=draft.review_run_id,
    )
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
        payload_json=json.dumps({"bulk_task_id": "also_wrong"}, sort_keys=True),
    )
    marker = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id="v",
        event_seq=3,
        undo_group_id=undo,
        payload_json=json.dumps(payload, sort_keys=True),
    )
    events = [removal, accept, marker]
    structural = extract_structural_approval_epochs(events)
    assert len(structural) == 1
    assert extract_authoritative_approval_epochs(events) == ()
    assert (
        extract_authoritative_approval_epochs(
            events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=3,
        )
        == ()
    )
    with pytest.raises(BulkDecisionError):
        assert_approval_group_semantics(
            structural[0],
            {1: removal, 2: accept, 3: marker},
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=3,
        )
    _ = store, session


def test_d2_malformed_group_matrix(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    tasks = inventory.by_label("approach")
    rejected = tasks[0]
    retained = tasks[1]
    rid = rejected.task_id.encode()
    aid = retained.task_id.encode()
    undo = "ug_matrix"
    good_removal = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="v",
        event_seq=1,
        undo_group_id=undo,
        channel=CHANNEL_EXCLUSIVE,
        focal_id=rejected.focal_id,
        partner_id=rejected.partner_id,
        start_sample_idx=rejected.start_sample_idx,
        end_sample_idx=rejected.end_sample_idx,
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(
            {
                "bulk_task_id": rid,
                "expected_label": rejected.behavior_name,
                "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
                "residual_representation": {
                    "behavior_label": "undefined",
                    "undefined_reason": "manually_removed",
                    "label_reconstruction": "manual_review",
                    "exclusive_pred_policy": "clear_to_zero",
                    "hierarchy_residual_kind_policy": "preserve",
                },
            },
            sort_keys=True,
        ),
    )
    good_accept = build_event(
        op=OP_SET_BOUT_REVIEW_STATUS,
        reviewer_id="v",
        event_seq=2,
        undo_group_id=undo,
        target_bout_id=str(retained.source_s8_bout_id),
        target_bout_id_kind="source_s8_bout_id",
        status=STATUS_ACCEPTED,
        channel=CHANNEL_EXCLUSIVE,
        payload_json=json.dumps(
            {
                "bulk_acceptance": True,
                "bulk_task_id": aid,
                "behavior_name": retained.behavior_name,
                "focal_id": retained.focal_id,
                "partner_id": retained.partner_id,
                "start_sample_idx": retained.start_sample_idx,
                "end_sample_idx": retained.end_sample_idx,
                "expected_label": retained.behavior_name,
            },
            sort_keys=True,
        ),
    )

    def _marker(rejected_ids, retained_ids, **overrides):
        payload = _marker_payload(
            undo=undo,
            rejected=rejected_ids,
            retained=retained_ids,
            first=1,
            last=3,
            package=inventory.package_run_id,
            review=draft.review_run_id,
        )
        payload.update(overrides)
        return build_event(
            op=OP_BULK_LABEL_APPROVAL,
            reviewer_id="v",
            event_seq=3,
            undo_group_id=undo,
            payload_json=json.dumps(payload, sort_keys=True),
        )

    cases: list[tuple[str, list[Any]]] = []
    # Wrong behavior on marker
    cases.append(
        (
            "wrong_behavior",
            [good_removal, good_accept, _marker([rid], [aid], behavior_name="engaged")],
        )
    )
    # Task declared both retained and rejected
    overlap_marker = _marker([rid, aid], [aid])
    cases.append(("overlap", [good_removal, good_accept, overlap_marker]))
    # Incomplete inventory (omit retained)
    cases.append(("incomplete", [good_removal, good_accept, _marker([rid], [])]))
    # Wrong draft/source pins
    cases.append(
        (
            "wrong_pins",
            [
                good_removal,
                good_accept,
                _marker([rid], [aid], parent_package_run_id="other_pkg"),
            ],
        )
    )
    # Events outside active cursor
    marker_ok = _marker([rid], [aid])
    structural = extract_structural_approval_epochs(
        [good_removal, good_accept, marker_ok]
    )
    assert structural
    with pytest.raises(BulkDecisionError):
        assert_approval_group_semantics(
            structural[0],
            {1: good_removal, 2: good_accept, 3: marker_ok},
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=2,
        )

    for name, events in cases:
        assert extract_authoritative_approval_epochs(
            events,
            inventory=inventory,
            draft_pins=pins_from_working_draft(draft),
            cursor_event_seq=3,
        ) == (), name

    # Valid mixed group establishes authority with inventory context.
    valid = [good_removal, good_accept, marker_ok]
    epochs = extract_authoritative_approval_epochs(
        valid,
        inventory=inventory,
        draft_pins=pins_from_working_draft(draft),
        cursor_event_seq=3,
    )
    assert len(epochs) == 1
    _ = store, session


def test_d2_valid_approval_roundtrip_reopen(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]
    session.close_draft(release_lock=True)
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session2 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session2.enter_editing_mode("bulk_1c_sem")
    session2.open_draft(review_run_dir)
    active = active_scientific_approval_for_label(session2, behavior_name="approach")
    assert active is not None
    assert active.n_rejected == 1 if hasattr(active, "n_rejected") else True
    assert len(active.rejected_task_ids) == 1
    assert len(active.retained_task_ids) >= 1
    session2.close_draft(release_lock=True)


# ---------------------------------------------------------------------------
# Undo / Redo durable cursor (Increment 1C closure)
# ---------------------------------------------------------------------------


def _approve_approach(tmp_path: Path):
    built, session, draft, inventory, store = _open_1c(tmp_path)
    # Unrelated prior journal/status evidence that must survive failed undo/redo.
    bout = inventory.by_label("approach")[0]
    session.set_bout_review_status(
        target_bout_id=str(bout.source_s8_bout_id),
        target_bout_id_kind="source_s8_bout_id",
        status="rejected",
        channel=CHANNEL_EXCLUSIVE,
    )
    store.mark_rejected(inventory.by_label("approach")[1].task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    assert store.label_state("approach").approval_state_cache == "approved"
    return built, session, draft, inventory, store, result


def _cursor_tmp_write_boom(draft):
    real_atomic = EventJournal._atomic_write_json

    @staticmethod  # type: ignore[misc]
    def _boom(path: Path, payload: dict[str, Any]) -> None:
        if Path(path) == draft.journal.cursor_path:
            raise OSError("simulated cursor temp write failure")
        return real_atomic(path, payload)

    return _boom


def _cursor_replace_boom(draft):
    import os

    real_replace = os.replace

    def _boom(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(dst) == draft.journal.cursor_path:
            raise OSError("simulated cursor replace failure")
        return real_replace(src, dst, *args, **kwargs)

    return _boom


def _assert_cursor_pair(draft, expected: JournalCursor) -> None:
    assert draft.journal.cursor.to_dict() == expected.to_dict()
    assert _disk_cursor(draft).to_dict() == expected.to_dict()


def test_undo_cursor_tmp_write_failure_preserves_authority(tmp_path: Path) -> None:
    _built, session, draft, inventory, store, _result = _approve_approach(tmp_path)
    mem_before = JournalCursor.from_dict(draft.journal.cursor.to_dict())
    disk_before = _disk_cursor(draft)
    events_before = (draft.working_dir / CORRECTION_EVENTS_FILENAME).read_text(
        encoding="utf-8"
    )
    status_before = session.overlay.status_for_source_bout(
        str(inventory.by_label("approach")[0].source_s8_bout_id)
    )
    with (
        patch.object(EventJournal, "_atomic_write_json", _cursor_tmp_write_boom(draft)),
        pytest.raises(OSError, match="simulated cursor temp write failure"),
    ):
        session.undo()
    _assert_cursor_pair(draft, mem_before)
    assert _disk_cursor(draft).to_dict() == disk_before.to_dict()
    assert (draft.working_dir / CORRECTION_EVENTS_FILENAME).read_text(
        encoding="utf-8"
    ) == events_before
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    assert store.label_state("approach").approval_state_cache == "approved"
    assert draft.journal.can_undo()
    assert not draft.journal.can_redo()
    assert (
        session.overlay.status_for_source_bout(
            str(inventory.by_label("approach")[0].source_s8_bout_id)
        )
        == status_before
    )


def test_undo_cursor_replace_failure_preserves_authority(tmp_path: Path) -> None:
    _built, session, draft, inventory, store, _result = _approve_approach(tmp_path)
    mem_before = JournalCursor.from_dict(draft.journal.cursor.to_dict())
    with (
        patch("behavioral_review.journal.os.replace", _cursor_replace_boom(draft)),
        pytest.raises(OSError, match="simulated cursor replace failure"),
    ):
        session.undo()
    _assert_cursor_pair(draft, mem_before)
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    assert store.label_state("approach").approval_state_cache == "approved"
    assert draft.journal.can_undo()
    assert not draft.journal.can_redo()


def test_redo_cursor_tmp_write_failure_preserves_undone_state(tmp_path: Path) -> None:
    _built, session, draft, inventory, store, _result = _approve_approach(tmp_path)
    session.undo()
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    mem_before = JournalCursor.from_dict(draft.journal.cursor.to_dict())
    disk_before = _disk_cursor(draft)
    with (
        patch.object(EventJournal, "_atomic_write_json", _cursor_tmp_write_boom(draft)),
        pytest.raises(OSError, match="simulated cursor temp write failure"),
    ):
        session.redo()
    _assert_cursor_pair(draft, mem_before)
    assert _disk_cursor(draft).to_dict() == disk_before.to_dict()
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    assert draft.journal.can_redo()
    assert draft.journal.can_undo()  # prior unrelated status group remains
    # Failed redo must not expose the uncommitted approval projection.
    task = inventory.by_label("approach")[1]
    cells = session.current_reviewed_states()
    subset = cells[
        (cells["focal_id"] == task.focal_id)
        & (cells["partner_id"] == task.partner_id)
        & (cells["sample_idx"] >= task.start_sample_idx)
        & (cells["sample_idx"] <= task.end_sample_idx)
    ]
    assert set(subset["behavior_label"].astype(str)) == {"approach"}
    _ = store


def test_redo_cursor_replace_failure_preserves_undone_state(tmp_path: Path) -> None:
    _built, session, draft, _inventory, _store, _result = _approve_approach(tmp_path)
    session.undo()
    mem_before = JournalCursor.from_dict(draft.journal.cursor.to_dict())
    with (
        patch("behavioral_review.journal.os.replace", _cursor_replace_boom(draft)),
        pytest.raises(OSError, match="simulated cursor replace failure"),
    ):
        session.redo()
    _assert_cursor_pair(draft, mem_before)
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    assert draft.journal.can_redo()


def test_undo_durable_success_then_projection_failure_requires_reopen(
    tmp_path: Path,
) -> None:
    from behavioral_review.contracts import JournalError

    built, session, draft, _inventory, _store, result = _approve_approach(tmp_path)
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]
    s8 = built["s8_run_id"]
    real_rebuild = session._rebuild_working_projection  # noqa: SLF001

    def _boom() -> None:
        raise RuntimeError("projection boom after durable undo cursor")

    with (
        patch.object(session, "_rebuild_working_projection", side_effect=_boom),
        pytest.raises(JournalError, match="durably committed"),
    ):
        session.undo()
    # Durable undo committed; memory/disk agree at pre-approval cursor.
    assert draft.journal.cursor.cursor_event_seq < result.last_event_seq
    assert _disk_cursor(draft).to_dict() == draft.journal.cursor.to_dict()
    assert draft.journal.can_redo()
    # Do not auto-retry; recover by full draft reopen.
    session._rebuild_working_projection = real_rebuild  # noqa: SLF001
    session.close_draft(release_lock=True)
    with patch_s9_currently_eligible(source_s8_run_id=s8):
        session2 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session2.enter_editing_mode("bulk_1c_undo_reopen")
    session2.open_draft(review_run_dir)
    assert active_scientific_approval_for_label(session2, behavior_name="approach") is None
    assert session2.draft is not None
    assert session2.draft.journal.can_redo()
    session2.redo()
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    session2.close_draft(release_lock=True)


def test_redo_durable_success_then_projection_failure_requires_reopen(
    tmp_path: Path,
) -> None:
    from behavioral_review.contracts import JournalError

    built, session, draft, _inventory, _store, result = _approve_approach(tmp_path)
    session.undo()
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]
    s8 = built["s8_run_id"]
    with (
        patch.object(
            session,
            "_rebuild_working_projection",
            side_effect=RuntimeError("projection boom after durable redo cursor"),
        ),
        pytest.raises(JournalError, match="durably committed"),
    ):
        session.redo()
    assert draft.journal.cursor.cursor_event_seq == result.last_event_seq
    assert _disk_cursor(draft).to_dict() == draft.journal.cursor.to_dict()
    session.close_draft(release_lock=True)
    with patch_s9_currently_eligible(source_s8_run_id=s8):
        session2 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session2.enter_editing_mode("bulk_1c_redo_reopen")
    session2.open_draft(review_run_dir)
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    session2.close_draft(release_lock=True)


def test_retry_after_confirmed_unsuccessful_undo_and_redo(tmp_path: Path) -> None:
    _built, session, draft, inventory, store, _result = _approve_approach(tmp_path)
    with (
        patch.object(EventJournal, "_atomic_write_json", _cursor_tmp_write_boom(draft)),
        pytest.raises(OSError),
    ):
        session.undo()
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    undone = session.undo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in undone)
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    with (
        patch("behavioral_review.journal.os.replace", _cursor_replace_boom(draft)),
        pytest.raises(OSError),
    ):
        session.redo()
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    redone = session.redo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in redone)
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    assert store.label_state("approach").approval_state_cache == "approved"
    # Unrelated prior status event remains in journal evidence.
    assert any(e.op == OP_SET_BOUT_REVIEW_STATUS for e in draft.journal.events)
    _ = inventory


def test_full_draft_reopen_after_failed_undo_and_redo(tmp_path: Path) -> None:
    built, session, draft, inventory, store, result = _approve_approach(tmp_path)
    review_run_dir = draft.review_run_dir
    package_dir = built["package_dir"]
    s8 = built["s8_run_id"]
    mem_before = JournalCursor.from_dict(draft.journal.cursor.to_dict())
    with (
        patch.object(EventJournal, "_atomic_write_json", _cursor_tmp_write_boom(draft)),
        pytest.raises(OSError),
    ):
        session.undo()
    session.close_draft(release_lock=True)
    with patch_s9_currently_eligible(source_s8_run_id=s8):
        session2 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session2.enter_editing_mode("bulk_1c_fail_reopen")
    session2.open_draft(review_run_dir)
    assert session2.draft is not None
    assert session2.draft.journal.cursor.to_dict() == mem_before.to_dict()
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    session2.undo()
    assert active_scientific_approval_for_label(session2, behavior_name="approach") is None
    with (
        patch(
            "behavioral_review.journal.os.replace",
            _cursor_replace_boom(session2.draft),
        ),
        pytest.raises(OSError),
    ):
        session2.redo()
    assert active_scientific_approval_for_label(session2, behavior_name="approach") is None
    session2.close_draft(release_lock=True)
    with patch_s9_currently_eligible(source_s8_run_id=s8):
        session3 = open_editing_session(
            package_dir, require_video=False, require_s8_states=True
        )
    session3.enter_editing_mode("bulk_1c_fail_reopen2")
    session3.open_draft(review_run_dir)
    assert active_scientific_approval_for_label(session3, behavior_name="approach") is None
    session3.redo()
    assert active_scientific_approval_for_label(session3, behavior_name="approach")
    assert session3.draft is not None
    assert session3.draft.journal.cursor.cursor_event_seq == result.last_event_seq
    session3.close_draft(release_lock=True)
    _ = inventory, store
