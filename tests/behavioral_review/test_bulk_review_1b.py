"""Increment 1B: pending bulk decisions, sidecar persistence, approval boundaries."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from behavioral_review.bulk_decisions import (
    AuthoritativeApprovalEpoch,
    BulkDecisionStore,
    build_label_approval_views,
    build_proposed_approval_marker_payload,
    decisions_sidecar_path,
    derive_scientific_approval,
    scientific_approval_from_sidecar_alone,
)
from behavioral_review.bulk_tasks import BulkTaskQuery, build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_APPROVAL_STATE_APPROVED,
    BULK_APPROVAL_STATE_PENDING,
    BULK_APPROVAL_STATE_REOPENED,
    BULK_DECISIONS_SCHEMA_VERSION,
    BULK_REVIEW_DECISIONS_FILENAME,
    BULK_STAGING_MODE_REOPENED,
    CHANNEL_EXCLUSIVE,
    CORRECTION_EVENTS_FILENAME,
    JOURNAL_CURSOR_FILENAME,
    BulkDecisionError,
)
from behavioral_review.draft import open_working_draft
from behavioral_review.editing import open_editing_session
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row, _rich_inventory_frame


def _open_writable_draft(tmp_path: Path):
    built = build_mini_review_package(tmp_path)
    review_root = tmp_path / "bulk_1b_drafts"
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session = open_editing_session(
            built["package_dir"],
            require_video=False,
            require_s8_states=True,
        )
    session.enter_editing_mode("bulk_1b")
    draft = session.create_draft(review_root=review_root)
    # Align inventory package id with the live draft parent.
    inventory = build_bulk_task_inventory(
        _rich_inventory_frame(draft.parent_package_run_id),
        package_run_id=draft.parent_package_run_id,
    )
    return built, session, draft, inventory


def _epoch_for(
    store: BulkDecisionStore,
    *,
    behavior: str,
    rejected: list[str],
    retained: list[str],
    marker_seq: int = 3,
) -> AuthoritativeApprovalEpoch:
    return AuthoritativeApprovalEpoch(
        epoch_id=f"epoch_{behavior}_{marker_seq}",
        behavior_name=behavior,
        undo_group_id=f"ug_{behavior}_{marker_seq}",
        marker_event_seq=marker_seq,
        first_event_seq=1,
        last_event_seq=marker_seq,
        rejected_task_ids=tuple(rejected),
        retained_task_ids=tuple(retained),
        parent_package_run_id=store.pins.parent_package_run_id,
        review_run_id=store.pins.review_run_id,
    )


def _sidecar_text(draft) -> str | None:
    path = decisions_sidecar_path(draft)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Decision operations
# ---------------------------------------------------------------------------


def test_initially_empty_decision_set(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    assert store.sidecar_present is False
    assert not (draft.working_dir / BULK_REVIEW_DECISIONS_FILENAME).is_file()
    counts = store.counts()
    assert counts.total == inventory.n_tasks
    assert counts.marked == 0
    assert counts.retained == inventory.n_tasks
    assert store.counts("approach").marked == 0


def test_mark_and_restore(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    task_a = approach[0]
    task_b = approach[1]

    assert store.mark_rejected(task_a.task_id) is True
    assert store.is_marked(task_a.task_id) is True
    assert store.is_marked(task_b.task_id) is False
    assert store.marked_task_ids("approach") == (task_a.task_id.encode(),)
    retained = store.retained_candidates("approach")
    assert {t.task_id.encode() for t in retained} == {task_b.task_id.encode()}

    assert store.restore(task_a.task_id) is True
    assert store.is_marked(task_a.task_id) is False
    assert store.counts("approach").marked == 0


def test_mark_restore_idempotency(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    assert store.mark_rejected(task.task_id) is True
    assert store.mark_rejected(task.task_id) is False
    assert store.marked_task_ids("approach") == (task.task_id.encode(),)
    assert store.restore(task.task_id) is True
    assert store.restore(task.task_id) is False
    assert store.counts("approach").marked == 0


def test_label_and_focal_ownership(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach_f0 = next(t for t in inventory.by_label("approach") if t.focal_id == 0)
    engaged = inventory.by_label("engaged")[0]
    store.mark_rejected(approach_f0.task_id)
    store.mark_rejected(engaged.task_id)
    marked_approach = store.marked_tasks("approach")
    assert len(marked_approach) == 1
    assert marked_approach[0].focal_id == 0
    assert marked_approach[0].behavior_name == "approach"
    assert store.marked_tasks("engaged")[0].behavior_name == "engaged"


def test_independent_decision_sets_per_behavior(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")[0]
    md = inventory.by_label("mutually_disengaged")[0]
    store.mark_rejected(approach.task_id)
    assert store.counts("approach").marked == 1
    assert store.counts("mutually_disengaged").marked == 0
    store.mark_rejected(md.task_id)
    assert store.counts("approach").marked == 1
    assert store.counts("mutually_disengaged").marked == 1
    store.restore(approach.task_id)
    assert store.counts("approach").marked == 0
    assert store.counts("mutually_disengaged").marked == 1


def test_complete_retained_rejected_counts(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)
    c = store.counts("approach")
    assert c.total == 2
    assert c.marked == 2
    assert c.retained == 0
    overall = store.counts()
    assert overall.total == inventory.n_tasks
    assert overall.marked == 2
    assert overall.retained == inventory.n_tasks - 2


def test_filtering_sorting_do_not_mutate_decisions(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    before = set(store.marked_task_ids("approach"))
    filtered = inventory.apply_query(
        BulkTaskQuery(labels=frozenset({"engaged"}), sort="duration")
    )
    assert filtered.n_tasks == 1
    # Store still references original inventory decisions.
    assert set(store.marked_task_ids("approach")) == before
    assert store.counts("approach").marked == 1


def test_unknown_task_rejection(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    with pytest.raises(BulkDecisionError, match="Unknown bulk task_id"):
        store.mark_rejected("not|a|real|task|id|0|1|approach|0|1")


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_atomic_save_and_reload_round_trip(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    path = decisions_sidecar_path(draft)
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == BULK_DECISIONS_SCHEMA_VERSION
    assert payload["review_run_id"] == draft.review_run_id
    assert payload["parent_package_run_id"] == draft.parent_package_run_id
    assert task.task_id.encode() in payload["labels"]["approach"]["rejected_task_ids"]

    reloaded = BulkDecisionStore.open_for_draft(draft, inventory)
    assert reloaded.is_marked(task.task_id) is True
    assert reloaded.sidecar_present is True
    session.close_draft(release_lock=True)


def test_resume_in_newly_opened_decision_store(tmp_path: Path) -> None:
    built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("engaged")[0]
    store.mark_rejected(task.task_id)
    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    draft2 = open_working_draft(run_dir, reviewer_id="bulk_1b_resume")
    store2 = BulkDecisionStore.open_for_draft(draft2, inventory)
    assert store2.is_marked(task.task_id) is True
    assert store2.counts("engaged").marked == 1
    draft2.lock.release()
    _ = built


def test_historical_draft_with_no_sidecar(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    assert not decisions_sidecar_path(draft).is_file()
    store = BulkDecisionStore.open_for_draft(draft, inventory, writable=False)
    assert store.sidecar_present is False
    assert store.counts().marked == 0
    assert not decisions_sidecar_path(draft).is_file()


def test_wrong_review_run_identity(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    path = decisions_sidecar_path(draft)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["review_run_id"] = "behavioral_review__other"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="review_run_id mismatch"):
        BulkDecisionStore.open_for_draft(draft, inventory)


def test_wrong_package_identity(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    path = decisions_sidecar_path(draft)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["parent_package_run_id"] = "results_package__other"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="parent_package_run_id mismatch"):
        BulkDecisionStore.open_for_draft(draft, inventory)


def test_mismatched_digest_pins(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    path = decisions_sidecar_path(draft)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["parent_package_manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="manifest_sha256 pin mismatch"):
        BulkDecisionStore.open_for_draft(draft, inventory)


def test_unknown_or_ambiguous_task_references(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    path = decisions_sidecar_path(draft)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["labels"]["approach"]["rejected_task_ids"].append("unknown|task")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="Unknown bulk task_id"):
        BulkDecisionStore.open_for_draft(draft, inventory)

    # Ambiguous / wrong-label ownership: approach task listed under engaged.
    path.unlink()
    store_clean = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store_clean.mark_rejected(task.task_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["labels"]["engaged"] = {
        "behavior_name": "engaged",
        "rejected_task_ids": [task.task_id.encode()],
        "staging_mode": "initial",
        "relative_to_approval_epoch_id": None,
        "approval_state_cache": BULK_APPROVAL_STATE_PENDING,
        "updated_at_utc": None,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(
        BulkDecisionError,
        match="Ambiguous rejected task_id|belongs to behavior",
    ):
        BulkDecisionStore.open_for_draft(draft, inventory)


def test_unsupported_schema_version(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    path = decisions_sidecar_path(draft)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = "behavioral_review_bulk_decisions_v0"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="Unsupported bulk decisions schema"):
        BulkDecisionStore.open_for_draft(draft, inventory)


def test_malformed_or_corrupted_json(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    path = decisions_sidecar_path(draft)
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(BulkDecisionError, match="Malformed"):
        BulkDecisionStore.open_for_draft(draft, inventory)
    # Must not silently reset to empty.
    assert path.read_text(encoding="utf-8") == "{not-json"


def test_simulated_persistence_failure_preserves_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory.by_label("approach")[1]
    store.mark_rejected(task_a.task_id)
    path = decisions_sidecar_path(draft)
    before = path.read_text(encoding="utf-8")

    def _boom(path_arg: Path, payload: dict[str, Any]) -> None:
        raise OSError("simulated persistence failure")

    monkeypatch.setattr(
        "behavioral_review.bulk_decisions._atomic_write_json", _boom
    )
    with pytest.raises(OSError, match="simulated persistence failure"):
        store.mark_rejected(task_b.task_id)
    # Previous valid sidecar preserved; in-memory rolled back for failed mark.
    assert path.read_text(encoding="utf-8") == before
    assert store.is_marked(task_a.task_id) is True
    assert store.is_marked(task_b.task_id) is False


def test_read_only_and_missing_lock_write_rejection(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    run_dir = draft.review_run_dir
    task = inventory.by_label("approach")[0]

    readonly = BulkDecisionStore.open_for_draft(draft, inventory, writable=False)
    with pytest.raises(BulkDecisionError, match="read-only"):
        readonly.mark_rejected(task.task_id)
    assert not decisions_sidecar_path(draft).is_file()

    session.close_draft(release_lock=True)
    unlocked = open_working_draft(
        run_dir, reviewer_id="bulk_1b_nolock", acquire_lock=False
    )
    assert unlocked.lock.is_held is False
    with pytest.raises(BulkDecisionError, match="WriterLock"):
        BulkDecisionStore.open_for_draft(unlocked, inventory, writable=True)
    # Default open without lock is inspection-compatible read-only.
    unlocked_store = BulkDecisionStore.open_for_draft(unlocked, inventory)
    assert unlocked_store.writable is False
    with pytest.raises(BulkDecisionError, match="read-only"):
        unlocked_store.mark_rejected(task.task_id)
    assert not decisions_sidecar_path(unlocked).is_file()


# ---------------------------------------------------------------------------
# Live WriterLock ownership
# ---------------------------------------------------------------------------


def test_writable_store_with_live_lock_can_persist(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    assert draft.lock.is_held is True
    assert store.authorized_holder_id == draft.lock.holder_id
    assert store.mark_rejected(task.task_id) is True
    assert store.is_marked(task.task_id) is True
    assert decisions_sidecar_path(draft).is_file()


def test_writable_open_without_held_lock_rejected(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    unlocked = open_working_draft(
        run_dir, reviewer_id="bulk_1b_open_unlocked", acquire_lock=False
    )
    assert unlocked.lock.is_held is False
    with pytest.raises(BulkDecisionError, match="WriterLock"):
        BulkDecisionStore.open_for_draft(unlocked, inventory, writable=True)


def test_store_cannot_mark_or_restore_after_lock_release(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory.by_label("approach")[1]
    assert store.mark_rejected(task_a.task_id) is True
    before = _sidecar_text(draft)
    assert before is not None

    session.close_draft(release_lock=True)
    assert draft.lock.is_held is False

    with pytest.raises(BulkDecisionError, match="WriterLock"):
        store.mark_rejected(task_b.task_id)
    assert store.is_marked(task_b.task_id) is False
    assert _sidecar_text(draft) == before

    with pytest.raises(BulkDecisionError, match="WriterLock"):
        store.restore(task_a.task_id)
    assert store.is_marked(task_a.task_id) is True
    assert _sidecar_text(draft) == before

    # Genuine no-ops remain idempotent and do not attempt durable mutation.
    assert store.mark_rejected(task_a.task_id) is False
    assert store.restore(task_b.task_id) is False
    assert _sidecar_text(draft) == before


def test_direct_persist_and_cache_reconcile_after_release_rejected(
    tmp_path: Path,
) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    store.mark_rejected(approach[0].task_id)
    before = _sidecar_text(draft)
    assert before is not None
    epoch = _epoch_for(
        store,
        behavior="approach",
        rejected=[approach[0].task_id.encode()],
        retained=[approach[1].task_id.encode()],
    )

    session.close_draft(release_lock=True)
    with pytest.raises(BulkDecisionError, match="WriterLock"):
        store.persist()
    assert _sidecar_text(draft) == before
    assert store.is_marked(approach[0].task_id) is True

    with pytest.raises(BulkDecisionError, match="WriterLock"):
        store.apply_approval_cache_reconciliation(
            authoritative_epochs=[epoch],
            cursor_event_seq=epoch.last_event_seq,
            persist=True,
        )
    assert _sidecar_text(draft) == before
    state = store.label_state("approach")
    assert state is not None
    assert state.approval_state_cache == BULK_APPROVAL_STATE_PENDING


def test_reopened_staging_cannot_persist_after_release(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    epoch = _epoch_for(
        store,
        behavior="approach",
        rejected=[approach[0].task_id.encode()],
        retained=[approach[1].task_id.encode()],
    )
    assert not decisions_sidecar_path(draft).is_file()
    session.close_draft(release_lock=True)
    with pytest.raises(BulkDecisionError, match="WriterLock"):
        store.begin_reopened_staging("approach", relative_to_epoch=epoch)
    assert store.label_state("approach") is None
    assert not decisions_sidecar_path(draft).is_file()


def test_lock_from_another_draft_cannot_authorize_writes(tmp_path: Path) -> None:
    built_a, session_a, draft_a, inventory = _open_writable_draft(tmp_path / "A")
    built_b = build_mini_review_package(tmp_path / "B")
    with patch_s9_currently_eligible(source_s8_run_id=built_b["s8_run_id"]):
        session_b = open_editing_session(
            built_b["package_dir"],
            require_video=False,
            require_s8_states=True,
        )
    session_b.enter_editing_mode("bulk_1b_b")
    draft_b = session_b.create_draft(review_root=tmp_path / "drafts_B")
    inventory_b = build_bulk_task_inventory(
        _rich_inventory_frame(draft_b.parent_package_run_id),
        package_run_id=draft_b.parent_package_run_id,
    )

    store_a = BulkDecisionStore.open_for_draft(draft_a, inventory)
    store_b = BulkDecisionStore.open_for_draft(draft_b, inventory_b)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory_b.by_label("approach")[0]

    # B owns its lock; A remains independently authorized only while A's lock is held.
    assert draft_b.lock.is_held is True
    store_b.mark_rejected(task_b.task_id)
    before_a = _sidecar_text(draft_a)
    session_a.close_draft(release_lock=True)

    with pytest.raises(BulkDecisionError, match="WriterLock|authorized"):
        store_a.mark_rejected(task_a.task_id)
    assert _sidecar_text(draft_a) == before_a
    assert store_a.is_marked(task_a.task_id) is False
    # Stale A must not retarget or rewrite B.
    assert store_b.is_marked(task_b.task_id) is True
    assert decisions_sidecar_path(draft_b).is_file()
    _ = built_a


def test_stale_store_cannot_overwrite_after_draft_reopened(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store_a = BulkDecisionStore.open_for_draft(draft, inventory)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory.by_label("approach")[1]
    store_a.mark_rejected(task_a.task_id)
    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    draft_b = open_working_draft(run_dir, reviewer_id="bulk_1b_newer")
    store_b = BulkDecisionStore.open_for_draft(draft_b, inventory)
    assert store_b.is_marked(task_a.task_id) is True
    assert store_b.restore(task_a.task_id) is True
    assert store_b.mark_rejected(task_b.task_id) is True
    newer = _sidecar_text(draft_b)
    assert newer is not None
    newer_payload = json.loads(newer)
    assert task_a.task_id.encode() not in newer_payload["labels"]["approach"][
        "rejected_task_ids"
    ]
    assert task_b.task_id.encode() in newer_payload["labels"]["approach"][
        "rejected_task_ids"
    ]

    # Stale store A still holds old in-memory marks; must not overwrite newer decisions.
    assert store_a.is_marked(task_a.task_id) is True
    with pytest.raises(BulkDecisionError, match="WriterLock|authorized"):
        store_a.persist()
    with pytest.raises(BulkDecisionError, match="WriterLock|authorized"):
        store_a.mark_rejected(task_b.task_id)
    assert _sidecar_text(draft_b) == newer
    draft_b.lock.release()


def test_release_reacquire_same_lock_object_does_not_revive_store(
    tmp_path: Path,
) -> None:
    """Documented contract: reacquire mints a new holder_id; reopen the store."""

    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory.by_label("approach")[1]
    store.mark_rejected(task_a.task_id)
    authorized = store.authorized_holder_id
    assert authorized is not None
    assert _sidecar_text(draft) is not None

    draft.lock.release()
    assert draft.lock.is_held is False
    assert draft.lock.holder_id is None

    # Another writable context persists a newer decision set.
    draft2 = open_working_draft(draft.review_run_dir, reviewer_id="bulk_1b_mid")
    store2 = BulkDecisionStore.open_for_draft(draft2, inventory)
    store2.restore(task_a.task_id)
    store2.mark_rejected(task_b.task_id)
    newer = _sidecar_text(draft2)
    assert newer is not None
    draft2.lock.release()

    # Same lock object reacquired: new holder_id must not authorize stale store.
    reacquired = draft.lock.acquire(reviewer_id="bulk_1b_reacquire")
    assert draft.lock.is_held is True
    assert reacquired.holder_id != authorized
    assert store.authorized_holder_id == authorized
    with pytest.raises(BulkDecisionError, match="authorized|WriterLock"):
        store.persist()
    assert store.is_marked(task_a.task_id) is True
    assert store.is_marked(task_b.task_id) is False
    assert _sidecar_text(draft) == newer

    # Fresh store under the new acquisition can write.
    store3 = BulkDecisionStore.open_for_draft(draft, inventory)
    assert store3.authorized_holder_id == draft.lock.holder_id
    assert store3.is_marked(task_b.task_id) is True
    assert store3.mark_rejected(task_a.task_id) is True


def test_rejected_writes_preserve_sidecar_and_memory(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task_a = inventory.by_label("approach")[0]
    task_b = inventory.by_label("engaged")[0]
    store.mark_rejected(task_a.task_id)
    before = _sidecar_text(draft)
    memory_before = store.marked_task_ids("approach")
    session.close_draft(release_lock=True)

    with pytest.raises(BulkDecisionError):
        store.mark_rejected(task_b.task_id)
    assert _sidecar_text(draft) == before
    assert store.marked_task_ids("approach") == memory_before
    assert store.is_marked(task_b.task_id) is False


def test_read_only_operations_do_not_modify_files(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    writable = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    writable.mark_rejected(task.task_id)
    before = _sidecar_text(draft)
    journal_before = (draft.working_dir / CORRECTION_EVENTS_FILENAME).read_text(
        encoding="utf-8"
    )
    cursor_before = (draft.working_dir / JOURNAL_CURSOR_FILENAME).read_text(
        encoding="utf-8"
    )
    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    unlocked = open_working_draft(
        run_dir, reviewer_id="bulk_1b_ro", acquire_lock=False
    )
    readonly = BulkDecisionStore.open_for_draft(unlocked, inventory, writable=False)
    assert readonly.is_marked(task.task_id) is True
    assert readonly.counts("approach").marked == 1
    views = build_label_approval_views(
        store=readonly,
        authoritative_epochs=[],
        cursor_event_seq=0,
    )
    assert "approach" in views
    assert _sidecar_text(unlocked) == before
    assert (unlocked.working_dir / CORRECTION_EVENTS_FILENAME).read_text(
        encoding="utf-8"
    ) == journal_before
    assert (unlocked.working_dir / JOURNAL_CURSOR_FILENAME).read_text(
        encoding="utf-8"
    ) == cursor_before


# ---------------------------------------------------------------------------
# Scientific isolation
# ---------------------------------------------------------------------------


def test_mark_restore_scientifically_isolated(tmp_path: Path) -> None:
    built, session, draft, inventory = _open_writable_draft(tmp_path)
    journal_path = draft.working_dir / CORRECTION_EVENTS_FILENAME
    cursor_path = draft.working_dir / JOURNAL_CURSOR_FILENAME
    journal_before = journal_path.read_text(encoding="utf-8")
    cursor_before = json.loads(cursor_path.read_text(encoding="utf-8"))
    cursor_seq = draft.journal.cursor.cursor_event_seq
    next_seq = draft.journal.cursor.next_event_seq
    states_before = session.current_reviewed_states().copy(deep=True)
    bouts_before = session.current_reviewed_bouts().copy(deep=True)
    statuses_before = session.current_statuses().copy(deep=True)
    parent_manifest = (
        Path(built["package_dir"]) / "package_manifest.json"
    ).read_text(encoding="utf-8")
    parent_bouts = pd.read_parquet(Path(built["package_dir"]) / "behavior_bouts.parquet")

    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    store.restore(task.task_id)
    store.mark_rejected(task.task_id)

    assert journal_path.read_text(encoding="utf-8") == journal_before
    assert json.loads(cursor_path.read_text(encoding="utf-8")) == cursor_before
    assert draft.journal.cursor.cursor_event_seq == cursor_seq
    assert draft.journal.cursor.next_event_seq == next_seq
    pd.testing.assert_frame_equal(session.current_reviewed_states(), states_before)
    pd.testing.assert_frame_equal(session.current_reviewed_bouts(), bouts_before)
    pd.testing.assert_frame_equal(session.current_statuses(), statuses_before)
    assert (
        Path(built["package_dir"]) / "package_manifest.json"
    ).read_text(encoding="utf-8") == parent_manifest
    pd.testing.assert_frame_equal(
        pd.read_parquet(Path(built["package_dir"]) / "behavior_bouts.parquet"),
        parent_bouts,
    )
    # Staging alone never scientifically accepts a task.
    assert store.is_marked(task.task_id) is True
    assert scientific_approval_from_sidecar_alone(store, "approach") is False


# ---------------------------------------------------------------------------
# Future approval-state boundaries
# ---------------------------------------------------------------------------


def test_sidecar_alone_cannot_produce_scientific_approved(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    # Corrupt/force cache to approved without journal authority.
    state = store.label_state("approach")
    assert state is not None
    state.approval_state_cache = BULK_APPROVAL_STATE_APPROVED
    assert scientific_approval_from_sidecar_alone(store, "approach") is False
    assert (
        derive_scientific_approval(
            behavior_name="approach",
            authoritative_epochs=[],
            cursor_event_seq=10,
        )
        is None
    )


def test_prior_approval_coexists_with_reopened_pending(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    rejected = [approach[0].task_id.encode()]
    retained = [approach[1].task_id.encode()]
    epoch = _epoch_for(
        store, behavior="approach", rejected=rejected, retained=retained
    )
    store.begin_reopened_staging("approach", relative_to_epoch=epoch)
    store.mark_rejected(approach[1].task_id)  # new pending vs prior retained
    views = build_label_approval_views(
        store=store,
        authoritative_epochs=[epoch],
        cursor_event_seq=epoch.last_event_seq,
    )
    view = views["approach"]
    assert view.scientifically_approved is True
    assert view.staging_mode == BULK_STAGING_MODE_REOPENED
    assert view.approval_state_cache == BULK_APPROVAL_STATE_REOPENED
    assert approach[1].task_id.encode() in view.pending_rejected_task_ids
    assert view.relative_to_approval_epoch_id == epoch.epoch_id


def test_reopened_pending_survives_reload(tmp_path: Path) -> None:
    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    epoch = _epoch_for(
        store,
        behavior="approach",
        rejected=[approach[0].task_id.encode()],
        retained=[approach[1].task_id.encode()],
    )
    store.begin_reopened_staging("approach", relative_to_epoch=epoch)
    store.mark_rejected(approach[1].task_id)
    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    draft2 = open_working_draft(run_dir, reviewer_id="bulk_1b_reopen")
    store2 = BulkDecisionStore.open_for_draft(draft2, inventory)
    state = store2.label_state("approach")
    assert state is not None
    assert state.staging_mode == BULK_STAGING_MODE_REOPENED
    assert state.relative_to_approval_epoch_id == epoch.epoch_id
    assert store2.is_marked(approach[1].task_id) is True
    draft2.lock.release()


def test_invalid_or_missing_approval_intent_fails_closed(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    with pytest.raises(BulkDecisionError, match="epoch_id is required"):
        store.begin_reopened_staging(
            "approach",
            relative_to_epoch=AuthoritativeApprovalEpoch(
                epoch_id="",
                behavior_name="approach",
                undo_group_id="ug",
                marker_event_seq=1,
                first_event_seq=1,
                last_event_seq=1,
                rejected_task_ids=(approach[0].task_id.encode(),),
                retained_task_ids=(approach[1].task_id.encode(),),
                parent_package_run_id=store.pins.parent_package_run_id,
                review_run_id=store.pins.review_run_id,
            ),
        )
    with pytest.raises(BulkDecisionError, match="ambiguous task"):
        build_proposed_approval_marker_payload(
            epoch_id="e1",
            behavior_name="approach",
            review_run_id=store.pins.review_run_id,
            parent_package_run_id=store.pins.parent_package_run_id,
            undo_group_id="ug",
            rejected_task_ids=[approach[0].task_id.encode()],
            retained_task_ids=[approach[0].task_id.encode()],
            first_event_seq=1,
            last_event_seq=2,
            inventory_package_run_id=store.pins.parent_package_run_id,
        )
    # Missing authoritative epochs => not approved.
    assert (
        derive_scientific_approval(
            behavior_name="approach",
            authoritative_epochs=[],
            cursor_event_seq=99,
        )
        is None
    )


def test_proposed_approval_marker_payload_shape(tmp_path: Path) -> None:
    _built, _session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    payload = build_proposed_approval_marker_payload(
        epoch_id="epoch_1",
        behavior_name="approach",
        review_run_id=store.pins.review_run_id,
        parent_package_run_id=store.pins.parent_package_run_id,
        undo_group_id="ug1",
        rejected_task_ids=[approach[0].task_id.encode()],
        retained_task_ids=[approach[1].task_id.encode()],
        first_event_seq=10,
        last_event_seq=15,
        inventory_package_run_id=store.pins.parent_package_run_id,
    )
    raw = payload.to_dict()
    assert raw["n_rejected"] == 1
    assert raw["n_retained"] == 1
    assert raw["epoch_id"] == "epoch_1"
    assert "rejected_task_ids" in raw
    assert "retained_task_ids" in raw


def test_reopened_staging_committed_intent_round_trip(tmp_path: Path) -> None:
    """Deterministic reopen/restore/mark/persist/reload/reconcile contract."""

    _built, session, draft, inventory = _open_writable_draft(tmp_path)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    approach = inventory.by_label("approach")
    previously_rejected = approach[0]
    previously_retained = approach[1]

    # 1. Explicit authoritative approval epoch (caller-supplied; no journal events).
    epoch = _epoch_for(
        store,
        behavior="approach",
        rejected=[previously_rejected.task_id.encode()],
        retained=[previously_retained.task_id.encode()],
        marker_seq=7,
    )
    journal_path = draft.working_dir / CORRECTION_EVENTS_FILENAME
    cursor_path = draft.working_dir / JOURNAL_CURSOR_FILENAME
    journal_before = journal_path.read_text(encoding="utf-8")
    cursor_before = cursor_path.read_text(encoding="utf-8")
    cursor_seq = draft.journal.cursor.cursor_event_seq

    # 2-5. Begin reopened staging, restore prior reject, mark prior retain, persist.
    store.begin_reopened_staging("approach", relative_to_epoch=epoch)
    # Seed the prior rejected mark as pending relative to the epoch, then restore it.
    assert store.mark_rejected(previously_rejected.task_id) is True
    assert store.restore(previously_rejected.task_id) is True
    assert store.mark_rejected(previously_retained.task_id) is True
    store.persist()

    state = store.label_state("approach")
    assert state is not None
    assert state.staging_mode == BULK_STAGING_MODE_REOPENED
    assert state.relative_to_approval_epoch_id == epoch.epoch_id
    assert state.approval_state_cache == BULK_APPROVAL_STATE_REOPENED
    assert store.is_marked(previously_rejected.task_id) is False
    assert store.is_marked(previously_retained.task_id) is True

    run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)

    # 6-7. Reload and reconcile against the same authoritative epoch.
    draft2 = open_working_draft(run_dir, reviewer_id="bulk_1b_reopen_intent")
    store2 = BulkDecisionStore.open_for_draft(draft2, inventory)
    assert store2.label_state("approach") is not None
    assert store2.label_state("approach").staging_mode == BULK_STAGING_MODE_REOPENED
    assert store2.is_marked(previously_retained.task_id) is True
    assert store2.is_marked(previously_rejected.task_id) is False

    views = store2.apply_approval_cache_reconciliation(
        authoritative_epochs=[epoch],
        cursor_event_seq=epoch.last_event_seq,
        persist=True,
    )
    view = views["approach"]
    assert view.scientifically_approved is True
    assert view.active_epoch is not None
    assert view.active_epoch.epoch_id == epoch.epoch_id
    assert view.staging_mode == BULK_STAGING_MODE_REOPENED
    assert view.approval_state_cache == BULK_APPROVAL_STATE_REOPENED
    assert previously_retained.task_id.encode() in view.pending_rejected_task_ids
    assert previously_rejected.task_id.encode() not in view.pending_rejected_task_ids
    # Reconciliation must not overwrite the pending set or misrepresent reopen
    # as newly applied approval.
    assert store2.marked_task_ids("approach") == (previously_retained.task_id.encode(),)
    assert scientific_approval_from_sidecar_alone(store2, "approach") is False

    assert journal_path.read_text(encoding="utf-8") == journal_before
    assert cursor_path.read_text(encoding="utf-8") == cursor_before
    assert draft2.journal.cursor.cursor_event_seq == cursor_seq

    # Missing / incompatible epoch references fail closed.
    with pytest.raises(BulkDecisionError, match="epoch_id is required"):
        store2.begin_reopened_staging(
            "approach",
            relative_to_epoch=AuthoritativeApprovalEpoch(
                epoch_id="",
                behavior_name="approach",
                undo_group_id="ug",
                marker_event_seq=1,
                first_event_seq=1,
                last_event_seq=1,
                rejected_task_ids=(previously_rejected.task_id.encode(),),
                retained_task_ids=(previously_retained.task_id.encode(),),
                parent_package_run_id=store2.pins.parent_package_run_id,
                review_run_id=store2.pins.review_run_id,
            ),
        )
    with pytest.raises(BulkDecisionError, match="review_run_id"):
        store2.begin_reopened_staging(
            "approach",
            relative_to_epoch=AuthoritativeApprovalEpoch(
                epoch_id="bad_epoch",
                behavior_name="approach",
                undo_group_id="ug",
                marker_event_seq=1,
                first_event_seq=1,
                last_event_seq=1,
                rejected_task_ids=(previously_rejected.task_id.encode(),),
                retained_task_ids=(previously_retained.task_id.encode(),),
                parent_package_run_id=store2.pins.parent_package_run_id,
                review_run_id="behavioral_review__other",
            ),
        )
    draft2.lock.release()


# ---------------------------------------------------------------------------
# Marking / persistence cost measurement (representative sizes)
# ---------------------------------------------------------------------------


def _synthetic_inventory(n_tasks: int, package_run_id: str):
    rows = [
        _bout_row(
            package_run_id=package_run_id,
            bout_key=f"t{i}",
            behavior_name="approach" if i % 2 == 0 else "nose_to_body",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=i % 2,
            partner_id=1 - (i % 2),
            start=i * 3,
            end=i * 3 + 1,
        )
        for i in range(n_tasks)
    ]
    return build_bulk_task_inventory(
        pd.DataFrame(rows), package_run_id=package_run_id
    )


def test_measure_marking_and_persistence_costs(tmp_path: Path) -> None:
    """Report staging + atomic persistence costs for representative inventories."""

    results: dict[str, dict[str, float]] = {}
    for n in (500, 5000):
        built = build_mini_review_package(tmp_path / f"n{n}")
        review_root = tmp_path / f"drafts_{n}"
        with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
            session = open_editing_session(
                built["package_dir"],
                require_video=False,
                require_s8_states=True,
            )
        session.enter_editing_mode(f"perf_{n}")
        draft = session.create_draft(review_root=review_root)
        inventory = _synthetic_inventory(n, draft.parent_package_run_id)
        store = BulkDecisionStore.open_for_draft(draft, inventory)
        target = inventory.tasks[n // 2]

        t0 = time.perf_counter()
        store.mark_rejected(target.task_id)
        t1 = time.perf_counter()
        store.restore(target.task_id)
        t2 = time.perf_counter()
        # Second mark measures write-over-existing-sidecar path.
        store.mark_rejected(target.task_id)
        t3 = time.perf_counter()

        results[str(n)] = {
            "first_mark_persist_ms": (t1 - t0) * 1000.0,
            "restore_persist_ms": (t2 - t1) * 1000.0,
            "second_mark_persist_ms": (t3 - t2) * 1000.0,
            "includes_live_ownership_check": True,
        }
        session.close_draft(release_lock=True)

    # Populated sidecar: ~500 rejected marks inside a 5000-task inventory.
    # Seed with one atomic persist so the measured path is an incremental write
    # against an already-populated sidecar (not 500 sequential seed writes).
    built = build_mini_review_package(tmp_path / "n5000_populated")
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session = open_editing_session(
            built["package_dir"],
            require_video=False,
            require_s8_states=True,
        )
    session.enter_editing_mode("perf_populated")
    draft = session.create_draft(review_root=tmp_path / "drafts_populated")
    inventory = _synthetic_inventory(5000, draft.parent_package_run_id)
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    rejected_seed = inventory.tasks[:500]
    by_label: dict[str, set[str]] = {}
    for task in rejected_seed:
        by_label.setdefault(task.behavior_name, set()).add(task.task_id.encode())
    for behavior_name, rejected_ids in by_label.items():
        state = store._ensure_label(behavior_name)
        state.rejected_task_ids = set(rejected_ids)
        state.approval_state_cache = BULK_APPROVAL_STATE_PENDING
    store.persist()
    assert store.counts().marked == 500
    extra = inventory.tasks[500]
    restore_target = rejected_seed[0]

    t0 = time.perf_counter()
    store.mark_rejected(extra.task_id)
    t1 = time.perf_counter()
    store.restore(restore_target.task_id)
    t2 = time.perf_counter()
    results["5000_with_500_rejected"] = {
        "additional_mark_persist_ms": (t1 - t0) * 1000.0,
        "additional_restore_persist_ms": (t2 - t1) * 1000.0,
        "seed_rejected": 500,
        "inventory_tasks": 5000,
        "includes_live_ownership_check": True,
        "includes_atomic_persistence": True,
    }
    session.close_draft(release_lock=True)

    report_path = tmp_path / "bulk_1b_perf.json"
    payload = {
        "storage_environment": "local Windows NTFS tmp_path fixture",
        "includes_atomic_persistence": True,
        "includes_live_ownership_check": True,
        "atomic_mechanism": "tmp + fsync + os.replace via draft._atomic_write_json",
        "results_ms": results,
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Soft sanity only — no hard machine-dependent thresholds beyond generous caps.
    assert results["500"]["first_mark_persist_ms"] < 2000.0
    assert results["5000"]["first_mark_persist_ms"] < 5000.0
    assert results["5000_with_500_rejected"]["additional_mark_persist_ms"] < 5000.0
    assert results["5000_with_500_rejected"]["additional_restore_persist_ms"] < 5000.0
    print("BULK_1B_PERF=" + json.dumps(payload))
