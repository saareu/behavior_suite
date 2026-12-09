"""Increment 1E: scoped batch regeneration, equivalence, and Core acceptance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from behavioral_review.apply import (
    REGEN_STRATEGY_BATCH_BULK_FRAMEWISE,
    REGEN_STRATEGY_SEQUENTIAL,
    is_batchable_bulk_exclusive_event,
)
from behavioral_review.bulk_apply import approve_bulk_label
from behavioral_review.bulk_decisions import (
    BulkDecisionStore,
    decisions_sidecar_path,
    scientific_approval_from_sidecar_alone,
)
from behavioral_review.bulk_reopen import (
    reapprove_bulk_label,
    reconcile_bulk_decisions_after_cursor_move,
    reopen_bulk_label,
)
from behavioral_review.contracts import (
    CHANNEL_EXCLUSIVE,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_EXCLUSIVE_LABEL,
    UNDEFINED_REASON_MANUALLY_REMOVED,
)
from behavioral_review.events import build_event
from behavioral_review.regenerate import regenerate_reviewed_bouts
from tests.behavioral_review._bulk_1e_fixtures import (
    BATCH,
    SEQUENTIAL,
    assert_scientific_equivalence,
    fixture_report_for_session,
    open_scaled_bulk_session,
    scientific_snapshot,
    time_first_approval,
)
from tests.behavioral_review._fixtures import (
    patch_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)
from tests.behavioral_review.test_bulk_review_1c import _direction_labels, _open_1c
from tests.behavioral_review.test_bulk_review_1d import _approve_approach_mixed, _reopen_session


@pytest.fixture(autouse=True)
def _cleanup_1e_eligibility_patches() -> Any:
    yield
    release_held_s9_eligibility_patches()


# ---------------------------------------------------------------------------
# Regeneration strategy unit behavior
# ---------------------------------------------------------------------------


def test_batchable_detection_only_bulk_tagged_exclusive(tmp_path: Path) -> None:
    ordinary = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="1e",
        event_seq=1,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        focal_id=0,
        partner_id=1,
        start_sample_idx=0,
        end_sample_idx=1,
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps({"undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED}),
    )
    bulk = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="1e",
        event_seq=2,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        focal_id=0,
        partner_id=1,
        start_sample_idx=0,
        end_sample_idx=1,
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(
            {
                "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
                "bulk_removal": True,
                "bulk_task_id": "t1",
            }
        ),
    )
    assert is_batchable_bulk_exclusive_event(ordinary) is False
    assert is_batchable_bulk_exclusive_event(bulk) is True
    del tmp_path


def test_batch_strategy_reduces_measured_regenerations(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)

    session.set_projection_regeneration_strategy(REGEN_STRATEGY_SEQUENTIAL)
    seq = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert seq.ok is True
    assert seq.regeneration_count_estimate == 2
    assert seq.regeneration_count_measured == 4  # preview+commit, per removal

    release_held_s9_eligibility_patches()
    _built2, session2, _d2, inv2, store2 = _open_1c(tmp_path / "batch")
    for task in inv2.by_label("approach"):
        store2.mark_rejected(task.task_id)
    session2.set_projection_regeneration_strategy(REGEN_STRATEGY_BATCH_BULK_FRAMEWISE)
    batch = approve_bulk_label(session2, store2, inv2, behavior_name="approach")
    assert batch.ok is True
    assert batch.regeneration_count_estimate == 2
    assert batch.regeneration_count_measured == 2  # one preview + one commit rebuild
    assert batch.regeneration_strategy == REGEN_STRATEGY_BATCH_BULK_FRAMEWISE


def test_ordinary_exclusive_not_batched_with_bulk(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    # Seed one ordinary exclusive write before approval.
    session.set_exclusive_label(
        focal_id=1,
        partner_id=0,
        start_sample_idx=6,
        end_sample_idx=6,
        label="nose_to_body",
    )
    calls = {"n": 0}
    real = regenerate_reviewed_bouts

    def _counting(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return real(*args, **kwargs)

    session.set_projection_regeneration_strategy(REGEN_STRATEGY_BATCH_BULK_FRAMEWISE)
    with patch(
        "behavioral_review.apply.regenerate_reviewed_bouts", side_effect=_counting
    ):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    # Full-chain rebuild must regenerate after ordinary exclusive and after bulk batch.
    assert calls["n"] >= 2
    del built, draft


# ---------------------------------------------------------------------------
# Paired sequential vs optimized equivalence
# ---------------------------------------------------------------------------


def _paired_approve(
    tmp_path: Path,
    *,
    reject_focals: set[int] | None = None,
    reject_all: bool = False,
    behavior_name: str = "approach",
) -> None:
    snaps = {}
    for strategy, leaf in (
        (SEQUENTIAL, "seq"),
        (BATCH, "batch"),
    ):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        tasks = inventory.by_label(behavior_name)
        if reject_all:
            for task in tasks:
                store.mark_rejected(task.task_id)
        elif reject_focals is not None:
            for task in tasks:
                if int(task.focal_id) in reject_focals:
                    store.mark_rejected(task.task_id)
        result = approve_bulk_label(
            session, store, inventory, behavior_name=behavior_name
        )
        assert result.ok is True
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


@pytest.mark.parametrize(
    "case",
    [
        {"reject_focals": set()},
        {"reject_focals": {0}},
        {"reject_focals": {0, 1}},
        {"reject_all": True},
    ],
)
def test_paired_first_approval_equivalence(tmp_path: Path, case: dict[str, Any]) -> None:
    _paired_approve(tmp_path, **case)


def test_paired_engaged_and_mutually_disengaged(tmp_path: Path) -> None:
    for behavior in ("engaged", "mutually_disengaged"):
        _paired_approve(tmp_path / behavior, reject_all=True, behavior_name=behavior)


def test_paired_reapproval_mixed_restore_remove(tmp_path: Path) -> None:
    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        rejected, retained, _ = _approve_approach_mixed(session, inventory, store)
        reopen_bulk_label(session, store, inventory, behavior_name="approach")
        # Restore previously rejected; newly reject previously retained.
        store.restore(rejected.task_id)
        store.mark_rejected(retained.task_id)
        result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        assert result.operation_kind == "reapproval"
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_unchanged_reapproval_noop(tmp_path: Path) -> None:
    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        _approve_approach_mixed(session, inventory, store)
        reopen_bulk_label(session, store, inventory, behavior_name="approach")
        result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        assert result.operation_kind == "unchanged_noop"
        assert result.scientifically_committed is False
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_undo_redo_optimized_approval(tmp_path: Path) -> None:
    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        for task in inventory.by_label("approach"):
            store.mark_rejected(task.task_id)
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        session.undo()
        session.redo()
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_fragmentation_adjacent_geometry(tmp_path: Path) -> None:
    """Reject one of two adjacent approach intervals; compare bout inventories."""

    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = open_scaled_bulk_session(
            tmp_path / leaf,
            n_approach_tasks_per_focal=4,
            bout_len=2,
            strategy=strategy,
        )
        tasks = inventory.by_label("approach")
        # Reject every other task on both focals to create fragmentation.
        for index, task in enumerate(tasks):
            if index % 2 == 0:
                store.mark_rejected(task.task_id)
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_same_event_sequence_exact_reviewed_bout_ids(tmp_path: Path) -> None:
    """Same journal + baseline must yield identical reviewed bout_id strings."""

    from tests.behavioral_review._bulk_1e_fixtures import (
        assert_exact_reviewed_bout_identity,
        replay_same_events_both_strategies,
    )

    built, session, draft, inventory, store = _open_1c(tmp_path)
    session.set_projection_regeneration_strategy(BATCH)
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    seq_bouts, batch_bouts, seq_n, batch_n = replay_same_events_both_strategies(session)
    assert_exact_reviewed_bout_identity(seq_bouts, batch_bouts)
    assert seq_n >= batch_n
    assert batch_n >= 1
    del built, draft


def test_paired_neighboring_removals_and_potential_merge(tmp_path: Path) -> None:
    """Reject neighboring approach intervals; retained neighbors stay comparable."""

    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = open_scaled_bulk_session(
            tmp_path / leaf,
            n_approach_tasks_per_focal=6,
            bout_len=2,
            strategy=strategy,
        )
        tasks = inventory.by_label("approach")
        # Reject two neighboring tasks on focal 0; leave focal 1 accepted.
        focal0 = [t for t in tasks if int(t.focal_id) == 0]
        store.mark_rejected(focal0[1].task_id)
        store.mark_rejected(focal0[2].task_id)
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_multi_epoch_and_later_status_target(tmp_path: Path) -> None:
    """Two approval groups + later status targeting remain strategy-equivalent."""

    from behavioral_review.contracts import STATUS_REJECTED

    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        rejected, retained, _ = _approve_approach_mixed(session, inventory, store)
        engaged = inventory.by_label("engaged")[0]
        store.mark_rejected(engaged.task_id)
        eng = approve_bulk_label(session, store, inventory, behavior_name="engaged")
        assert eng.ok is True
        # Subsequent status targeting against retained approach source lineage.
        session.set_bout_review_status(
            target_bout_id=str(retained.source_s8_bout_id),
            status=STATUS_REJECTED,
            target_bout_id_kind="source_s8_bout_id",
            channel=CHANNEL_EXCLUSIVE,
        )
        # Ordinary geometry-dependent exclusive write after bulk groups.
        session.set_exclusive_label(
            focal_id=1,
            partner_id=0,
            start_sample_idx=6,
            end_sample_idx=6,
            label="nose_to_body",
        )
        snaps[strategy] = scientific_snapshot(session)
        del built, draft, rejected
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_reapproval_then_geometry_voiding(tmp_path: Path) -> None:
    """Mixed restore/remove then ordinary edit (R9 touch) under both strategies."""

    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        rejected, retained, _ = _approve_approach_mixed(session, inventory, store)
        reopen_bulk_label(session, store, inventory, behavior_name="approach")
        store.restore(rejected.task_id)
        store.mark_rejected(retained.task_id)
        result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        # Paint over restored approach cells to exercise geometry-sensitive voiding.
        session.set_exclusive_label(
            focal_id=int(rejected.focal_id),
            partner_id=int(rejected.partner_id),
            start_sample_idx=int(rejected.start_sample_idx),
            end_sample_idx=int(rejected.end_sample_idx),
            label="nose_to_body",
        )
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_paired_carried_forward_and_same_value_ownership(tmp_path: Path) -> None:
    """Same-value Detailed Review blocks unsafe restore; carried residual preserved."""

    snaps = {}
    for strategy, leaf in ((SEQUENTIAL, "seq"), (BATCH, "batch")):
        release_held_s9_eligibility_patches()
        built, session, draft, inventory, store = _open_1c(tmp_path / leaf)
        session.set_projection_regeneration_strategy(strategy)
        rejected, retained, _ = _approve_approach_mixed(session, inventory, store)
        # Later same-value Detailed Review ownership transfer risk on rejected cells.
        session.set_exclusive_label(
            focal_id=int(rejected.focal_id),
            partner_id=int(rejected.partner_id),
            start_sample_idx=int(rejected.start_sample_idx),
            end_sample_idx=int(rejected.end_sample_idx),
            label=LABEL_UNDEFINED_VALUE,
        )
        reopen_bulk_label(session, store, inventory, behavior_name="approach")
        store.restore(rejected.task_id)
        blocked = reapprove_bulk_label(
            session, store, inventory, behavior_name="approach"
        )
        assert blocked.ok is False
        assert blocked.conflicts
        # Preserve residual without ownership transfer: keep rejected residual,
        # newly reject previously retained task.
        store.mark_rejected(rejected.task_id)
        store.mark_rejected(retained.task_id)
        result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
        assert result.ok is True
        snaps[strategy] = scientific_snapshot(session)
        del built, draft
    assert_scientific_equivalence(snaps[SEQUENTIAL], snaps[BATCH])


def test_batch_flushes_before_trim_lookup(tmp_path: Path) -> None:
    """Deferred bulk batch must regenerate before trim/split/merge lookup."""

    from unittest.mock import patch as _patch

    from behavioral_review.apply import replay_active_correction_chain
    from behavioral_review.contracts import OP_TRIM_BOUT_BOUNDARY
    from behavioral_review.events import build_event
    from behavioral_review.regenerate import regenerate_reviewed_bouts

    built, session, draft, inventory, store = _open_1c(tmp_path)
    session.set_projection_regeneration_strategy(BATCH)
    task = inventory.by_label("approach")[0]
    store.mark_rejected(task.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert session.baseline_states is not None
    active = list(draft.journal.active_events())
    # Append a trim against a remaining source bout after the bulk group.
    retained = next(t for t in inventory.by_label("approach") if t.task_id != task.task_id)
    trim = build_event(
        op=OP_TRIM_BOUT_BOUNDARY,
        reviewer_id="1e",
        event_seq=int(active[-1].event_seq) + 1,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        target_bout_id=str(retained.source_s8_bout_id),
        target_bout_id_kind="source_s8_bout_id",
        payload_json=json.dumps(
            {
                "new_start_sample_idx": int(retained.start_sample_idx) + 1,
                "new_end_sample_idx": int(retained.end_sample_idx),
                "fill_label": "mutually_disengaged",
            }
        ),
    )
    chain = [*active, trim]
    order: list[str] = []
    real = regenerate_reviewed_bouts

    def _counting(*args: Any, **kwargs: Any):
        order.append("regen")
        return real(*args, **kwargs)

    with _patch(
        "behavioral_review.apply.regenerate_reviewed_bouts", side_effect=_counting
    ):
        replay_active_correction_chain(
            session.baseline_states,
            chain,
            review_run_id=draft.review_run_id,
            parent_package_run_id=session.package_run_id,
            source_s8_run_id=session.inspection.source.source_s8.run_id,
            source_s7_run_id=session.inspection.source.source_s7_run_id,
            source_s6_run_id=session.inspection.source.source_s6_run_id,
            automated_bouts=session.inspection.source.behavior_bouts,
            sync_index=session.inspection.source.sync_index,
            regeneration_strategy=BATCH,
        )
    # At least: flush before trim lookup, then post-trim regeneration.
    assert len(order) >= 2
    del built


def test_expected_label_preconditions_remain_ordered(tmp_path: Path) -> None:
    """Conditional expected_label checks still fail in original event order."""

    from behavioral_review.apply import replay_active_correction_chain
    from behavioral_review.contracts import EditingError
    from behavioral_review.events import build_event

    built, session, draft, inventory, store = _open_1c(tmp_path)
    assert session.baseline_states is not None
    task = inventory.by_label("approach")[0]
    good = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="1e",
        event_seq=1,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(
            {
                "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
                "expected_label": task.behavior_name,
                "bulk_removal": True,
                "bulk_task_id": task.task_id.encode(),
            }
        ),
    )
    bad = build_event(
        op=OP_SET_EXCLUSIVE_LABEL,
        reviewer_id="1e",
        event_seq=2,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        label=LABEL_UNDEFINED_VALUE,
        payload_json=json.dumps(
            {
                "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
                "expected_label": "approach",  # already undefined after first write
                "bulk_removal": True,
                "bulk_task_id": "second",
            }
        ),
    )
    for strategy in (SEQUENTIAL, BATCH):
        with pytest.raises(EditingError, match="expected_label"):
            replay_active_correction_chain(
                session.baseline_states.copy(),
                [good, bad],
                review_run_id="rid",
                parent_package_run_id=session.package_run_id,
                source_s8_run_id=session.inspection.source.source_s8.run_id,
                source_s7_run_id=session.inspection.source.source_s7_run_id,
                source_s6_run_id=session.inspection.source.source_s6_run_id,
                automated_bouts=session.inspection.source.behavior_bouts,
                sync_index=session.inspection.source.sync_index,
                regeneration_strategy=strategy,
            )
    del built, draft, store


def test_default_strategy_is_batch_bulk_framewise() -> None:
    from behavioral_review.apply import DEFAULT_REGENERATION_STRATEGY
    from behavioral_review.editing import EditingSession

    assert DEFAULT_REGENERATION_STRATEGY == REGEN_STRATEGY_BATCH_BULK_FRAMEWISE
    assert (
        EditingSession.__dataclass_fields__[
            "projection_regeneration_strategy"
        ].default
        == REGEN_STRATEGY_BATCH_BULK_FRAMEWISE
    )


# ---------------------------------------------------------------------------
# Lifecycle / acceptance / ownership preservations
# ---------------------------------------------------------------------------


def test_headless_core_acceptance_scenario(tmp_path: Path) -> None:
    """Full Sprint 1 Core headless acceptance path (synthetic eligibility)."""

    built, session, draft, inventory, store = _open_1c(tmp_path)
    session.set_projection_regeneration_strategy(BATCH)

    # 1-2 inventory already constructed.
    assert len(inventory.tasks) >= 4
    # 3 mark pending rejections for A=approach
    approach = inventory.by_label("approach")
    rejected_a = next(t for t in approach if t.focal_id == 0)
    store.mark_rejected(rejected_a.task_id)
    # 4 persist + reload pending
    raw = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    assert rejected_a.task_id.encode() in raw
    store2 = BulkDecisionStore.open_for_draft(draft, inventory)
    assert store2.is_marked(rejected_a.task_id)

    # 5 approve A
    a_result = approve_bulk_label(session, store2, inventory, behavior_name="approach")
    assert a_result.ok is True
    # 6 approve B=engaged
    engaged = inventory.by_label("engaged")
    store2.mark_rejected(engaged[0].task_id)
    b_result = approve_bulk_label(session, store2, inventory, behavior_name="engaged")
    assert b_result.ok is True

    # 7 unrelated Detailed Review correction
    session.set_exclusive_label(
        focal_id=1,
        partner_id=0,
        start_sample_idx=6,
        end_sample_idx=6,
        label="nose_to_body",
    )

    # 8 reopen A
    reopen = reopen_bulk_label(session, store2, inventory, behavior_name="approach")
    assert reopen.ok is True
    # 9 change intent: restore A rejection by unmarking
    store2.restore(rejected_a.task_id)
    retained_a = next(t for t in approach if t.focal_id == 1)
    store2.mark_rejected(retained_a.task_id)

    # 10 close/reopen before reapproval
    review_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    session2, draft2, inventory2, store3 = _reopen_session(tmp_path, built, review_dir)
    session2.set_projection_regeneration_strategy(BATCH)

    # 11 reapprove A
    reopen_bulk_label(session2, store3, inventory2, behavior_name="approach")
    # pending should still reflect reopened edits after reopen staging
    reapprove = reapprove_bulk_label(
        session2, store3, inventory2, behavior_name="approach"
    )
    assert reapprove.ok is True

    # 12 preserve B
    assert any(
        e.op == OP_BULK_LABEL_APPROVAL
        for e in draft2.journal.active_events()
    )
    engaged_cells = _direction_labels(
        session2.current_reviewed_states(),
        engaged[0].focal_id,
        engaged[0].partner_id,
        engaged[0].start_sample_idx,
        engaged[0].end_sample_idx,
    )
    assert set(engaged_cells["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}

    # 13 ownership conflict: later same-value write blocks unsafe restoration path
    # (covered densely in 1D; here verify B science + unrelated write remain)
    nose = _direction_labels(session2.current_reviewed_states(), 1, 0, 6, 6)
    assert set(nose["behavior_label"].astype(str)) == {"nose_to_body"}

    # 14 undo/redo reapproval
    session2.undo()
    session2.redo()

    # 15 reconcile pending
    reconcile_bulk_decisions_after_cursor_move(session2, store3, inventory2)

    # 16 close/reopen complete draft
    session2.close_draft(release_lock=True)
    session3, draft3, inventory3, store4 = _reopen_session(
        tmp_path / "final", built, review_dir
    )
    assert scientific_approval_from_sidecar_alone(store4, "approach") is False

    # 17 publish
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        published = session3.publish_reviewed_run()
    assert published is not None
    del draft3, inventory3


def test_fault_preview_failure_preserves_pending(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    session.set_projection_regeneration_strategy(BATCH)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    cursor_before = draft.journal.cursor.cursor_event_seq
    sidecar_before = decisions_sidecar_path(draft).read_text(encoding="utf-8")
    with patch(
        "behavioral_review.bulk_apply.replay_active_correction_chain",
        side_effect=RuntimeError("preview boom"),
    ):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(draft).read_text(encoding="utf-8") == sidecar_before


def test_stale_pending_intent_blocks_optimized_reapproval(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    session.set_projection_regeneration_strategy(BATCH)
    rejected, retained, _ = _approve_approach_mixed(session, inventory, store)
    reopen_bulk_label(session, store, inventory, behavior_name="approach")
    # Force a scientific reapproval path (not unchanged_noop).
    store.restore(rejected.task_id)
    store.mark_rejected(retained.task_id)

    calls = {"n": 0}
    from behavioral_review import bulk_reopen as br

    real_dry = br._dry_run_projection

    def _dry_then_mutate(sess: Any, events: Any) -> int:
        n = real_dry(sess, events)
        # After preview, change pending intent away from the prepared snapshot.
        store.restore(retained.task_id)
        store.mark_rejected(rejected.task_id)
        calls["n"] += 1
        return n

    with patch.object(br, "_dry_run_projection", side_effect=_dry_then_mutate):
        result = reapprove_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert "Pending decision set changed" in str(result.validation_error)
    assert calls["n"] == 1
    del built, draft


# ---------------------------------------------------------------------------
# Soft performance evidence (not correctness gates)
# ---------------------------------------------------------------------------


def test_performance_evidence_scaled_batch_vs_sequential(tmp_path: Path) -> None:
    """Retain 1/10/50 evidence shape and extend 0/100/250 + mixed/longer where practical.

    Soft evidence only. Windows ``os.replace`` PermissionError during rapid sidecar
    marking is recorded (not auto-retried) and does not rewrite production I/O.
    """

    from statistics import median

    from tests.behavioral_review._bulk_1e_fixtures import time_reapproval

    rows: list[dict[str, Any]] = []
    io_incidents: list[dict[str, Any]] = []
    # Keep prior 1/10/50 sizes and extend 0/100/250.
    # Sequential at 250 framewise regenerations is expected to be expensive; run
    # batch for 250 and record sequential omission as a practical limitation.
    # Single timed run per cell avoids extra sidecar replace thrash on NTFS.
    cases = (
        (0, 5, True),
        (1, 5, True),
        (10, 10, True),
        (50, 30, True),
        (100, 60, True),
        (250, 130, False),
    )

    def _time_case(
        *,
        reject: int,
        n_per: int,
        strategy: str,
        leaf: str,
    ) -> tuple[Any, Any] | None:
        release_held_s9_eligibility_patches()
        try:
            built, session, draft, inventory, store = open_scaled_bulk_session(
                tmp_path / leaf,
                n_approach_tasks_per_focal=n_per,
                bout_len=2,
                strategy=strategy,  # type: ignore[arg-type]
            )
            timing = time_first_approval(
                session,
                store,
                inventory,
                behavior_name="approach",
                reject_count=reject,
            )
            report = fixture_report_for_session(
                built=built,
                inventory=inventory,
                draft=draft,
                behavior_name="approach",
                n_scientific_framewise_changes=reject,
            )
            return timing, report
        except PermissionError as exc:
            io_incidents.append(
                {
                    "phase": "scaled_first_approval",
                    "reject": reject,
                    "strategy": strategy,
                    "leaf": leaf,
                    "error": repr(exc),
                }
            )
            return None

    completed_batch_sizes: set[int] = set()
    for reject, n_per, include_sequential in cases:
        seq_walls: list[float] = []
        batch_walls: list[float] = []
        seq_meas = batch_meas = None
        report = None
        strategies: tuple[str, ...] = (
            (SEQUENTIAL, BATCH) if include_sequential else (BATCH,)
        )
        for strategy in strategies:
            timed = _time_case(
                reject=reject,
                n_per=n_per,
                strategy=strategy,
                leaf=f"{reject}_{strategy}",
            )
            if timed is None:
                continue
            timing, report = timed
            if strategy == SEQUENTIAL:
                seq_walls.append(timing.wall_clock_ms)
                seq_meas = timing.regeneration_count_measured
                assert seq_meas == (2 if reject == 0 else reject * 2)
            else:
                batch_walls.append(timing.wall_clock_ms)
                batch_meas = timing.regeneration_count_measured
                assert batch_meas == 2
                completed_batch_sizes.add(reject)
        rows.append(
            {
                "framewise_changes": reject,
                "sequential_measured": seq_meas,
                "batch_measured": batch_meas,
                "sequential_wall_ms_median": (
                    median(seq_walls)
                    if seq_walls
                    else (
                        "omitted_impractical"
                        if not include_sequential
                        else "io_or_setup_miss"
                    )
                ),
                "batch_wall_ms_median": (
                    median(batch_walls) if batch_walls else "io_or_setup_miss"
                ),
                "reps": 1,
                "report": report,
            }
        )

    # Retained core evidence sizes must complete under batch.
    missing_core = {1, 10, 50} - completed_batch_sizes
    assert not missing_core, (
        f"Missing core batch evidence sizes {sorted(missing_core)}; "
        f"windows_io_incidents={io_incidents}"
    )

    # Mixed reapproval benchmark (restore + new removal) under both strategies.
    mixed_rows = []
    for strategy in (SEQUENTIAL, BATCH):
        release_held_s9_eligibility_patches()
        try:
            built, session, draft, inventory, store = open_scaled_bulk_session(
                tmp_path / f"mixed_{strategy}",
                n_approach_tasks_per_focal=20,
                bout_len=2,
                strategy=strategy,
            )
            tasks = inventory.by_label("approach")
            for task in tasks[:8]:
                store.mark_rejected(task.task_id)
            first = approve_bulk_label(
                session, store, inventory, behavior_name="approach"
            )
            assert first.ok is True
            reopen_bulk_label(session, store, inventory, behavior_name="approach")
            store.restore(tasks[0].task_id)
            store.mark_rejected(tasks[8].task_id)
            timing = time_reapproval(
                session, store, inventory, behavior_name="approach"
            )
            mixed_rows.append(
                {
                    "strategy": strategy,
                    "timing": timing,
                    "report": fixture_report_for_session(
                        built=built,
                        inventory=inventory,
                        draft=draft,
                        behavior_name="approach",
                        n_scientific_framewise_changes=2,
                    ),
                }
            )
        except PermissionError as exc:
            io_incidents.append(
                {
                    "phase": "mixed_reapproval",
                    "strategy": strategy,
                    "error": repr(exc),
                }
            )

    # Longer active history: two labels + detailed write + reapproval under batch.
    longer = None
    longer_report = None
    release_held_s9_eligibility_patches()
    try:
        built, session, draft, inventory, store = open_scaled_bulk_session(
            tmp_path / "longer_batch",
            n_approach_tasks_per_focal=25,
            bout_len=2,
            strategy=BATCH,
        )
        for task in inventory.by_label("approach")[:12]:
            store.mark_rejected(task.task_id)
        assert approve_bulk_label(
            session, store, inventory, behavior_name="approach"
        ).ok
        engaged = inventory.by_label("engaged")
        if engaged:
            store.mark_rejected(engaged[0].task_id)
            assert approve_bulk_label(
                session, store, inventory, behavior_name="engaged"
            ).ok
        # Longer active history already includes approach + engaged epochs.
        # Reapprove with one additional rejection among previously retained tasks.
        reopen_bulk_label(session, store, inventory, behavior_name="approach")
        approach_tasks = inventory.by_label("approach")
        newly = approach_tasks[20]
        store.mark_rejected(newly.task_id)
        longer = time_reapproval(session, store, inventory, behavior_name="approach")
        longer_report = fixture_report_for_session(
            built=built,
            inventory=inventory,
            draft=draft,
            behavior_name="approach",
            n_scientific_framewise_changes=1,
        )
    except PermissionError as exc:
        io_incidents.append(
            {
                "phase": "longer_active_history",
                "strategy": BATCH,
                "error": repr(exc),
            }
        )
    print(
        "1E extended perf evidence (local tmp_path):",
        "scaled=",
        rows,
        "mixed_reapproval=",
        mixed_rows,
        "longer_active=",
        {"timing": longer, "report": longer_report},
        "windows_io_incidents=",
        io_incidents,
    )


def test_chain_replay_invocation_counts_inclusive(tmp_path: Path) -> None:
    """Measured regeneration counts are inclusive of nested regenerate calls."""

    built, session, draft, inventory, store = open_scaled_bulk_session(
        tmp_path,
        n_approach_tasks_per_focal=5,
        bout_len=2,
        strategy=BATCH,
    )
    tasks = inventory.by_label("approach")[:5]
    for task in tasks:
        store.mark_rejected(task.task_id)
    # Build events via approval compile path indirectly.
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    # Inclusive: preview regenerations + commit rebuild regenerations.
    preview = int(result.timing_ms.get("projection_preview_regeneration_count", 0))
    commit = int(result.timing_ms.get("commit_rebuild_regeneration_count", 0))
    assert result.regeneration_count_measured == preview + commit
    assert preview == 1
    assert commit == 1
    del built, draft

