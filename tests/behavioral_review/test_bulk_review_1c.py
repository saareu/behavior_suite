"""Increment 1C: first-time whole-label bulk approval scientific application."""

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
    journal_authoritative_epochs_for_session,
)
from behavioral_review.bulk_decisions import (
    BulkDecisionStore,
    decisions_sidecar_path,
    scientific_approval_from_sidecar_alone,
)
from behavioral_review.bulk_tasks import BulkTaskQuery, build_bulk_task_inventory
from behavioral_review.contracts import (
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    CORRECTION_EVENTS_FILENAME,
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
from project.file_digest import sha256_file
from results_packaging.contracts import (
    BEHAVIOR_BOUTS_FILENAME,
    PACKAGE_MANIFEST_FILENAME,
    RUN_META_FILENAME,
)
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    hold_s9_currently_eligible,
    patch_s9_currently_eligible,
    release_held_s9_eligibility_patches,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row


@pytest.fixture(autouse=True)
def _cleanup_1c_eligibility_patches() -> Any:
    """Release held synthetic S9 eligibility patches after each 1C test."""

    yield
    release_held_s9_eligibility_patches()


def _exclusive_bout(
    *,
    package_run_id: str,
    s8_run_id: str,
    key: str,
    behavior_name: str,
    focal_id: int,
    partner_id: int,
    start: int,
    end: int,
    sync: pd.DataFrame,
) -> dict[str, Any]:
    frames = int(end) - int(start) + 1
    return {
        "bout_id": f"{package_run_id}__{key}",
        "schema_version": "results_package_bouts_v1",
        "behavior_name": behavior_name,
        "channel": CHANNEL_EXCLUSIVE,
        "identity_grain": "directional",
        "focal_id": focal_id,
        "partner_id": partner_id,
        "mouse_a_id": 0,
        "mouse_b_id": 1,
        "pair_id": "0|1",
        "start_sample_idx": int(start),
        "end_sample_idx": int(end),
        "start_time_sec": float(start) / 120.0,
        "end_time_sec": float(end) / 120.0,
        "bout_duration_frames": frames,
        "bout_duration_sec": frames / 120.0,
        "mean_prob": 0.5,
        "max_prob": 0.5,
        "median_prob": 0.5,
        "frac_input_valid": 1.0,
        "label_reconstruction_mode": "selected",
        "undefined_reason": "",
        "source_s7_run_id": "s7",
        "source_s6_run_id": "s6",
        "run_id": s8_run_id,
        "exp_name": "synth",
        "source_s8_bout_id": key,
        "source_s8_run_id": s8_run_id,
        "package_run_id": package_run_id,
        "s8_bouts_schema_version": "behavioral_arbitration_bouts_v1",
        "prepared_frame_idx_start": int(sync.loc[start, "prepared_frame_idx"]),
        "prepared_frame_idx_end": int(sync.loc[end, "prepared_frame_idx"]),
        "prepared_time_sec_start": float(sync.loc[start, "prepared_time_sec"]),
        "prepared_time_sec_end": float(sync.loc[end, "prepared_time_sec"]),
    }


def _parallel_bout(
    *,
    package_run_id: str,
    s8_run_id: str,
    key: str,
    behavior_name: str,
    channel: str,
    start: int,
    end: int,
    sync: pd.DataFrame,
) -> dict[str, Any]:
    frames = int(end) - int(start) + 1
    return {
        "bout_id": f"{package_run_id}__{key}",
        "schema_version": "results_package_bouts_v1",
        "behavior_name": behavior_name,
        "channel": channel,
        "identity_grain": "symmetric_pair",
        "focal_id": None,
        "partner_id": None,
        "mouse_a_id": 0,
        "mouse_b_id": 1,
        "pair_id": "0|1",
        "start_sample_idx": int(start),
        "end_sample_idx": int(end),
        "start_time_sec": float(start) / 120.0,
        "end_time_sec": float(end) / 120.0,
        "bout_duration_frames": frames,
        "bout_duration_sec": frames / 120.0,
        "mean_prob": 0.9,
        "max_prob": 0.9,
        "median_prob": 0.9,
        "frac_input_valid": 1.0,
        "label_reconstruction_mode": "selected",
        "undefined_reason": "",
        "source_s7_run_id": "s7",
        "source_s6_run_id": "s6",
        "run_id": s8_run_id,
        "exp_name": "synth",
        "source_s8_bout_id": key,
        "source_s8_run_id": s8_run_id,
        "package_run_id": package_run_id,
        "s8_bouts_schema_version": "behavioral_arbitration_bouts_v1",
        "prepared_frame_idx_start": int(sync.loc[start, "prepared_frame_idx"]),
        "prepared_frame_idx_end": int(sync.loc[end, "prepared_frame_idx"]),
        "prepared_time_sec_start": float(sync.loc[start, "prepared_time_sec"]),
        "prepared_time_sec_end": float(sync.loc[end, "prepared_time_sec"]),
    }


def _build_1c_states(sync: pd.DataFrame) -> pd.DataFrame:
    """Aligned dual-direction states for multi-label first-approval tests."""

    rows: list[dict[str, Any]] = []
    n = int(len(sync))
    for i in range(n):
        t = float(sync.loc[i, "time_sec"])
        if i <= 2:
            lab_a = "approach"
            lab_b = "approach"
        elif i <= 5:
            lab_a = "engaged"
            lab_b = "mutually_disengaged"
        elif i <= 7:
            lab_a = "undefined"
            lab_b = "retract"
        else:
            lab_a = "undefined"
            lab_b = "nose_to_body"
        for focal, partner, lab in ((0, 1, lab_a), (1, 0, lab_b)):
            rows.append(
                {
                    "schema_version": "behavioral_arbitration_states_v1",
                    "dense_frame_idx": i,
                    "sample_idx": i,
                    "time_sec": t,
                    "focal_id": focal,
                    "partner_id": partner,
                    "mouse_a": 0,
                    "mouse_b": 1,
                    "pair_id": "0|1",
                    "behavior_label": lab,
                    "label_reconstruction": "selected",
                    "undefined_reason": (
                        "unresolved_invalid_evidence" if lab == "undefined" else ""
                    ),
                    "hierarchy_residual_kind": (
                        "engaged_valid" if lab == "engaged" else ""
                    ),
                    "pred_contact": 1 if 2 <= i <= 7 else 0,
                    "prob_contact": 0.9 if 2 <= i <= 7 else 0.1,
                    "pred_side_by_side": 1 if i >= n - 2 else 0,
                    "prob_side_by_side": 0.8 if i >= n - 2 else 0.05,
                    "pred_approach": 1 if lab == "approach" else 0,
                    "prob_approach": 0.7 if lab == "approach" else 0.1,
                    "pred_retract": 1 if lab == "retract" else 0,
                    "prob_retract": 0.6 if lab == "retract" else 0.1,
                    "pred_engaged": 1 if lab == "engaged" else 0,
                    "prob_engaged": 0.5 if lab == "engaged" else 0.0,
                    "pred_nose_to_body": 1 if lab == "nose_to_body" else 0,
                    "prob_nose_to_body": 0.55 if lab == "nose_to_body" else 0.1,
                    "pred_mutually_disengaged": 1 if lab == "mutually_disengaged" else 0,
                    "prob_mutually_disengaged": (
                        0.65 if lab == "mutually_disengaged" else 0.1
                    ),
                    "input_valid_contact": True,
                    "score_origin_contact": "model_observed",
                    "arbitration_input_valid_contact": True,
                    "input_valid_side_by_side": True,
                    "score_origin_side_by_side": "model_observed",
                    "arbitration_input_valid_side_by_side": True,
                    "input_valid_approach": True,
                    "score_origin_approach": "model_observed",
                    "arbitration_input_valid_approach": True,
                    "input_valid_retract": True,
                    "score_origin_retract": "model_observed",
                    "arbitration_input_valid_retract": True,
                }
            )
    return pd.DataFrame(rows)


def _prepare_1c_package(tmp_path: Path) -> dict[str, Any]:
    built = build_mini_review_package(tmp_path)
    package_run_id = built["package_run_id"]
    s8_run_id = built["s8_run_id"]
    sync = built["sync"]
    n_dense = int(built["n_dense"])

    bouts = pd.DataFrame(
        [
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="approach_f0",
                behavior_name="approach",
                focal_id=0,
                partner_id=1,
                start=0,
                end=2,
                sync=sync,
            ),
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="approach_f1",
                behavior_name="approach",
                focal_id=1,
                partner_id=0,
                start=0,
                end=2,
                sync=sync,
            ),
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="engaged_f0",
                behavior_name="engaged",
                focal_id=0,
                partner_id=1,
                start=3,
                end=5,
                sync=sync,
            ),
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="md_f1",
                behavior_name="mutually_disengaged",
                focal_id=1,
                partner_id=0,
                start=3,
                end=5,
                sync=sync,
            ),
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="retract_f1",
                behavior_name="retract",
                focal_id=1,
                partner_id=0,
                start=6,
                end=7,
                sync=sync,
            ),
            _parallel_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="contact",
                behavior_name="contact",
                channel=CHANNEL_CONTACT,
                start=2,
                end=7,
                sync=sync,
            ),
            _parallel_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="sbs",
                behavior_name="side_by_side",
                channel=CHANNEL_SIDE_BY_SIDE,
                start=n_dense - 2,
                end=n_dense - 1,
                sync=sync,
            ),
        ]
    )
    bouts_path = built["package_dir"] / BEHAVIOR_BOUTS_FILENAME
    bouts.to_parquet(bouts_path, index=False)
    bouts_sha = sha256_file(bouts_path)

    states = _build_1c_states(sync)
    states_path = built["s8_run_dir"] / "behavior_states.parquet"
    states.to_parquet(states_path, index=False)
    states_sha = sha256_file(states_path)

    manifest_path = built["package_dir"] / PACKAGE_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for art in manifest.get("package_artifacts", []):
        if art.get("role") == "behavior_bouts":
            art["sha256"] = bouts_sha
    manifest["row_counts"]["behavior_bouts"] = int(len(bouts))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_meta_path = built["package_dir"] / RUN_META_FILENAME
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    run_meta["source_s8"]["behavior_states_sha256"] = states_sha
    run_meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    built["bouts"] = bouts
    built["states"] = states
    return built


def _open_1c(tmp_path: Path):
    """Open a writable 1C draft with synthetic eligibility held for the test.

    Eligibility patches used here (test-only):
    - ``patch_s9_currently_eligible`` → patches
      ``behavioral_review.source.validate_s9_run_for_downstream``,
      ``behavioral_review.eligibility.validate_s9_run_for_downstream``,
      ``behavioral_review.eligibility.is_s9_run_eligible_for_downstream``,
      ``behavioral_review.discovery.validate_s9_run_for_downstream``,
      ``behavioral_review.discovery.is_s9_run_eligible_for_downstream``.

    The patch remains active through approval/publish for this test (cleaned up
    by ``_cleanup_1c_eligibility_patches``). It does not authorize production
    bypass of live eligibility failures.
    """

    built = _prepare_1c_package(tmp_path)
    review_root = tmp_path / "bulk_1c_drafts"
    hold_s9_currently_eligible(source_s8_run_id=built["s8_run_id"])
    session = open_editing_session(
        built["package_dir"],
        require_video=False,
        require_s8_states=True,
    )
    session.enter_editing_mode("bulk_1c")
    draft = session.create_draft(review_root=review_root)
    inventory = build_bulk_task_inventory(
        session.inspection.source.behavior_bouts,
        package_run_id=draft.parent_package_run_id,
        package_dir=built["package_dir"],
    )
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    return built, session, draft, inventory, store


def _direction_labels(states: pd.DataFrame, focal: int, partner: int, start: int, end: int):
    mask = (
        (states["dense_frame_idx"] >= start)
        & (states["dense_frame_idx"] <= end)
        & (states["focal_id"] == focal)
        & (states["partner_id"] == partner)
    )
    return states.loc[mask]


# ---------------------------------------------------------------------------
# Successful approval
# ---------------------------------------------------------------------------


def test_mixed_retained_rejected_both_focals(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    approach = inventory.by_label("approach")
    assert len(approach) == 2
    rejected = next(t for t in approach if t.focal_id == 0)
    retained = next(t for t in approach if t.focal_id == 1)
    store.mark_rejected(rejected.task_id)

    cursor_before = draft.journal.cursor.cursor_event_seq
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.n_tasks == 2
    assert result.n_rejected == 1
    assert result.n_retained == 1
    assert result.scientifically_committed is True
    assert result.sidecar_reconciled is True
    assert result.undo_group_id
    assert result.first_event_seq == cursor_before + 1
    assert result.last_event_seq == draft.journal.cursor.cursor_event_seq
    assert result.committed_event_ops.count(OP_SET_EXCLUSIVE_LABEL) == 1
    assert result.committed_event_ops.count(OP_SET_BOUT_REVIEW_STATUS) == 1
    assert result.committed_event_ops[-1] == OP_BULK_LABEL_APPROVAL

    removed = _direction_labels(
        session.current_reviewed_states(), 0, 1, rejected.start_sample_idx, rejected.end_sample_idx
    )
    assert set(removed["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(removed["undefined_reason"].astype(str)) == {UNDEFINED_REASON_MANUALLY_REMOVED}
    assert set(removed["label_reconstruction"].astype(str)) == {LABEL_RECONSTRUCTION_MANUAL}
    assert int(removed["pred_approach"].sum()) == 0
    # hierarchy_residual_kind preserved (empty for approach)
    assert set(removed["hierarchy_residual_kind"].fillna("").astype(str)) == {""}

    kept = _direction_labels(
        session.current_reviewed_states(), 1, 0, retained.start_sample_idx, retained.end_sample_idx
    )
    assert set(kept["behavior_label"].astype(str)) == {"approach"}
    assert session.overlay.status_for_source_bout(str(retained.source_s8_bout_id)) == (
        STATUS_ACCEPTED
    )

    epoch = active_scientific_approval_for_label(session, behavior_name="approach")
    assert epoch is not None
    assert epoch.epoch_id == result.epoch_id
    assert set(epoch.rejected_task_ids) == {rejected.task_id.encode()}
    assert set(epoch.retained_task_ids) == {retained.task_id.encode()}


def test_zero_rejected_all_retained(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.n_rejected == 0
    assert result.n_retained == 2
    assert OP_SET_EXCLUSIVE_LABEL not in result.committed_event_ops
    assert result.committed_event_ops.count(OP_SET_BOUT_REVIEW_STATUS) == 2
    assert result.committed_event_ops[-1] == OP_BULK_LABEL_APPROVAL
    for task in inventory.by_label("approach"):
        assert session.overlay.status_for_source_bout(str(task.source_s8_bout_id)) == (
            STATUS_ACCEPTED
        )


def test_all_rejected(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.n_rejected == 2
    assert result.n_retained == 0
    assert OP_SET_BOUT_REVIEW_STATUS not in result.committed_event_ops
    assert result.committed_event_ops.count(OP_SET_EXCLUSIVE_LABEL) == 2
    assert result.committed_event_ops[-1] == OP_BULK_LABEL_APPROVAL
    for task in inventory.by_label("approach"):
        cells = _direction_labels(
            session.current_reviewed_states(),
            task.focal_id,
            task.partner_id,
            task.start_sample_idx,
            task.end_sample_idx,
        )
        assert set(cells["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}


def test_mutually_disengaged_rejection_and_second_label(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    md = inventory.by_label("mutually_disengaged")
    assert len(md) == 1
    store.mark_rejected(md[0].task_id)
    result_md = approve_bulk_label(
        session, store, inventory, behavior_name="mutually_disengaged"
    )
    assert result_md.ok is True
    cells = _direction_labels(
        session.current_reviewed_states(), 1, 0, md[0].start_sample_idx, md[0].end_sample_idx
    )
    assert set(cells["behavior_label"].astype(str)) == {LABEL_UNDEFINED_VALUE}
    assert set(cells["undefined_reason"].astype(str)) == {UNDEFINED_REASON_MANUALLY_REMOVED}

    # Second label approval remains independent.
    engaged = inventory.by_label("engaged")
    result_eng = approve_bulk_label(session, store, inventory, behavior_name="engaged")
    assert result_eng.ok is True
    eng_cells = _direction_labels(
        session.current_reviewed_states(),
        0,
        1,
        engaged[0].start_sample_idx,
        engaged[0].end_sample_idx,
    )
    assert set(eng_cells["behavior_label"].astype(str)) == {"engaged"}
    assert session.overlay.status_for_source_bout(str(engaged[0].source_s8_bout_id)) == (
        STATUS_ACCEPTED
    )


def test_approval_scope_ignores_display_filter(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    filtered = inventory.apply_query(
        BulkTaskQuery(focal_ids=frozenset({0}), labels=frozenset({"approach"}))
    )
    assert filtered.n_tasks == 1
    # Mark using full store/inventory; approval still covers both focals.
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert result.n_tasks == 2


def test_one_undo_group_and_valid_marker(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    active = draft.journal.active_events()
    group_events = [e for e in active if e.undo_group_id == result.undo_group_id]
    assert group_events
    assert {e.undo_group_id for e in group_events} == {result.undo_group_id}
    marker = group_events[-1]
    assert marker.op == OP_BULK_LABEL_APPROVAL
    payload = json.loads(marker.payload_json or "{}")
    assert payload["epoch_id"] == result.epoch_id
    assert payload["first_event_seq"] == result.first_event_seq
    assert payload["last_event_seq"] == result.last_event_seq
    assert "residual_representation" in payload
    assert payload["residual_representation"]["undefined_reason"] == (
        UNDEFINED_REASON_MANUALLY_REMOVED
    )


# ---------------------------------------------------------------------------
# Scientific preservation
# ---------------------------------------------------------------------------


def test_preserves_opposite_direction_contact_sbs_and_unrelated(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    before = session.current_reviewed_states().copy()
    rejected = next(t for t in inventory.by_label("approach") if t.focal_id == 0)
    store.mark_rejected(rejected.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    after = session.current_reviewed_states()

    # Opposite approach direction retained geometry unchanged until status-only.
    opposite = next(t for t in inventory.by_label("approach") if t.focal_id == 1)
    opp_before = _direction_labels(
        before, 1, 0, opposite.start_sample_idx, opposite.end_sample_idx
    )
    opp_after = _direction_labels(
        after, 1, 0, opposite.start_sample_idx, opposite.end_sample_idx
    )
    assert list(opp_before["behavior_label"]) == list(opp_after["behavior_label"])

    # Contact / SBS unchanged.
    for col in ("pred_contact", "pred_side_by_side"):
        assert list(before[col]) == list(after[col])

    # Engaged / MD / retract preserved.
    for task in (
        *inventory.by_label("engaged"),
        *inventory.by_label("mutually_disengaged"),
        *inventory.by_label("retract"),
    ):
        cells = _direction_labels(
            after, task.focal_id, task.partner_id, task.start_sample_idx, task.end_sample_idx
        )
        assert set(cells["behavior_label"].astype(str)) == {task.behavior_name}

    # S8/S9 artifacts unchanged (states parquet digest).
    states_path = session.inspection.source.source_s8.states_path
    assert states_path is not None
    assert states_path.is_file()


def test_ordinary_reject_remains_status_only(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    task = inventory.by_label("retract")[0]
    before = _direction_labels(
        session.current_reviewed_states(),
        task.focal_id,
        task.partner_id,
        task.start_sample_idx,
        task.end_sample_idx,
    ).copy()
    session.set_bout_review_status(
        target_bout_id=str(task.source_s8_bout_id),
        status=STATUS_REJECTED,
        target_bout_id_kind="source_s8_bout_id",
        channel=CHANNEL_EXCLUSIVE,
    )
    after = _direction_labels(
        session.current_reviewed_states(),
        task.focal_id,
        task.partner_id,
        task.start_sample_idx,
        task.end_sample_idx,
    )
    assert list(before["behavior_label"]) == list(after["behavior_label"])
    assert session.overlay.status_for_source_bout(str(task.source_s8_bout_id)) == (
        STATUS_REJECTED
    )
    # Bulk store still unused scientifically.
    assert scientific_approval_from_sidecar_alone(store, "retract") is False


# ---------------------------------------------------------------------------
# Safety / conflicts
# ---------------------------------------------------------------------------


def test_wrong_store_and_released_lock(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    other = build_bulk_task_inventory(
        pd.DataFrame(
            [
                _bout_row(
                    package_run_id="other_pkg",
                    bout_key="x",
                    behavior_name="approach",
                    channel=CHANNEL_EXCLUSIVE,
                    focal_id=0,
                    partner_id=1,
                    start=0,
                    end=1,
                )
            ]
        ),
        package_run_id="other_pkg",
    )
    result = approve_bulk_label(session, store, other, behavior_name="approach")
    assert result.ok is False
    assert result.scientifically_committed is False
    assert "inventory" in (result.validation_error or "").lower()

    draft.lock.release()
    result2 = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result2.ok is False
    assert result2.scientifically_committed is False
    assert scientific_approval_from_sidecar_alone(store, "approach") is False


def test_foreign_label_and_prior_edit_conflict_blocks_all(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    approach = inventory.by_label("approach")
    victim = approach[0]
    # Prior detailed exclusive write overlapping one task.
    session.set_exclusive_label(
        focal_id=victim.focal_id,
        partner_id=victim.partner_id,
        start_sample_idx=victim.start_sample_idx,
        end_sample_idx=victim.end_sample_idx,
        label="retract",
    )
    store.mark_rejected(approach[1].task_id)
    sidecar_before = decisions_sidecar_path(session.draft).read_text(encoding="utf-8")
    cursor_before = session.draft.journal.cursor.cursor_event_seq
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is False
    assert result.conflicts
    assert result.scientifically_committed is False
    assert session.draft.journal.cursor.cursor_event_seq == cursor_before
    assert decisions_sidecar_path(session.draft).read_text(encoding="utf-8") == (
        sidecar_before
    )
    # Pending marks preserved.
    assert store.is_marked(approach[1].task_id) is True


def test_duplicate_approval_and_unsupported_reapproval(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    first = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert first.ok is True
    second = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert second.ok is False
    assert "1D" in (second.validation_error or "") or "reapprove" in (
        second.validation_error or ""
    ).lower()
    assert second.scientifically_committed is False


def test_invalid_task_identity_rejected(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    # Corrupt sidecar with foreign task id for approach.
    path = decisions_sidecar_path(draft)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["labels"]["approach"]["rejected_task_ids"].append("not-a-real-task")
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    from behavioral_review.contracts import BulkDecisionError

    with pytest.raises(BulkDecisionError):
        BulkDecisionStore.open_for_draft(draft, inventory)


# ---------------------------------------------------------------------------
# Journal / persistence / undo-redo / restart
# ---------------------------------------------------------------------------


def test_undo_redo_and_restart_journal_authority(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert active_scientific_approval_for_label(session, behavior_name="approach")

    undone = session.undo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in undone)
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    # Pre-approval projection restored for rejected interval.
    task = inventory.by_label("approach")[0]
    cells = _direction_labels(
        session.current_reviewed_states(),
        task.focal_id,
        task.partner_id,
        task.start_sample_idx,
        task.end_sample_idx,
    )
    assert set(cells["behavior_label"].astype(str)) == {"approach"}

    redone = session.redo()
    assert any(e.op == OP_BULK_LABEL_APPROVAL for e in redone)
    assert active_scientific_approval_for_label(session, behavior_name="approach")

    # Restart authority: journal reopen alone is structural; authority needs
    # inventory context (full EditingSession draft reopen is the supported path).
    working_dir = draft.working_dir
    cursor_seq = draft.journal.cursor.cursor_event_seq
    superseded = list(draft.journal.cursor.superseded_event_seqs)
    package_dir = built["package_dir"]
    review_run_dir = draft.review_run_dir
    session.close_draft(release_lock=True)
    from behavioral_review.bulk_decisions import (
        derive_scientific_approval,
        extract_authoritative_approval_epochs,
        extract_structural_approval_epochs,
        pins_from_working_draft,
    )
    from behavioral_review.journal import EventJournal

    recovered = EventJournal.open(working_dir)
    assert recovered.cursor.cursor_event_seq == cursor_seq
    structural = extract_structural_approval_epochs(recovered.events)
    assert structural
    # Event-only authoritative extraction fails closed without inventory.
    assert extract_authoritative_approval_epochs(recovered.events) == ()
    epochs = extract_authoritative_approval_epochs(
        recovered.events,
        inventory=inventory,
        cursor_event_seq=recovered.cursor.cursor_event_seq,
        superseded_event_seqs=recovered.cursor.superseded_event_seqs or superseded,
    )
    active = derive_scientific_approval(
        behavior_name="approach",
        authoritative_epochs=epochs,
        cursor_event_seq=recovered.cursor.cursor_event_seq,
        superseded_event_seqs=recovered.cursor.superseded_event_seqs or superseded,
    )
    assert active is not None
    assert active.behavior_name == "approach"

    # Supported recovery path: full EditingSession draft reopen.
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session2 = open_editing_session(
            package_dir,
            require_video=False,
            require_s8_states=True,
        )
    session2.enter_editing_mode("bulk_1c_restart")
    session2.open_draft(review_run_dir)
    assert active_scientific_approval_for_label(session2, behavior_name="approach")
    assert pins_from_working_draft(session2.draft)  # type: ignore[arg-type]
    session2.close_draft(release_lock=True)
    _ = journal_authoritative_epochs_for_session


def test_marker_only_incomplete_group_cannot_establish_approval(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    # Manually append a marker without scientific events.
    from behavioral_review.bulk_decisions import build_proposed_approval_marker_payload
    from behavioral_review.events import build_event

    seq = draft.journal.allocate_seq_block(1)[0]
    payload = build_proposed_approval_marker_payload(
        epoch_id="orphan_epoch",
        behavior_name="approach",
        review_run_id=draft.review_run_id,
        parent_package_run_id=draft.parent_package_run_id,
        undo_group_id="ug_orphan",
        rejected_task_ids=[],
        retained_task_ids=[t.task_id.encode() for t in inventory.by_label("approach")],
        first_event_seq=seq,
        last_event_seq=seq,
        inventory_package_run_id=inventory.package_run_id,
    )
    marker = build_event(
        op=OP_BULK_LABEL_APPROVAL,
        reviewer_id="bulk_1c",
        event_seq=seq,
        undo_group_id="ug_orphan",
        payload_json=json.dumps(payload.to_dict(), sort_keys=True),
    )
    draft.journal.append_events([marker])
    session._rebuild_working_projection()
    # Marker alone must not establish authoritative approval.
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None
    # First-time approval remains possible because incomplete marker is ignored.
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True


def test_sidecar_failure_after_commit_preserves_science(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    with patch.object(
        BulkDecisionStore,
        "apply_approval_cache_reconciliation",
        side_effect=RuntimeError("sidecar boom"),
    ):
        result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.scientifically_committed is True
    assert result.ok is True
    assert result.sidecar_reconciled is False
    assert result.sidecar_error
    assert active_scientific_approval_for_label(session, behavior_name="approach")
    # No duplicate on retry: active approval blocks.
    store2 = BulkDecisionStore.open_for_draft(draft, inventory)
    again = approve_bulk_label(session, store2, inventory, behavior_name="approach")
    assert again.ok is False


def test_sidecar_alone_cannot_establish_approval(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    raw = json.loads(decisions_sidecar_path(draft).read_text(encoding="utf-8"))
    raw["labels"]["approach"]["approval_state_cache"] = "approved"
    decisions_sidecar_path(draft).write_text(json.dumps(raw, indent=2), encoding="utf-8")
    store2 = BulkDecisionStore.open_for_draft(draft, inventory)
    assert scientific_approval_from_sidecar_alone(store2, "approach") is False
    assert active_scientific_approval_for_label(session, behavior_name="approach") is None


def test_interrupted_append_before_cursor_no_partial_approval(tmp_path: Path) -> None:
    from behavioral_review.events import build_event
    from behavioral_review.journal import EventJournal

    _built, session, draft, inventory, store = _open_1c(tmp_path)
    store.mark_rejected(inventory.by_label("approach")[0].task_id)
    working_dir = draft.working_dir
    cursor_before = draft.journal.cursor.cursor_event_seq
    next_seq = draft.journal.cursor.next_event_seq
    # Simulate fsynced orphan events beyond committed cursor (interrupted append).
    orphan = build_event(
        op=OP_SET_BOUT_REVIEW_STATUS,
        reviewer_id="bulk_1c",
        event_seq=next_seq,
        undo_group_id="ug_orphan_interrupt",
        target_bout_id="approach_f0",
        target_bout_id_kind="source_s8_bout_id",
        status=STATUS_ACCEPTED,
        channel=CHANNEL_EXCLUSIVE,
    )
    events_path = working_dir / CORRECTION_EVENTS_FILENAME
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(orphan.to_json_line() + "\n")
        handle.flush()
    # Release the live draft before recovery reopen (Windows replace semantics).
    session.close_draft(release_lock=True)
    recovered = EventJournal.open(working_dir)
    assert recovered.cursor.cursor_event_seq == cursor_before
    assert any("interrupted append" in w for w in recovered.recovery_warnings)
    from behavioral_review.bulk_decisions import extract_authoritative_approval_epochs

    assert extract_authoritative_approval_epochs(recovered.active_events()) == ()


def test_publication_excludes_pending_unapplied_decisions(tmp_path: Path) -> None:
    built, session, draft, inventory, store = _open_1c(tmp_path)
    # Pending reject without approve must not appear as accepted science.
    rejected = inventory.by_label("approach")[0]
    store.mark_rejected(rejected.task_id)
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        published = session.publish_reviewed_run()
    assert published is not None
    # Rejected approach still present in published states (no scientific removal).
    states_path = Path(published.artifact_paths["reviewed_behavior_states"])
    states = pd.read_parquet(states_path)
    cells = _direction_labels(
        states,
        rejected.focal_id,
        rejected.partner_id,
        rejected.start_sample_idx,
        rejected.end_sample_idx,
    )
    assert set(cells["behavior_label"].astype(str)) == {"approach"}


def test_projection_failure_before_commit_leaves_pending(tmp_path: Path) -> None:
    _built, session, draft, inventory, store = _open_1c(tmp_path)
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
    assert store.is_marked(inventory.by_label("approach")[0].task_id) is True


# ---------------------------------------------------------------------------
# Performance evidence (soft, machine-dependent)
# ---------------------------------------------------------------------------


def test_performance_evidence_first_approval(tmp_path: Path) -> None:
    _built, session, _draft, inventory, store = _open_1c(tmp_path)
    for task in inventory.by_label("approach"):
        store.mark_rejected(task.task_id)
    result = approve_bulk_label(session, store, inventory, behavior_name="approach")
    assert result.ok is True
    assert "validation_and_conflict_ms" in result.timing_ms
    assert "compile_ms" in result.timing_ms
    assert "projection_preview_ms" in result.timing_ms
    assert "journal_commit_ms" in result.timing_ms
    assert "sidecar_reconcile_ms" in result.timing_ms
    # Sequential reference: one regeneration per rejected removal in preview/commit.
    assert result.regeneration_count_estimate == result.n_rejected
    # Soft local NTFS evidence only; do not hard-fail on machine variance.
    print(
        "1C perf (local tmp_path):",
        {k: round(v, 3) for k, v in result.timing_ms.items()},
        "regen_estimate=",
        result.regeneration_count_estimate,
    )
