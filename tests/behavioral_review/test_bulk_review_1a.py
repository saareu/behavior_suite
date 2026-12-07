"""Increment 1A: bulk task inventory + reviewed manually_removed reason support."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from behavioral_arbitration.finalize import finalize_behavior_labels
from behavioral_review.apply import _apply_exclusive, replay_active_correction_chain
from behavioral_review.bulk_tasks import (
    BulkTaskQuery,
    build_bulk_task_inventory,
    is_bulk_reviewable_behavior,
)
from behavioral_review.contracts import (
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    CORRECTION_EVENTS_SCHEMA_VERSION,
    EVIDENCE_MANUAL_REMOVAL,
    EVIDENCE_UNOBSERVED,
    LABEL_RECONSTRUCTION_MANUAL,
    LABEL_UNDEFINED_VALUE,
    STATUS_REJECTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    UNDEFINED_REASON_ORDINARY_MANUAL,
    UNDEFINED_REASON_UNRESOLVED_INVALID,
    InspectionError,
)
from behavioral_review.editing import open_editing_session
from behavioral_review.ethogram import _exclusive_evidence_state
from behavioral_review.events import CorrectionEvent, new_event_id, utc_now_iso
from behavioral_review.undefined_reasons import (
    classify_undefined_reason,
    summarize_undefined_reason_coverage,
)
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)


def _bout_row(
    *,
    package_run_id: str,
    bout_key: str,
    behavior_name: str,
    channel: str,
    focal_id: int | None,
    partner_id: int | None,
    start: int,
    end: int,
    source_s8_bout_id: str | None = None,
) -> dict:
    frames = int(end) - int(start) + 1
    return {
        "bout_id": f"{package_run_id}__{bout_key}",
        "schema_version": "results_package_bouts_v1",
        "behavior_name": behavior_name,
        "channel": channel,
        "identity_grain": (
            "directional" if channel == CHANNEL_EXCLUSIVE else "symmetric_pair"
        ),
        "focal_id": focal_id,
        "partner_id": partner_id,
        "mouse_a_id": 0,
        "mouse_b_id": 1,
        "pair_id": "0|1",
        "start_sample_idx": int(start),
        "end_sample_idx": int(end),
        "bout_duration_frames": frames,
        "bout_duration_sec": frames / 120.0,
        "package_run_id": package_run_id,
        "source_s8_bout_id": source_s8_bout_id
        if source_s8_bout_id is not None
        else bout_key,
        "s8_bouts_schema_version": "behavioral_arbitration_bouts_v1",
    }


def _rich_inventory_frame(package_run_id: str = "results_package__bulk_1a") -> pd.DataFrame:
    """Disposable exclusive+parallel inventory covering MD, engaged, undefined."""

    rows = [
        _bout_row(
            package_run_id=package_run_id,
            bout_key="approach_a",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=0,
            end=3,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="approach_b",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=10,
            end=14,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="engaged_a",
            behavior_name="engaged",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=20,
            end=21,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="md_b",
            behavior_name="mutually_disengaged",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=30,
            end=35,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="undefined_a",
            behavior_name="undefined",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=40,
            end=41,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="contact",
            behavior_name="contact",
            channel=CHANNEL_CONTACT,
            focal_id=None,
            partner_id=None,
            start=2,
            end=7,
        ),
        _bout_row(
            package_run_id=package_run_id,
            bout_key="sbs",
            behavior_name="side_by_side",
            channel=CHANNEL_SIDE_BY_SIDE,
            focal_id=None,
            partner_id=None,
            start=50,
            end=51,
        ),
    ]
    return pd.DataFrame(rows)


def test_source_derived_label_inventory_includes_md_and_engaged() -> None:
    package_run_id = "results_package__bulk_1a"
    frame = _rich_inventory_frame(package_run_id)
    inventory = build_bulk_task_inventory(frame, package_run_id=package_run_id)

    assert set(inventory.available_labels) == {
        "approach",
        "engaged",
        "mutually_disengaged",
    }
    assert "undefined" not in inventory.available_labels
    assert inventory.n_tasks == 4
    assert {t.behavior_name for t in inventory.tasks} == set(inventory.available_labels)
    assert is_bulk_reviewable_behavior(
        "mutually_disengaged", channel=CHANNEL_EXCLUSIVE
    )
    assert not is_bulk_reviewable_behavior("undefined", channel=CHANNEL_EXCLUSIVE)
    assert not is_bulk_reviewable_behavior("contact", channel=CHANNEL_CONTACT)
    assert not is_bulk_reviewable_behavior(
        "side_by_side", channel=CHANNEL_SIDE_BY_SIDE
    )


def test_inventory_excludes_undefined_contact_and_sbs() -> None:
    package_run_id = "results_package__bulk_1a"
    inventory = build_bulk_task_inventory(
        _rich_inventory_frame(package_run_id), package_run_id=package_run_id
    )
    behaviors = {t.behavior_name for t in inventory.tasks}
    channels = {t.channel for t in inventory.tasks}
    assert "undefined" not in behaviors
    assert "contact" not in behaviors
    assert "side_by_side" not in behaviors
    assert channels == {CHANNEL_EXCLUSIVE}


def test_inventory_complete_without_row_limits() -> None:
    package_run_id = "results_package__bulk_many"
    rows = [
        _bout_row(
            package_run_id=package_run_id,
            bout_key=f"nose_{i}",
            behavior_name="nose_to_body",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=i % 2,
            partner_id=1 - (i % 2),
            start=i * 3,
            end=i * 3 + 1,
        )
        for i in range(250)
    ]
    frame = pd.DataFrame(rows)
    inventory = build_bulk_task_inventory(frame, package_run_id=package_run_id)
    assert inventory.n_tasks == 250
    assert len(inventory.tasks) == 250


def test_both_focals_represented_and_inclusive_intervals() -> None:
    package_run_id = "results_package__bulk_1a"
    inventory = build_bulk_task_inventory(
        _rich_inventory_frame(package_run_id), package_run_id=package_run_id
    )
    assert inventory.available_focal_ids == (0, 1)
    assert {t.focal_id for t in inventory.by_label("approach")} == {0, 1}
    md = inventory.by_label("mutually_disengaged")[0]
    assert md.start_sample_idx == 30
    assert md.end_sample_idx == 35
    assert md.bout_duration_frames == 6


def test_stable_task_identities_across_rebuild_filter_and_sort() -> None:
    package_run_id = "results_package__bulk_1a"
    frame = _rich_inventory_frame(package_run_id)
    first = build_bulk_task_inventory(frame, package_run_id=package_run_id)
    second = build_bulk_task_inventory(frame.copy(), package_run_id=package_run_id)
    ids_first = [t.task_id.encode() for t in first.tasks]
    ids_second = [t.task_id.encode() for t in second.tasks]
    assert ids_first == ids_second

    filtered = first.apply_query(
        BulkTaskQuery(labels=frozenset({"approach"}), sort="duration")
    )
    assert filtered.n_tasks == 2
    # Identities unchanged by presentation filter/sort.
    filtered_ids = {t.task_id.encode() for t in filtered.tasks}
    assert filtered_ids <= set(ids_first)
    for task in filtered.tasks:
        original = first.task_by_id(task.task_id)
        assert task.task_id.encode() == original.task_id.encode()
        assert task.package_bout_id == original.package_bout_id
        assert task.source_s8_bout_id == original.source_s8_bout_id
        assert task.start_sample_idx == original.start_sample_idx
        assert task.end_sample_idx == original.end_sample_idx

    duration_sorted = first.apply_query(BulkTaskQuery(sort="duration"))
    durations = [t.bout_duration_frames for t in duration_sorted.tasks]
    assert durations == sorted(durations)
    assert {t.task_id.encode() for t in duration_sorted.tasks} == set(ids_first)


def test_duplicate_identity_detection() -> None:
    package_run_id = "results_package__bulk_dup"
    row = _bout_row(
        package_run_id=package_run_id,
        bout_key="a",
        behavior_name="approach",
        channel=CHANNEL_EXCLUSIVE,
        focal_id=0,
        partner_id=1,
        start=0,
        end=2,
        source_s8_bout_id="shared_src",
    )
    dup = dict(row)
    dup["bout_id"] = f"{package_run_id}__b"
    frame = pd.DataFrame([row, dup])
    try:
        build_bulk_task_inventory(frame, package_run_id=package_run_id)
        raise AssertionError("expected duplicate identity error")
    except InspectionError as exc:
        assert "Duplicate or ambiguous bulk task identity" in str(exc)


def test_invalid_source_field_handling() -> None:
    package_run_id = "results_package__bulk_bad"
    frame = pd.DataFrame(
        [
            {
                "bout_id": f"{package_run_id}__x",
                "channel": CHANNEL_EXCLUSIVE,
                "behavior_name": "approach",
                # missing focal/partner/interval
            }
        ]
    )
    try:
        build_bulk_task_inventory(frame, package_run_id=package_run_id)
        raise AssertionError("expected missing-column error")
    except InspectionError as exc:
        assert "missing required columns" in str(exc)

    bad_interval = _bout_row(
        package_run_id=package_run_id,
        bout_key="bad",
        behavior_name="approach",
        channel=CHANNEL_EXCLUSIVE,
        focal_id=0,
        partner_id=1,
        start=5,
        end=4,
    )
    # Force inconsistent duration after construction helper.
    bad_interval["bout_duration_frames"] = 1
    try:
        build_bulk_task_inventory(
            pd.DataFrame([bad_interval]), package_run_id=package_run_id
        )
        raise AssertionError("expected invalid interval error")
    except InspectionError as exc:
        assert "Invalid inclusive dense interval" in str(exc) or "duration mismatch" in str(
            exc
        )


def test_inventory_does_not_mutate_source() -> None:
    package_run_id = "results_package__bulk_1a"
    frame = _rich_inventory_frame(package_run_id)
    before = frame.copy(deep=True)
    build_bulk_task_inventory(frame, package_run_id=package_run_id)
    pd.testing.assert_frame_equal(frame, before)


def _exclusive_event(
    *,
    label: str,
    start: int,
    end: int,
    focal_id: int = 0,
    partner_id: int = 1,
    payload: dict | None = None,
    event_seq: int = 1,
) -> CorrectionEvent:
    return CorrectionEvent(
        schema_version=CORRECTION_EVENTS_SCHEMA_VERSION,
        event_id=new_event_id(),
        event_seq=event_seq,
        timestamp_utc=utc_now_iso(),
        reviewer_id="tester",
        op="set_exclusive_label",
        channel=CHANNEL_EXCLUSIVE,
        identity_grain="directional",
        focal_id=focal_id,
        partner_id=partner_id,
        start_sample_idx=start,
        end_sample_idx=end,
        label=label,
        payload_json=(
            json.dumps(payload, sort_keys=True) if payload is not None else None
        ),
    )


def test_reviewed_manual_removal_reason_support() -> None:
    states = pd.DataFrame(
        [
            {
                "dense_frame_idx": 0,
                "focal_id": 0,
                "partner_id": 1,
                "behavior_label": "approach",
                "label_reconstruction": "selected",
                "undefined_reason": "",
                "hierarchy_residual_kind": "",
                "pred_approach": 1,
                "pred_engaged": 0,
            },
            {
                "dense_frame_idx": 1,
                "focal_id": 0,
                "partner_id": 1,
                "behavior_label": "approach",
                "label_reconstruction": "selected",
                "undefined_reason": "",
                "hierarchy_residual_kind": "engaged_valid",
                "pred_approach": 1,
                "pred_engaged": 0,
            },
        ]
    )
    event = _exclusive_event(
        label=LABEL_UNDEFINED_VALUE,
        start=0,
        end=1,
        payload={"undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED},
    )
    _apply_exclusive(states, event)
    assert (states["behavior_label"] == LABEL_UNDEFINED_VALUE).all()
    assert (states["undefined_reason"] == UNDEFINED_REASON_MANUALLY_REMOVED).all()
    assert (states["label_reconstruction"] == LABEL_RECONSTRUCTION_MANUAL).all()
    assert list(states["hierarchy_residual_kind"].astype(str)) == ["", "engaged_valid"]
    assert int(states.loc[0, "pred_approach"]) == 0
    assert int(states.loc[0, "pred_engaged"]) == 0


def test_ordinary_undefined_edit_still_stamps_manual_review() -> None:
    states = pd.DataFrame(
        [
            {
                "dense_frame_idx": 0,
                "focal_id": 0,
                "partner_id": 1,
                "behavior_label": "approach",
                "label_reconstruction": "selected",
                "undefined_reason": "",
                "pred_approach": 1,
            }
        ]
    )
    _apply_exclusive(states, _exclusive_event(label=LABEL_UNDEFINED_VALUE, start=0, end=0))
    assert states.loc[0, "undefined_reason"] == UNDEFINED_REASON_ORDINARY_MANUAL
    assert states.loc[0, "label_reconstruction"] == LABEL_RECONSTRUCTION_MANUAL


def test_reason_aware_qc_distinguishes_manual_removal() -> None:
    states = pd.DataFrame(
        {
            "behavior_label": [
                "undefined",
                "undefined",
                "undefined",
                "engaged",
                "undefined",
            ],
            "undefined_reason": [
                UNDEFINED_REASON_UNRESOLVED_INVALID,
                UNDEFINED_REASON_MANUALLY_REMOVED,
                UNDEFINED_REASON_ORDINARY_MANUAL,
                "",
                "legacy_other",
            ],
        }
    )
    summary = summarize_undefined_reason_coverage(states)
    assert summary["undefined_coverage"]["n_rows"] == 4
    assert summary["undefined_coverage"]["fraction"] == 0.8
    assert summary["n_manually_removed_samples"] == 1
    assert summary["n_unresolved_invalid_undefined_samples"] == 1
    assert summary["n_ordinary_manual_undefined_samples"] == 1
    assert summary["undefined_reason_coverage"]["other"] == 1
    assert classify_undefined_reason(UNDEFINED_REASON_ORDINARY_MANUAL) == "manual_review"
    assert classify_undefined_reason("legacy_other") == "other"


def test_evidence_mapping_distinguishes_manual_removal() -> None:
    assert (
        _exclusive_evidence_state(
            LABEL_UNDEFINED_VALUE, UNDEFINED_REASON_UNRESOLVED_INVALID
        )
        == EVIDENCE_UNOBSERVED
    )
    assert (
        _exclusive_evidence_state(
            LABEL_UNDEFINED_VALUE, UNDEFINED_REASON_ORDINARY_MANUAL
        )
        == EVIDENCE_UNOBSERVED
    )
    assert (
        _exclusive_evidence_state(
            LABEL_UNDEFINED_VALUE, UNDEFINED_REASON_MANUALLY_REMOVED
        )
        == EVIDENCE_MANUAL_REMOVAL
    )


def test_historical_undefined_reasons_remain_readable() -> None:
    states = pd.DataFrame(
        {
            "behavior_label": ["undefined", "undefined"],
            "undefined_reason": [
                UNDEFINED_REASON_UNRESOLVED_INVALID,
                UNDEFINED_REASON_ORDINARY_MANUAL,
            ],
        }
    )
    summary = summarize_undefined_reason_coverage(states)
    assert summary["n_manually_removed_samples"] == 0
    assert summary["n_unresolved_invalid_undefined_samples"] == 1
    assert summary["n_ordinary_manual_undefined_samples"] == 1


def test_ordinary_reject_semantics_unchanged(tmp_path: Path) -> None:
    built = build_mini_review_package(tmp_path)
    review_root = tmp_path / "review_drafts_isolated"
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session = open_editing_session(
            built["package_dir"],
            require_video=False,
            require_s8_states=True,
        )
    session.enter_editing_mode("tester")
    session.create_draft(review_root=review_root)
    before = session.current_reviewed_states().copy(deep=True)
    session.set_bout_review_status(
        target_bout_id="bout_dir_a",
        status=STATUS_REJECTED,
        target_bout_id_kind="source_s8_bout_id",
    )
    after = session.current_reviewed_states()
    pd.testing.assert_series_equal(
        before["behavior_label"].reset_index(drop=True),
        after["behavior_label"].reset_index(drop=True),
        check_names=False,
    )
    if "undefined_reason" in before.columns:
        pd.testing.assert_series_equal(
            before["undefined_reason"].fillna("").astype(str).reset_index(drop=True),
            after["undefined_reason"].fillna("").astype(str).reset_index(drop=True),
            check_names=False,
        )


def test_no_s8_automated_scientific_behavior_changes() -> None:
    """Automated finalize still emits unresolved_invalid_evidence only."""

    states = pd.DataFrame(
        {
            "behavior_label": ["unresolved", "engaged"],
            "hierarchy_residual_kind": [
                UNDEFINED_REASON_UNRESOLVED_INVALID,
                "engaged_valid",
            ],
            "pred_approach": [0, 0],
            "pred_engaged": [0, 1],
            "pred_nose_to_nose": [0, 0],
            "pred_nose_to_body": [0, 0],
            "pred_nose_to_tail": [0, 0],
            "pred_retract": [0, 0],
            "pred_mutually_disengaged": [0, 0],
            "undefined_reason": ["", ""],
        }
    )
    out, _diag = finalize_behavior_labels(states)
    undef = out.loc[out["behavior_label"] == LABEL_UNDEFINED_VALUE]
    assert len(undef) == 1
    assert (undef["undefined_reason"] == UNDEFINED_REASON_UNRESOLVED_INVALID).all()
    assert UNDEFINED_REASON_MANUALLY_REMOVED not in set(
        out["undefined_reason"].astype(str)
    )


def test_replay_payload_manual_removal_roundtrip() -> None:
    baseline = pd.DataFrame(
        [
            {
                "dense_frame_idx": i,
                "sample_idx": i,
                "time_sec": i / 120.0,
                "focal_id": 0,
                "partner_id": 1,
                "mouse_a": 0,
                "mouse_b": 1,
                "pair_id": "0|1",
                "behavior_label": "approach",
                "label_reconstruction": "selected",
                "undefined_reason": "",
                "hierarchy_residual_kind": "",
                "pred_approach": 1,
                "pred_contact": 0,
                "pred_side_by_side": 0,
                "prob_contact": 0.0,
                "prob_side_by_side": 0.0,
            }
            for i in range(3)
        ]
    )
    event = _exclusive_event(
        label=LABEL_UNDEFINED_VALUE,
        start=1,
        end=1,
        payload={"undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED},
    )
    states, _bouts, _changed, _n = replay_active_correction_chain(
        baseline,
        [event],
        review_run_id="behavioral_review__test",
        parent_package_run_id="results_package__test",
        source_s8_run_id="behavioral_arbitration__test",
        source_s7_run_id=None,
        source_s6_run_id=None,
        automated_bouts=None,
        sync_index=None,
    )
    hit = states.loc[states["dense_frame_idx"] == 1].iloc[0]
    assert hit["behavior_label"] == LABEL_UNDEFINED_VALUE
    assert hit["undefined_reason"] == UNDEFINED_REASON_MANUALLY_REMOVED
    assert hit["label_reconstruction"] == LABEL_RECONSTRUCTION_MANUAL
