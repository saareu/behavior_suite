"""Deterministic disposable fixtures and profiling helpers for Increment 1E.

Synthetic eligibility patches remain test-only. These fixtures are not laboratory
or NAS acceptance evidence.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from behavioral_review.apply import (
    REGEN_STRATEGY_BATCH_BULK_FRAMEWISE,
    REGEN_STRATEGY_SEQUENTIAL,
    RegenerationStrategy,
)
from behavioral_review.bulk_apply import approve_bulk_label
from behavioral_review.bulk_decisions import BulkDecisionStore
from behavioral_review.bulk_reopen import reapprove_bulk_label
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE
from behavioral_review.editing import EditingSession, open_editing_session
from project.file_digest import sha256_file
from results_packaging.contracts import (
    BEHAVIOR_BOUTS_FILENAME,
    PACKAGE_MANIFEST_FILENAME,
    RUN_META_FILENAME,
)
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    hold_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1c import _exclusive_bout, _parallel_bout


@dataclass(frozen=True, slots=True)
class Bulk1EFixtureReport:
    """Disclosure fields required for every 1E benchmark report."""

    dense_sample_count: int
    n_focal_directions: int
    n_automated_tasks: int
    n_relevant_label_tasks: int
    n_scientific_framewise_changes: int
    journal_event_count: int
    approval_epoch_count: int
    storage_environment: str
    fixture_eligibility_status: str
    notes: tuple[str, ...] = ()


@dataclass
class Bulk1ETiming:
    wall_clock_ms: float
    regeneration_count_estimate: int
    regeneration_count_measured: int
    regeneration_strategy: str
    timing_ms: dict[str, float] = field(default_factory=dict)


def build_scaled_bulk_package(
    root: Path,
    *,
    n_approach_tasks_per_focal: int = 25,
    bout_len: int = 2,
    include_engaged: bool = True,
    include_mutually_disengaged: bool = True,
) -> dict[str, Any]:
    """Build a multi-label package with many short exclusive approach bouts.

    Both focals are populated. Dense length grows with task count. Contact/SBS
    and optional engaged / mutually_disengaged intervals are included for
    multi-label coverage.
    """

    n_approach = int(n_approach_tasks_per_focal)
    if n_approach < 1:
        raise ValueError("n_approach_tasks_per_focal must be >= 1")
    bout_len = max(1, int(bout_len))
    approach_span = n_approach * bout_len
    extra = 0
    if include_engaged:
        extra += bout_len
    if include_mutually_disengaged:
        extra += bout_len
    # Tail for contact/SBS leftovers.
    n_dense = approach_span + extra + max(4, bout_len)
    # plateau_repeats=2 → n_prepared = ceil(n_dense/2)
    n_prepared = (n_dense + 1) // 2
    built = build_mini_review_package(
        root,
        n_prepared=n_prepared,
        plateau_repeats=2,
        include_video=True,
    )
    sync = built["sync"]
    # Truncate sync/states alignment if package created longer dense than needed.
    if len(sync) > n_dense:
        sync = sync.iloc[:n_dense].copy().reset_index(drop=True)
        built["sync"] = sync
        built["n_dense"] = n_dense

    package_run_id = built["package_run_id"]
    s8_run_id = built["s8_run_id"]

    bout_rows: list[dict[str, Any]] = []
    for focal, partner in ((0, 1), (1, 0)):
        for i in range(n_approach):
            start = i * bout_len
            end = start + bout_len - 1
            key = f"approach_f{focal}_{i:04d}"
            bout_rows.append(
                _exclusive_bout(
                    package_run_id=package_run_id,
                    s8_run_id=s8_run_id,
                    key=key,
                    behavior_name="approach",
                    focal_id=focal,
                    partner_id=partner,
                    start=start,
                    end=end,
                    sync=sync,
                )
            )

    cursor = approach_span
    if include_engaged:
        start = cursor
        end = cursor + bout_len - 1
        bout_rows.append(
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="engaged_f0",
                behavior_name="engaged",
                focal_id=0,
                partner_id=1,
                start=start,
                end=end,
                sync=sync,
            )
        )
        cursor = end + 1
    if include_mutually_disengaged:
        start = cursor
        end = cursor + bout_len - 1
        bout_rows.append(
            _exclusive_bout(
                package_run_id=package_run_id,
                s8_run_id=s8_run_id,
                key="md_f1",
                behavior_name="mutually_disengaged",
                focal_id=1,
                partner_id=0,
                start=start,
                end=end,
                sync=sync,
            )
        )
        cursor = end + 1

    bout_rows.append(
        _parallel_bout(
            package_run_id=package_run_id,
            s8_run_id=s8_run_id,
            key="contact",
            behavior_name="contact",
            channel=CHANNEL_CONTACT,
            start=max(0, approach_span // 4),
            end=min(n_dense - 1, approach_span // 2 + 2),
            sync=sync,
        )
    )
    bout_rows.append(
        _parallel_bout(
            package_run_id=package_run_id,
            s8_run_id=s8_run_id,
            key="sbs",
            behavior_name="side_by_side",
            channel=CHANNEL_SIDE_BY_SIDE,
            start=max(0, n_dense - 3),
            end=n_dense - 1,
            sync=sync,
        )
    )

    bouts = pd.DataFrame(bout_rows)
    states = _build_scaled_states(
        sync,
        n_approach_tasks_per_focal=n_approach,
        bout_len=bout_len,
        include_engaged=include_engaged,
        include_mutually_disengaged=include_mutually_disengaged,
    )

    bouts_path = built["package_dir"] / BEHAVIOR_BOUTS_FILENAME
    bouts.to_parquet(bouts_path, index=False)
    bouts_sha = sha256_file(bouts_path)
    states_path = built["s8_run_dir"] / "behavior_states.parquet"
    states.to_parquet(states_path, index=False)
    states_sha = sha256_file(states_path)

    # Keep sync_index on disk consistent when truncated.
    sync_path = built["package_dir"] / "sync_index.parquet"
    if sync_path.is_file() and len(pd.read_parquet(sync_path)) != len(sync):
        sync.to_parquet(sync_path, index=False)

    manifest_path = built["package_dir"] / PACKAGE_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for art in manifest.get("package_artifacts", []):
        if art.get("role") == "behavior_bouts":
            art["sha256"] = bouts_sha
        if art.get("role") == "sync_index":
            art["sha256"] = sha256_file(sync_path)
    manifest["row_counts"]["behavior_bouts"] = int(len(bouts))
    manifest["row_counts"]["sync_index"] = int(len(sync))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_meta_path = built["package_dir"] / RUN_META_FILENAME
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    run_meta["source_s8"]["behavior_states_sha256"] = states_sha
    run_meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    built["bouts"] = bouts
    built["states"] = states
    built["n_approach_tasks_per_focal"] = n_approach
    built["bout_len"] = bout_len
    return built


def _build_scaled_states(
    sync: pd.DataFrame,
    *,
    n_approach_tasks_per_focal: int,
    bout_len: int,
    include_engaged: bool,
    include_mutually_disengaged: bool,
) -> pd.DataFrame:
    n = int(len(sync))
    approach_span = n_approach_tasks_per_focal * bout_len
    rows: list[dict[str, Any]] = []
    for i in range(n):
        t = float(sync.loc[i, "time_sec"])
        if i < approach_span:
            lab_a = "approach"
            lab_b = "approach"
        else:
            offset = i - approach_span
            lab_a = "undefined"
            lab_b = "undefined"
            if include_engaged and 0 <= offset < bout_len:
                lab_a = "engaged"
            md_start = bout_len if include_engaged else 0
            if include_mutually_disengaged and md_start <= offset < md_start + bout_len:
                lab_b = "mutually_disengaged"
            if lab_a == "undefined" and lab_b == "undefined":
                # Leave residuals / non-bulk labels in the tail.
                lab_a = "undefined"
                lab_b = "nose_to_body" if i % 2 == 0 else "retract"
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
                    "pred_contact": 1 if approach_span // 4 <= i <= approach_span // 2 + 2 else 0,
                    "prob_contact": 0.9,
                    "pred_side_by_side": 1 if i >= n - 3 else 0,
                    "prob_side_by_side": 0.8,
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


def open_scaled_bulk_session(
    tmp_path: Path,
    *,
    n_approach_tasks_per_focal: int = 25,
    bout_len: int = 2,
    strategy: RegenerationStrategy = REGEN_STRATEGY_BATCH_BULK_FRAMEWISE,
) -> tuple[dict[str, Any], EditingSession, Any, Any, BulkDecisionStore]:
    """Open a writable draft on a scaled fixture with eligibility held."""

    built = build_scaled_bulk_package(
        tmp_path / "pkg",
        n_approach_tasks_per_focal=n_approach_tasks_per_focal,
        bout_len=bout_len,
    )
    hold_s9_currently_eligible(source_s8_run_id=built["s8_run_id"])
    session = open_editing_session(
        built["package_dir"],
        require_video=False,
        require_s8_states=True,
    )
    session.enter_editing_mode("bulk_1e")
    session.set_projection_regeneration_strategy(strategy)
    draft = session.create_draft(review_root=tmp_path / "drafts")
    inventory = build_bulk_task_inventory(
        session.inspection.source.behavior_bouts,
        package_run_id=draft.parent_package_run_id,
        package_dir=built["package_dir"],
    )
    store = BulkDecisionStore.open_for_draft(draft, inventory)
    return built, session, draft, inventory, store


def fixture_report_for_session(
    *,
    built: dict[str, Any],
    inventory: Any,
    draft: Any,
    behavior_name: str,
    n_scientific_framewise_changes: int,
) -> Bulk1EFixtureReport:
    from behavioral_review.contracts import OP_BULK_LABEL_APPROVAL

    epoch_markers = [
        e for e in draft.journal.active_events() if e.op == OP_BULK_LABEL_APPROVAL
    ]
    return Bulk1EFixtureReport(
        dense_sample_count=int(built["n_dense"]),
        n_focal_directions=2,
        n_automated_tasks=int(len(inventory.tasks)),
        n_relevant_label_tasks=int(len(inventory.by_label(behavior_name))),
        n_scientific_framewise_changes=int(n_scientific_framewise_changes),
        journal_event_count=int(len(draft.journal.active_events())),
        approval_epoch_count=int(len(epoch_markers)),
        storage_environment="local Windows NTFS tmp_path (synthetic)",
        fixture_eligibility_status=(
            "ineligible without test-only hold_s9_currently_eligible / "
            "patch_s9_currently_eligible"
        ),
        notes=(
            "Synthetic disposable fixture; not laboratory or NAS validation.",
        ),
    )  # noqa: RUF005 - single-note tuple is intentional


def mark_rejected_many_single_persist(
    store: BulkDecisionStore, task_ids: list[Any]
) -> None:
    """Test-harness helper: apply many rejects with one sidecar persist.

    Production ``mark_rejected`` persists per call. Soft benchmarks intentionally
    avoid hundreds of Windows ``os.replace`` calls during setup (marking is
    outside the timed approval window). Not a production API.
    """

    original = store._persist_durable_change  # noqa: SLF001

    def _noop() -> None:
        return None

    store._persist_durable_change = _noop  # type: ignore[method-assign]  # noqa: SLF001
    try:
        for task_id in task_ids:
            store.mark_rejected(task_id)
    finally:
        store._persist_durable_change = original  # type: ignore[method-assign]  # noqa: SLF001
        store._persist_durable_change()  # noqa: SLF001


def time_first_approval(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: Any,
    *,
    behavior_name: str,
    reject_count: int | None = None,
) -> Bulk1ETiming:
    tasks = list(inventory.by_label(behavior_name))
    if reject_count is None:
        reject_count = len(tasks)
    reject_count = min(int(reject_count), len(tasks))
    mark_rejected_many_single_persist(store, [t.task_id for t in tasks[:reject_count]])
    t0 = time.perf_counter()
    result = approve_bulk_label(session, store, inventory, behavior_name=behavior_name)
    wall = (time.perf_counter() - t0) * 1000.0
    if not result.ok:
        raise RuntimeError(f"Approval failed: {result.validation_error}")
    return Bulk1ETiming(
        wall_clock_ms=wall,
        regeneration_count_estimate=int(result.regeneration_count_estimate),
        regeneration_count_measured=int(result.regeneration_count_measured),
        regeneration_strategy=str(result.regeneration_strategy),
        timing_ms=dict(result.timing_ms),
    )


def scientific_snapshot(session: EditingSession) -> dict[str, Any]:
    """Capture comparable scientific/authority state for paired equivalence."""

    from behavioral_review.bulk_decisions import extract_authoritative_approval_epochs

    assert session.working_states is not None
    assert session.reviewed_bouts is not None
    states = session.working_states.copy().sort_values(
        ["dense_frame_idx", "focal_id", "partner_id"]
    ).reset_index(drop=True)
    bouts = session.reviewed_bouts.copy()
    if not bouts.empty:
        sort_cols = [
            c
            for c in (
                "channel",
                "behavior_name",
                "focal_id",
                "partner_id",
                "start_sample_idx",
                "end_sample_idx",
                "bout_id",
            )
            if c in bouts.columns
        ]
        bouts = bouts.sort_values(sort_cols).reset_index(drop=True)
    overlay = session.overlay
    status_rows = []
    for rec in overlay.history:
        status_rows.append(
            {
                "status": rec.status,
                "void_reason": rec.void_reason,
                "source_s8_bout_id": rec.source_s8_bout_id,
                "reviewed_bout_id": rec.reviewed_bout_id,
                "package_bout_id": rec.package_bout_id,
                "channel": rec.channel,
                "active": rec.active,
                "status_target_kind": rec.status_target_kind,
            }
        )
    status_rows.sort(
        key=lambda r: (
            str(r["status"]),
            str(r["source_s8_bout_id"] or ""),
            str(r["reviewed_bout_id"] or ""),
            str(r["void_reason"] or ""),
            bool(r["active"]),
        )
    )
    journal_ops = [
        {
            "op": e.op,
            "event_seq": int(e.event_seq),
            "undo_group_id": e.undo_group_id,
            "label": e.label,
            "start_sample_idx": e.start_sample_idx,
            "end_sample_idx": e.end_sample_idx,
            "focal_id": e.focal_id,
            "partner_id": e.partner_id,
            "target_bout_id": e.target_bout_id,
            "target_bout_id_kind": e.target_bout_id_kind,
            "status": e.status,
            "payload_json": e.payload_json,
        }
        for e in (session.draft.journal.active_events() if session.draft else [])
    ]
    authority = []
    if session.draft is not None:
        for epoch in extract_authoritative_approval_epochs(
            session.draft.journal.active_events()
        ):
            authority.append(
                {
                    "behavior_name": epoch.behavior_name,
                    "approval_kind": epoch.approval_kind,
                    "rejected_task_ids": sorted(epoch.rejected_task_ids),
                    "retained_task_ids": sorted(epoch.retained_task_ids),
                    "newly_removed_task_ids": sorted(epoch.newly_removed_task_ids),
                    "restored_task_ids": sorted(epoch.restored_task_ids),
                    "newly_accepted_task_ids": sorted(epoch.newly_accepted_task_ids),
                    "first_event_seq": int(epoch.first_event_seq),
                    "last_event_seq": int(epoch.last_event_seq),
                    "schema_version": epoch.schema_version,
                    "has_prior": bool(epoch.prior_epoch_id),
                }
            )
    return {
        "states": states,
        "bouts": bouts,
        "statuses": status_rows,
        "journal_ops": journal_ops,
        "authority_epochs": authority,
        "cursor_event_seq": (
            int(session.draft.journal.cursor.cursor_event_seq) if session.draft else -1
        ),
        "redo_high_water_seq": (
            int(session.draft.journal.cursor.redo_high_water_seq)
            if session.draft
            else -1
        ),
    }


def replay_same_events_both_strategies(
    session: EditingSession,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Replay one journal under sequential and batch; return reviewed tables + counts.

    Uses the same baseline, review_run_id, and active event objects so reviewed
    bout identity must match exactly when strategies are scientifically equivalent.
    """

    from behavioral_review.apply import replay_active_correction_chain

    assert session.draft is not None
    assert session.baseline_states is not None
    source = session.inspection.source
    active = list(session.draft.journal.active_events())
    review_run_id = session.draft.review_run_id
    counts = {"sequential": 0, "batch_bulk_framewise": 0}

    def _run(strategy: RegenerationStrategy) -> pd.DataFrame:
        def _count() -> None:
            counts[strategy] += 1

        _working, reviewed, _changed, _n = replay_active_correction_chain(
            session.baseline_states,
            active,
            review_run_id=review_run_id,
            parent_package_run_id=source.package_run_id,
            source_s8_run_id=source.source_s8.run_id,
            source_s7_run_id=source.source_s7_run_id,
            source_s6_run_id=source.source_s6_run_id,
            automated_bouts=source.behavior_bouts,
            sync_index=source.sync_index,
            regeneration_strategy=strategy,
            on_regeneration=_count,
        )
        return reviewed

    seq = _run(REGEN_STRATEGY_SEQUENTIAL)
    batch = _run(REGEN_STRATEGY_BATCH_BULK_FRAMEWISE)
    return seq, batch, counts["sequential"], counts["batch_bulk_framewise"]


def assert_exact_reviewed_bout_identity(
    left: pd.DataFrame, right: pd.DataFrame
) -> None:
    """Require exact reviewed bout_id equality for identical source + event history."""

    left_cols = [
        c
        for c in (
            "bout_id",
            "behavior_name",
            "channel",
            "focal_id",
            "partner_id",
            "start_sample_idx",
            "end_sample_idx",
            "source_s8_bout_id",
            "source_package_bout_id",
        )
        if c in left.columns and c in right.columns
    ]
    pd.testing.assert_frame_equal(
        left[left_cols].reset_index(drop=True),
        right[left_cols].reset_index(drop=True),
        check_dtype=False,
    )


def time_reapproval(
    session: EditingSession,
    store: BulkDecisionStore,
    inventory: Any,
    *,
    behavior_name: str,
) -> Bulk1ETiming:
    """Time a reapproval after reopen (caller sets pending intent)."""

    t0 = time.perf_counter()
    result = reapprove_bulk_label(session, store, inventory, behavior_name=behavior_name)
    wall = (time.perf_counter() - t0) * 1000.0
    if not result.ok:
        raise RuntimeError(f"Reapproval failed: {result.validation_error}")
    return Bulk1ETiming(
        wall_clock_ms=wall,
        regeneration_count_estimate=int(result.regeneration_count_estimate),
        regeneration_count_measured=int(result.regeneration_count_measured),
        regeneration_strategy=str(result.regeneration_strategy),
        timing_ms=dict(result.timing_ms),
    )


_STATE_COMPARE_COLS = (
    "dense_frame_idx",
    "focal_id",
    "partner_id",
    "behavior_label",
    "undefined_reason",
    "label_reconstruction",
    "hierarchy_residual_kind",
    "pred_approach",
    "pred_retract",
    "pred_engaged",
    "pred_nose_to_body",
    "pred_mutually_disengaged",
    "pred_contact",
    "pred_side_by_side",
)


def _normalize_payload_json(raw: str | None) -> str | None:
    """Normalize independently generated operational UUIDs only.

    Normalized (paired independent sessions):
    - epoch_id / prior_epoch_id / prior_approval_epoch_id
    - undo_group_id
    - review_run_id
    - carried_forward_evidence.{prior_epoch_id,epoch_id,removal_event_id}

    Not normalized (must remain comparable):
    - bulk_task_id, source_s8_bout_id, package_bout_id
    - geometry, labels, expected_label / expected_undefined_reason
    - ownership / conflict structural fields
    - task binding and marker partition sets
    """

    if not raw:
        return raw
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(payload, dict):
        return raw
    for key in (
        "epoch_id",
        "prior_epoch_id",
        "prior_approval_epoch_id",
        "undo_group_id",
        "review_run_id",
    ):
        if key in payload and payload[key] is not None:
            payload[key] = f"<{key}>"
    if "carried_forward_evidence" in payload and isinstance(
        payload["carried_forward_evidence"], list
    ):
        # Keep structural evidence; drop opaque epoch refs if present.
        cleaned = []
        for item in payload["carried_forward_evidence"]:
            if isinstance(item, dict):
                row = dict(item)
                for key in ("prior_epoch_id", "epoch_id", "removal_event_id"):
                    if key in row and row[key] is not None:
                        row[key] = f"<{key}>"
                cleaned.append(row)
            else:
                cleaned.append(item)
        payload["carried_forward_evidence"] = cleaned
    return json.dumps(payload, sort_keys=True)


def assert_scientific_equivalence(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    ignore_event_ids: bool = True,
) -> None:
    """Compare paired snapshots; ignore only non-authoritative run-local ids.

    Independent paired sessions may use different review_run_id values, so
    reviewed bout_id strings are compared via geometry + S8/package lineage.
    Same-event-sequence exact identity must use
    ``assert_exact_reviewed_bout_identity`` / ``replay_same_events_both_strategies``.
    """

    del ignore_event_ids  # reserved; normalization always applied for paired runs
    ls = left["states"]
    rs = right["states"]
    cols = [c for c in _STATE_COMPARE_COLS if c in ls.columns and c in rs.columns]
    pd.testing.assert_frame_equal(
        ls[cols].reset_index(drop=True),
        rs[cols].reset_index(drop=True),
        check_dtype=False,
    )

    lb = left["bouts"]
    rb = right["bouts"]
    # Reviewed bout_id embeds review_run_id; compare geometry + S8 lineage instead.
    bout_cols = [
        c
        for c in (
            "behavior_name",
            "channel",
            "focal_id",
            "partner_id",
            "start_sample_idx",
            "end_sample_idx",
            "source_s8_bout_id",
            "source_package_bout_id",
        )
        if c in lb.columns and c in rb.columns
    ]
    if bout_cols:
        pd.testing.assert_frame_equal(
            lb[bout_cols].reset_index(drop=True),
            rb[bout_cols].reset_index(drop=True),
            check_dtype=False,
        )

    def _norm_status(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            item = dict(row)
            # Presence of a reviewed target is compared; the run-local id string
            # itself is normalized for independent sessions.
            item["reviewed_bout_id"] = (
                "<reviewed>" if item.get("reviewed_bout_id") else None
            )
            out.append(item)
        out.sort(
            key=lambda r: (
                str(r["status"]),
                str(r["source_s8_bout_id"] or ""),
                str(r["package_bout_id"] or ""),
                str(r["void_reason"] or ""),
                bool(r["active"]),
            )
        )
        return out

    assert _norm_status(left["statuses"]) == _norm_status(right["statuses"])

    def _normalize_ops(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ug_map: dict[str, str] = {}
        out = []
        for op in ops:
            item = dict(op)
            ug = item.get("undo_group_id")
            if ug:
                if ug not in ug_map:
                    ug_map[ug] = f"<ug_{len(ug_map)}>"
                item["undo_group_id"] = ug_map[ug]
            if item.get("target_bout_id") and item.get("target_bout_id_kind") not in (
                "source_s8_bout_id",
                "package_bout_id",
            ):
                # Reviewed-target accepts are run-local; keep kind + source via payload.
                item["target_bout_id"] = "<reviewed_target>"
            item["payload_json"] = _normalize_payload_json(item.get("payload_json"))
            out.append(item)
        return out

    assert _normalize_ops(left["journal_ops"]) == _normalize_ops(right["journal_ops"])
    assert left.get("authority_epochs", []) == right.get("authority_epochs", [])
    assert left["cursor_event_seq"] == right["cursor_event_seq"]
    assert left["redo_high_water_seq"] == right["redo_high_water_seq"]


# Re-export strategy constants for tests.
SEQUENTIAL = REGEN_STRATEGY_SEQUENTIAL
BATCH = REGEN_STRATEGY_BATCH_BULK_FRAMEWISE
