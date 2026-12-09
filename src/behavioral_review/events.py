"""Correction / review event schema helpers (behavioral_review_correction_events_v1)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from behavioral_review.contracts import (
    BOUT_ID_KIND_INTERVAL,
    BOUT_ID_KIND_PACKAGE,
    BOUT_ID_KIND_REVIEWED,
    BOUT_ID_KIND_SOURCE_S8,
    BULK_APPROVAL_KIND_FIRST,
    BULK_APPROVAL_KIND_REAPPROVAL,
    BULK_APPROVAL_KINDS,
    BULK_APPROVAL_MARKER_SCHEMA_VERSION,
    BULK_APPROVAL_MARKER_SCHEMA_VERSIONS,
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    CORRECTION_EVENTS_SCHEMA_VERSION,
    DECISION_STATUS_VALUES,
    EXCLUSIVE_ETHOGRAM_LABELS,
    IDENTITY_DIRECTIONAL,
    IDENTITY_SYMMETRIC_PAIR,
    KNOWN_OPS,
    OP_ADD_NOTE,
    OP_BULK_LABEL_APPROVAL,
    OP_CLEAR_PARALLEL_PRED,
    OP_DELETE_NOTE,
    OP_EDIT_NOTE,
    OP_MERGE_ADJACENT_BOUTS,
    OP_SESSION_MARKER,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    OP_SET_PARALLEL_PRED,
    OP_SPLIT_BOUT_AT_SAMPLE,
    OP_TRIM_BOUT_BOUNDARY,
    EditingError,
)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def new_event_id() -> str:
    return f"evt_{uuid4().hex}"


def new_undo_group_id() -> str:
    return f"ug_{uuid4().hex}"


def new_client_op_id() -> str:
    return f"cop_{uuid4().hex}"


def pair_id_for(mouse_a: int, mouse_b: int) -> str:
    a, b = (int(mouse_a), int(mouse_b)) if mouse_a <= mouse_b else (int(mouse_b), int(mouse_a))
    return f"{a}|{b}"


@dataclass(slots=True)
class CorrectionEvent:
    """One append-only journal event (framewise, status, note, or marker)."""

    schema_version: str
    event_id: str
    event_seq: int
    timestamp_utc: str
    reviewer_id: str
    op: str
    channel: str | None = None
    identity_grain: str | None = None
    focal_id: int | None = None
    partner_id: int | None = None
    mouse_a_id: int | None = None
    mouse_b_id: int | None = None
    pair_id: str | None = None
    start_sample_idx: int | None = None
    end_sample_idx: int | None = None
    label: str | None = None
    pred_value: int | None = None
    target_bout_id: str | None = None
    target_bout_id_kind: str | None = None
    note_text: str | None = None
    tags_json: str | None = None
    reciprocal: bool = False
    client_op_id: str | None = None
    undo_group_id: str | None = None
    payload_json: str | None = None
    status: str | None = None
    note_id: str | None = None
    void_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CorrectionEvent:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        payload = {k: raw.get(k) for k in known}
        payload["schema_version"] = str(
            payload.get("schema_version") or CORRECTION_EVENTS_SCHEMA_VERSION
        )
        payload["event_id"] = str(payload["event_id"])
        seq_raw = payload["event_seq"]
        if seq_raw is None:
            raise ValueError("event_seq is required")
        payload["event_seq"] = int(seq_raw)
        payload["timestamp_utc"] = str(payload["timestamp_utc"])
        payload["reviewer_id"] = str(payload["reviewer_id"])
        payload["op"] = str(payload["op"])
        payload["reciprocal"] = bool(payload.get("reciprocal") or False)
        for int_field in (
            "focal_id",
            "partner_id",
            "mouse_a_id",
            "mouse_b_id",
            "start_sample_idx",
            "end_sample_idx",
            "pred_value",
        ):
            val = payload.get(int_field)
            if val is None or val == "":
                payload[int_field] = None
            else:
                payload[int_field] = int(val)
        return cls(**payload)  # type: ignore[arg-type]


def validate_event(
    event: CorrectionEvent,
    *,
    n_dense: int,
    allow_reciprocal: bool = False,
) -> None:
    """Reject invalid identities, labels, channels, intervals, and ops."""

    if event.schema_version != CORRECTION_EVENTS_SCHEMA_VERSION:
        raise EditingError(
            f"Unsupported correction event schema {event.schema_version!r}."
        )
    if not event.event_id:
        raise EditingError("event_id is required.")
    if event.event_seq < 1:
        raise EditingError(f"event_seq must be >= 1; got {event.event_seq}.")
    if not str(event.reviewer_id).strip():
        raise EditingError("reviewer_id is required for write events.")
    if event.op not in KNOWN_OPS:
        raise EditingError(f"Unknown or deferred op {event.op!r}.")
    if event.reciprocal and not allow_reciprocal:
        raise EditingError(
            "Reciprocal correction ops are deferred (U2); reciprocal=True rejected."
        )
    if event.op == OP_SET_EXCLUSIVE_LABEL:
        _require_interval(event, n_dense=n_dense)
        _require_directional(event)
        if event.channel not in (None, CHANNEL_EXCLUSIVE):
            raise EditingError(
                f"set_exclusive_label requires channel exclusive; got {event.channel!r}."
            )
        if event.label not in EXCLUSIVE_ETHOGRAM_LABELS:
            raise EditingError(f"Invalid exclusive label {event.label!r}.")
        event.channel = CHANNEL_EXCLUSIVE
        event.identity_grain = IDENTITY_DIRECTIONAL
    elif event.op in (OP_SET_PARALLEL_PRED, OP_CLEAR_PARALLEL_PRED):
        _require_interval(event, n_dense=n_dense)
        _require_symmetric(event)
        if event.channel not in (CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE):
            raise EditingError(
                f"Parallel ops require contact or side_by_side; got {event.channel!r}."
            )
        event.identity_grain = IDENTITY_SYMMETRIC_PAIR
        if event.op == OP_CLEAR_PARALLEL_PRED:
            event.pred_value = 0
        if event.pred_value not in (0, 1):
            raise EditingError(
                f"pred_value must be 0 or 1; got {event.pred_value!r}."
            )
    elif event.op == OP_TRIM_BOUT_BOUNDARY:
        _require_bout_target(event)
        payload = _parse_payload(event)
        if "new_start_sample_idx" not in payload or "new_end_sample_idx" not in payload:
            raise EditingError(
                "trim_bout_boundary requires new_start_sample_idx and "
                "new_end_sample_idx in payload_json."
            )
        ns = int(payload["new_start_sample_idx"])
        ne = int(payload["new_end_sample_idx"])
        if ne < ns:
            raise EditingError("trim new interval end < start.")
        if ns < 0 or ne >= n_dense:
            raise EditingError("trim new interval out of dense range.")
    elif event.op == OP_SPLIT_BOUT_AT_SAMPLE:
        _require_bout_target(event)
        payload = _parse_payload(event)
        if "at_sample_idx" not in payload:
            raise EditingError("split_bout_at_sample requires at_sample_idx.")
        at = int(payload["at_sample_idx"])
        if at < 0 or at >= n_dense:
            raise EditingError("split at_sample_idx out of dense range.")
    elif event.op == OP_MERGE_ADJACENT_BOUTS:
        payload = _parse_payload(event)
        if "bout_id_a" not in payload or "bout_id_b" not in payload:
            raise EditingError("merge_adjacent_bouts requires bout_id_a and bout_id_b.")
    elif event.op == OP_SET_BOUT_REVIEW_STATUS:
        _require_bout_target(event)
        if event.status not in DECISION_STATUS_VALUES:
            raise EditingError(
                f"Invalid review status {event.status!r}; expected one of "
                f"{sorted(DECISION_STATUS_VALUES)}."
            )
    elif event.op in (OP_ADD_NOTE, OP_EDIT_NOTE, OP_DELETE_NOTE):
        if (
            event.op == OP_ADD_NOTE
            and not (event.note_text or "").strip()
        ):
            raise EditingError("add_note requires note_text.")
        if event.op in (OP_EDIT_NOTE, OP_DELETE_NOTE) and not event.note_id:
            raise EditingError(f"{event.op} requires note_id.")
    elif event.op == OP_SESSION_MARKER:
        pass
    elif event.op == OP_BULK_LABEL_APPROVAL:
        _validate_bulk_approval_marker_payload(event)


def _validate_bulk_approval_marker_payload(event: CorrectionEvent) -> None:
    """Validate bulk_label_approval_marker payload without mutating science."""

    payload = _parse_payload(event)
    if not payload:
        raise EditingError("bulk_label_approval_marker requires payload_json.")
    schema = payload.get("schema_version")
    if schema not in BULK_APPROVAL_MARKER_SCHEMA_VERSIONS:
        raise EditingError(
            f"Unsupported bulk approval marker schema_version={schema!r}; "
            f"expected one of {sorted(BULK_APPROVAL_MARKER_SCHEMA_VERSIONS)!r}."
        )
    required = (
        "epoch_id",
        "behavior_name",
        "review_run_id",
        "parent_package_run_id",
        "undo_group_id",
        "first_event_seq",
        "last_event_seq",
        "rejected_task_ids",
        "retained_task_ids",
        "inventory_package_run_id",
        "n_rejected",
        "n_retained",
        "residual_representation",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise EditingError(
            "bulk_label_approval_marker payload missing required fields: "
            f"{missing!r}."
        )
    if not str(payload.get("epoch_id") or "").strip():
        raise EditingError("bulk_label_approval_marker epoch_id is required.")
    if not str(payload.get("behavior_name") or "").strip():
        raise EditingError("bulk_label_approval_marker behavior_name is required.")
    try:
        first_seq = int(payload["first_event_seq"])
        last_seq = int(payload["last_event_seq"])
        n_rejected = int(payload["n_rejected"])
        n_retained = int(payload["n_retained"])
    except (TypeError, ValueError) as exc:
        raise EditingError(
            "bulk_label_approval_marker event-seq / count fields must be integers."
        ) from exc
    if last_seq < first_seq:
        raise EditingError(
            "bulk_label_approval_marker event-seq range is invalid "
            f"[{first_seq}, {last_seq}]."
        )
    if int(event.event_seq) != last_seq:
        raise EditingError(
            "bulk_label_approval_marker event_seq must equal last_event_seq "
            f"(got event_seq={event.event_seq}, last_event_seq={last_seq})."
        )
    rejected = payload.get("rejected_task_ids")
    retained = payload.get("retained_task_ids")
    if not isinstance(rejected, list) or not isinstance(retained, list):
        raise EditingError(
            "bulk_label_approval_marker rejected/retained task ids must be lists."
        )
    if len(rejected) != n_rejected or len(retained) != n_retained:
        raise EditingError(
            "bulk_label_approval_marker n_rejected/n_retained do not match task lists."
        )
    overlap = set(str(x) for x in rejected) & set(str(x) for x in retained)
    if overlap:
        raise EditingError(
            "bulk_label_approval_marker has ambiguous task intent overlap: "
            f"{sorted(overlap)!r}."
        )
    residual = payload.get("residual_representation")
    if not isinstance(residual, dict) or not residual:
        raise EditingError(
            "bulk_label_approval_marker residual_representation must be an object."
        )
    if event.undo_group_id and str(payload.get("undo_group_id")) != str(
        event.undo_group_id
    ):
        raise EditingError(
            "bulk_label_approval_marker undo_group_id must match the event group."
        )
    approval_kind = str(payload.get("approval_kind") or BULK_APPROVAL_KIND_FIRST)
    if approval_kind not in BULK_APPROVAL_KINDS:
        raise EditingError(
            f"bulk_label_approval_marker unsupported approval_kind={approval_kind!r}."
        )
    if schema == BULK_APPROVAL_MARKER_SCHEMA_VERSION:
        if approval_kind != BULK_APPROVAL_KIND_FIRST:
            raise EditingError(
                "v1 bulk approval markers must use approval_kind='first'."
            )
        return
    # v2 reapproval / extended first-approval transition contract.
    if approval_kind == BULK_APPROVAL_KIND_REAPPROVAL:
        prior = str(payload.get("prior_epoch_id") or "").strip()
        if not prior:
            raise EditingError(
                "reapproval marker requires prior_epoch_id."
            )
        for key in (
            "newly_removed_task_ids",
            "restored_task_ids",
            "unchanged_rejected_task_ids",
            "unchanged_retained_task_ids",
            "newly_accepted_task_ids",
        ):
            value = payload.get(key)
            if not isinstance(value, list):
                raise EditingError(
                    f"bulk_label_approval_marker {key} must be a list."
                )
        rejected_set = {str(x) for x in rejected}
        retained_set = {str(x) for x in retained}
        newly_removed = {str(x) for x in payload["newly_removed_task_ids"]}
        restored = {str(x) for x in payload["restored_task_ids"]}
        unchanged_rejected = {
            str(x) for x in payload["unchanged_rejected_task_ids"]
        }
        unchanged_retained = {
            str(x) for x in payload["unchanged_retained_task_ids"]
        }
        newly_accepted = {str(x) for x in payload["newly_accepted_task_ids"]}
        if newly_removed | unchanged_rejected != rejected_set:
            raise EditingError(
                "reapproval marker rejected partition does not equal "
                "newly_removed ∪ unchanged_rejected."
            )
        if restored | unchanged_retained != retained_set:
            raise EditingError(
                "reapproval marker retained partition does not equal "
                "restored ∪ unchanged_retained."
            )
        if newly_accepted - retained_set:
            raise EditingError(
                "reapproval marker newly_accepted_task_ids must be ⊆ retained."
            )
        if newly_removed & restored:
            raise EditingError(
                "reapproval marker has overlap between newly_removed and restored."
            )


def _require_interval(event: CorrectionEvent, *, n_dense: int) -> None:
    if event.start_sample_idx is None or event.end_sample_idx is None:
        raise EditingError(f"{event.op} requires inclusive start/end sample indices.")
    start = int(event.start_sample_idx)
    end = int(event.end_sample_idx)
    if end < start:
        raise EditingError(
            f"Illegal empty/inverted interval [{start}, {end}] (inclusive)."
        )
    if start < 0 or end >= n_dense:
        raise EditingError(
            f"Interval [{start}, {end}] outside dense range [0, {n_dense - 1}]."
        )


def _require_directional(event: CorrectionEvent) -> None:
    if event.focal_id is None or event.partner_id is None:
        raise EditingError(f"{event.op} requires focal_id and partner_id.")
    if int(event.focal_id) == int(event.partner_id):
        raise EditingError("focal_id and partner_id must differ.")
    a = min(int(event.focal_id), int(event.partner_id))
    b = max(int(event.focal_id), int(event.partner_id))
    event.mouse_a_id = a
    event.mouse_b_id = b
    event.pair_id = pair_id_for(a, b)


def _require_symmetric(event: CorrectionEvent) -> None:
    if event.mouse_a_id is None or event.mouse_b_id is None:
        if event.focal_id is not None and event.partner_id is not None:
            event.mouse_a_id = min(int(event.focal_id), int(event.partner_id))
            event.mouse_b_id = max(int(event.focal_id), int(event.partner_id))
        else:
            raise EditingError(f"{event.op} requires mouse_a_id and mouse_b_id.")
    a = int(event.mouse_a_id)
    b = int(event.mouse_b_id)
    if a == b:
        raise EditingError("mouse_a_id and mouse_b_id must differ.")
    if a > b:
        a, b = b, a
    event.mouse_a_id = a
    event.mouse_b_id = b
    event.pair_id = pair_id_for(a, b)
    # Parallel ops never invent directional focal/partner on bout rows.
    event.focal_id = None
    event.partner_id = None


def _require_bout_target(event: CorrectionEvent) -> None:
    if not event.target_bout_id:
        raise EditingError(f"{event.op} requires target_bout_id.")
    kind = event.target_bout_id_kind
    if kind is None:
        event.target_bout_id_kind = BOUT_ID_KIND_SOURCE_S8
        return
    if kind not in {
        BOUT_ID_KIND_SOURCE_S8,
        BOUT_ID_KIND_PACKAGE,
        BOUT_ID_KIND_REVIEWED,
        BOUT_ID_KIND_INTERVAL,
    }:
        raise EditingError(f"Invalid target_bout_id_kind {kind!r}.")


def _parse_payload(event: CorrectionEvent) -> dict[str, Any]:
    if not event.payload_json:
        return {}
    try:
        raw = json.loads(event.payload_json)
    except json.JSONDecodeError as exc:
        raise EditingError(f"Invalid payload_json: {exc}") from exc
    if not isinstance(raw, dict):
        raise EditingError("payload_json must be a JSON object.")
    return raw


def build_event(
    *,
    op: str,
    reviewer_id: str,
    event_seq: int,
    undo_group_id: str | None = None,
    client_op_id: str | None = None,
    **fields: Any,
) -> CorrectionEvent:
    event = CorrectionEvent(
        schema_version=CORRECTION_EVENTS_SCHEMA_VERSION,
        event_id=new_event_id(),
        event_seq=int(event_seq),
        timestamp_utc=utc_now_iso(),
        reviewer_id=str(reviewer_id).strip(),
        op=op,
        undo_group_id=undo_group_id or new_undo_group_id(),
        client_op_id=client_op_id or new_client_op_id(),
        **fields,
    )
    return event
