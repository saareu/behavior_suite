"""Pending bulk-review decision staging and draft-bound persistence (Increment 1B).

Sparse rejected-task staging lives under ``working/bulk_review_decisions.json``.
Mark/restore never mutates the correction journal, projection, S8/S9 artifacts,
or scientific bout statuses. Applied scientific approval remains journal-derived;
sidecar approval fields are reconstructible cache only.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from behavioral_review.bulk_tasks import BulkTask, BulkTaskId, BulkTaskInventory
from behavioral_review.contracts import (
    BULK_APPROVAL_MARKER_SCHEMA_VERSION,
    BULK_APPROVAL_RESIDUAL_REPRESENTATION,
    BULK_APPROVAL_STATE_APPROVED,
    BULK_APPROVAL_STATE_CACHE_VALUES,
    BULK_APPROVAL_STATE_PENDING,
    BULK_APPROVAL_STATE_REOPENED,
    BULK_APPROVAL_STATE_UNREVIEWED,
    BULK_DECISIONS_SCHEMA_VERSION,
    BULK_REVIEW_DECISIONS_FILENAME,
    BULK_STAGING_MODE_INITIAL,
    BULK_STAGING_MODE_REOPENED,
    BULK_STAGING_MODES,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
    PROPOSED_BULK_APPROVAL_MARKER_SCHEMA_VERSION,
    STATUS_ACCEPTED,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    BulkDecisionError,
)
from behavioral_review.draft import WorkingDraft, _atomic_write_json
from behavioral_review.events import CorrectionEvent, utc_now_iso


@dataclass(frozen=True, slots=True)
class BulkDecisionPins:
    """Draft-bound identity + source digest pins for decision persistence."""

    review_run_id: str
    parent_package_run_id: str
    parent_package_manifest_sha256: str
    parent_sync_index_sha256: str | None
    parent_behavior_bouts_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_run_id": self.review_run_id,
            "parent_package_run_id": self.parent_package_run_id,
            "parent_package_manifest_sha256": self.parent_package_manifest_sha256,
            "parent_sync_index_sha256": self.parent_sync_index_sha256,
            "parent_behavior_bouts_sha256": self.parent_behavior_bouts_sha256,
        }


@dataclass(frozen=True, slots=True)
class BulkDecisionCounts:
    """Total / marked / retained-candidate counts for a behavior or whole store."""

    total: int
    marked: int
    retained: int


@dataclass
class LabelDecisionState:
    """Sparse pending decisions + reconstructible staging cache for one label."""

    behavior_name: str
    rejected_task_ids: set[str] = field(default_factory=set)
    staging_mode: str = BULK_STAGING_MODE_INITIAL
    relative_to_approval_epoch_id: str | None = None
    # Reconstructible / derived only — never independent scientific authority.
    approval_state_cache: str = BULK_APPROVAL_STATE_UNREVIEWED
    updated_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "behavior_name": self.behavior_name,
            "rejected_task_ids": sorted(self.rejected_task_ids),
            "staging_mode": self.staging_mode,
            "relative_to_approval_epoch_id": self.relative_to_approval_epoch_id,
            "approval_state_cache": self.approval_state_cache,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True, slots=True)
class AuthoritativeApprovalEpoch:
    """Explicit journal-derived approval epoch supplied by the caller.

    Increment 1B never invents approval evidence. Callers that lack a complete
    marker payload must omit the epoch; helpers fail closed rather than guess.
    """

    epoch_id: str
    behavior_name: str
    undo_group_id: str
    marker_event_seq: int
    first_event_seq: int
    last_event_seq: int
    rejected_task_ids: tuple[str, ...]
    retained_task_ids: tuple[str, ...]
    parent_package_run_id: str
    review_run_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "behavior_name": self.behavior_name,
            "undo_group_id": self.undo_group_id,
            "marker_event_seq": int(self.marker_event_seq),
            "first_event_seq": int(self.first_event_seq),
            "last_event_seq": int(self.last_event_seq),
            "rejected_task_ids": list(self.rejected_task_ids),
            "retained_task_ids": list(self.retained_task_ids),
            "parent_package_run_id": self.parent_package_run_id,
            "review_run_id": self.review_run_id,
        }


@dataclass(frozen=True, slots=True)
class ProposedApprovalMarkerPayload:
    """Journal marker payload for whole-label bulk approval (Increment 1C)."""

    schema_version: str
    marker_kind: str
    epoch_id: str
    behavior_name: str
    review_run_id: str
    parent_package_run_id: str
    undo_group_id: str
    rejected_task_ids: tuple[str, ...]
    retained_task_ids: tuple[str, ...]
    first_event_seq: int
    last_event_seq: int
    inventory_package_run_id: str
    n_rejected: int
    n_retained: int
    residual_representation: Mapping[str, str] = field(
        default_factory=lambda: dict(BULK_APPROVAL_RESIDUAL_REPRESENTATION)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "marker_kind": self.marker_kind,
            "op": OP_BULK_LABEL_APPROVAL,
            "epoch_id": self.epoch_id,
            "behavior_name": self.behavior_name,
            "review_run_id": self.review_run_id,
            "parent_package_run_id": self.parent_package_run_id,
            "undo_group_id": self.undo_group_id,
            "rejected_task_ids": list(self.rejected_task_ids),
            "retained_task_ids": list(self.retained_task_ids),
            "first_event_seq": int(self.first_event_seq),
            "last_event_seq": int(self.last_event_seq),
            "inventory_package_run_id": self.inventory_package_run_id,
            "n_rejected": int(self.n_rejected),
            "n_retained": int(self.n_retained),
            "residual_representation": dict(self.residual_representation),
        }


@dataclass(frozen=True, slots=True)
class LabelApprovalView:
    """Derived approval view for one label (never from sidecar alone)."""

    behavior_name: str
    scientifically_approved: bool
    active_epoch: AuthoritativeApprovalEpoch | None
    staging_mode: str
    relative_to_approval_epoch_id: str | None
    approval_state_cache: str
    pending_rejected_task_ids: tuple[str, ...]


class BulkDecisionStore:
    """Writable or read-only pending decision store bound to one draft + inventory."""

    def __init__(
        self,
        *,
        pins: BulkDecisionPins,
        inventory: BulkTaskInventory,
        labels: dict[str, LabelDecisionState] | None = None,
        path: Path | None = None,
        writable: bool = False,
        draft: WorkingDraft | None = None,
        authorized_holder_id: str | None = None,
        sidecar_present: bool = False,
    ) -> None:
        if inventory.package_run_id != pins.parent_package_run_id:
            raise BulkDecisionError(
                "Inventory package_run_id does not match draft parent package "
                f"({inventory.package_run_id!r} vs {pins.parent_package_run_id!r})."
            )
        self._pins = pins
        self._inventory = inventory
        self._task_index = {
            t.task_id.encode(): t for t in inventory.tasks
        }
        self._labels: dict[str, LabelDecisionState] = {
            name: state for name, state in (labels or {}).items()
        }
        self._path = path
        self._writable = bool(writable)
        # Originating draft/lock retained for live write-time ownership checks.
        # Authorization is bound to the holder_id of the acquisition that opened
        # this writable store (not a cached boolean snapshot of is_held).
        self._draft = draft
        self._authorized_holder_id = (
            None if authorized_holder_id is None else str(authorized_holder_id)
        )
        self._sidecar_present = bool(sidecar_present)
        self._validate_all_known_task_refs()

    # --- construction -------------------------------------------------------

    @classmethod
    def open_for_draft(
        cls,
        draft: WorkingDraft,
        inventory: BulkTaskInventory,
        *,
        writable: bool | None = None,
    ) -> BulkDecisionStore:
        """Open or initialize the decision store for an existing working draft.

        Missing sidecar in a valid draft initializes an empty in-memory decision
        set (historical drafts remain compatible). Read-only / lockless sessions
        never write the sidecar.
        """

        pins = pins_from_working_draft(draft)
        path = decisions_sidecar_path(draft)
        allow_write = draft.lock.is_held if writable is None else bool(writable)
        if allow_write and not draft.lock.is_held:
            raise BulkDecisionError(
                "Decision writes require a held WriterLock on the working draft."
            )
        authorized_holder_id = draft.lock.holder_id if allow_write else None
        if allow_write and not authorized_holder_id:
            raise BulkDecisionError(
                "Decision writes require a held WriterLock on the working draft."
            )
        if not path.is_file():
            return cls(
                pins=pins,
                inventory=inventory,
                labels={},
                path=path,
                writable=allow_write,
                draft=draft,
                authorized_holder_id=authorized_holder_id,
                sidecar_present=False,
            )
        raw = _read_sidecar_json(path)
        labels = _parse_and_validate_sidecar(
            raw,
            expected_pins=pins,
            inventory=inventory,
        )
        return cls(
            pins=pins,
            inventory=inventory,
            labels=labels,
            path=path,
            writable=allow_write,
            draft=draft,
            authorized_holder_id=authorized_holder_id,
            sidecar_present=True,
        )

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        inventory: BulkTaskInventory,
        expected_pins: BulkDecisionPins,
        path: Path | None = None,
        writable: bool = False,
        draft: WorkingDraft | None = None,
        authorized_holder_id: str | None = None,
    ) -> BulkDecisionStore:
        """Validate a payload and build an in-memory store (no automatic write)."""

        labels = _parse_and_validate_sidecar(
            payload,
            expected_pins=expected_pins,
            inventory=inventory,
        )
        return cls(
            pins=expected_pins,
            inventory=inventory,
            labels=labels,
            path=path,
            writable=writable,
            draft=draft,
            authorized_holder_id=authorized_holder_id,
            sidecar_present=True,
        )

    # --- identity / accessors -----------------------------------------------

    @property
    def pins(self) -> BulkDecisionPins:
        return self._pins

    @property
    def inventory(self) -> BulkTaskInventory:
        return self._inventory

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def writable(self) -> bool:
        return self._writable

    @property
    def draft(self) -> WorkingDraft | None:
        return self._draft

    @property
    def authorized_holder_id(self) -> str | None:
        return self._authorized_holder_id

    @property
    def sidecar_present(self) -> bool:
        return self._sidecar_present

    def label_state(self, behavior_name: str) -> LabelDecisionState | None:
        return self._labels.get(str(behavior_name))

    def label_states(self) -> dict[str, LabelDecisionState]:
        return {k: self._clone_label(v) for k, v in self._labels.items()}

    # --- decision operations ------------------------------------------------

    def is_marked(self, task_id: str | BulkTaskId) -> bool:
        task = self._require_task(task_id)
        state = self._labels.get(task.behavior_name)
        if state is None:
            return False
        return task.task_id.encode() in state.rejected_task_ids

    def mark_rejected(self, task_id: str | BulkTaskId) -> bool:
        """Mark a valid inventory task for pending rejection.

        Idempotent: repeated marks do not create duplicates. Persists when
        writable. Returns True when the task newly became marked.
        """

        task = self._require_task(task_id)
        encoded = task.task_id.encode()
        state = self._ensure_label(task.behavior_name)
        if encoded in state.rejected_task_ids:
            return False
        previous = self._snapshot_label(task.behavior_name)
        state.rejected_task_ids.add(encoded)
        state.updated_at_utc = utc_now_iso()
        if state.approval_state_cache in (
            BULK_APPROVAL_STATE_UNREVIEWED,
            BULK_APPROVAL_STATE_APPROVED,
        ):
            # Staging activity; Approved cache alone is never scientific truth.
            if state.staging_mode == BULK_STAGING_MODE_REOPENED:
                state.approval_state_cache = BULK_APPROVAL_STATE_REOPENED
            else:
                state.approval_state_cache = BULK_APPROVAL_STATE_PENDING
        try:
            self._persist_durable_change()
        except Exception:
            self._restore_label(task.behavior_name, previous)
            raise
        return True

    def restore(self, task_id: str | BulkTaskId) -> bool:
        """Clear a pending rejection mark. Unmarked restore is a harmless no-op."""

        task = self._require_task(task_id)
        encoded = task.task_id.encode()
        state = self._labels.get(task.behavior_name)
        if state is None or encoded not in state.rejected_task_ids:
            return False
        previous = self._snapshot_label(task.behavior_name)
        state.rejected_task_ids.discard(encoded)
        state.updated_at_utc = utc_now_iso()
        if (
            not state.rejected_task_ids
            and state.staging_mode == BULK_STAGING_MODE_INITIAL
            and state.approval_state_cache == BULK_APPROVAL_STATE_PENDING
        ):
            state.approval_state_cache = BULK_APPROVAL_STATE_UNREVIEWED
        try:
            self._persist_durable_change()
        except Exception:
            self._restore_label(task.behavior_name, previous)
            raise
        return True

    def marked_task_ids(self, behavior_name: str) -> tuple[str, ...]:
        state = self._labels.get(str(behavior_name))
        if state is None:
            return ()
        # Stable order following inventory order for that label.
        wanted = state.rejected_task_ids
        return tuple(
            t.task_id.encode()
            for t in self._inventory.by_label(behavior_name)
            if t.task_id.encode() in wanted
        )

    def marked_tasks(self, behavior_name: str) -> tuple[BulkTask, ...]:
        ids = set(self.marked_task_ids(behavior_name))
        return tuple(
            t for t in self._inventory.by_label(behavior_name) if t.task_id.encode() in ids
        )

    def retained_candidates(self, behavior_name: str) -> tuple[BulkTask, ...]:
        """Tasks of the label that are not marked rejected (not scientifically accepted)."""

        marked = set(self.marked_task_ids(behavior_name))
        return tuple(
            t
            for t in self._inventory.by_label(behavior_name)
            if t.task_id.encode() not in marked
        )

    def counts(self, behavior_name: str | None = None) -> BulkDecisionCounts:
        if behavior_name is None:
            total = int(self._inventory.n_tasks)
            marked = sum(len(s.rejected_task_ids) for s in self._labels.values())
            return BulkDecisionCounts(
                total=total, marked=marked, retained=total - marked
            )
        tasks = self._inventory.by_label(behavior_name)
        total = len(tasks)
        marked = len(self.marked_task_ids(behavior_name))
        return BulkDecisionCounts(
            total=total, marked=marked, retained=total - marked
        )

    # --- reopen staging / approval contracts --------------------------------

    def begin_reopened_staging(
        self,
        behavior_name: str,
        *,
        relative_to_epoch: AuthoritativeApprovalEpoch,
    ) -> None:
        """Sidecar-only reopen staging relative to an explicit prior approval epoch.

        Does not mutate science. Pending marks already present are preserved.
        Requires a complete authoritative epoch for the same behavior/draft pins.
        """

        label = str(behavior_name)
        self._validate_epoch_for_store(relative_to_epoch, behavior_name=label)
        previous = self._snapshot_label(label)
        state = self._ensure_label(label)
        state.staging_mode = BULK_STAGING_MODE_REOPENED
        state.relative_to_approval_epoch_id = relative_to_epoch.epoch_id
        state.approval_state_cache = BULK_APPROVAL_STATE_REOPENED
        state.updated_at_utc = utc_now_iso()
        try:
            self._persist_durable_change()
        except Exception:
            self._restore_label(label, previous)
            raise

    def apply_approval_cache_reconciliation(
        self,
        *,
        authoritative_epochs: Sequence[AuthoritativeApprovalEpoch],
        cursor_event_seq: int,
        superseded_event_seqs: Collection[int] | None = None,
        persist: bool = True,
    ) -> dict[str, LabelApprovalView]:
        """Update reconstructible approval caches from authoritative journal inputs.

        Reopened staging pending marks are preserved even when a prior approval
        epoch remains active. Sidecar cache alone never establishes scientific
        Approved.
        """

        views = build_label_approval_views(
            store=self,
            authoritative_epochs=authoritative_epochs,
            cursor_event_seq=cursor_event_seq,
            superseded_event_seqs=superseded_event_seqs,
        )
        snapshots = {name: self._snapshot_label(name) for name in self._labels}
        try:
            for behavior, view in views.items():
                state = self._ensure_label(behavior)
                state.approval_state_cache = view.approval_state_cache
                # Preserve reopen linkage when staging is reopened.
                if (
                    state.staging_mode == BULK_STAGING_MODE_REOPENED
                    and state.relative_to_approval_epoch_id is None
                    and view.active_epoch is not None
                ):
                    state.relative_to_approval_epoch_id = view.active_epoch.epoch_id
                state.updated_at_utc = utc_now_iso()
            if persist:
                self._persist_durable_change()
        except Exception:
            for name, snap in snapshots.items():
                self._restore_label(name, snap)
            raise
        return views

    # --- persistence --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BULK_DECISIONS_SCHEMA_VERSION,
            **self._pins.to_dict(),
            "labels": {
                name: state.to_dict()
                for name, state in sorted(self._labels.items())
            },
            # Reconstructible cache only; not an independent source of truth.
            "approval_epochs_cache": [],
        }

    def persist(self) -> None:
        """Atomically persist the current decision set (writable lock required)."""

        self._persist_durable_change()

    def _persist_durable_change(self) -> None:
        self._require_write_authorization()
        if self._path is None:
            raise BulkDecisionError("Decision store has no sidecar path.")
        _atomic_write_json(self._path, self.to_dict())
        self._sidecar_present = True

    # --- internals ----------------------------------------------------------

    def _require_write_authorization(self) -> None:
        """Live WriterLock ownership gate for every durable sidecar write.

        Mirrors EditingSession's live ``draft.lock.is_held`` gate and adds the
        existing eligibility-style holder_id match against on-disk lock state.
        Writable stores are also bound to the specific acquisition
        (``authorized_holder_id``) that opened them, so release/reacquire of
        the same ``WriterLock`` object cannot silently revive a stale store.
        """

        if not self._writable:
            raise BulkDecisionError(
                "Decision store is read-only; refusing sidecar mutation."
            )
        if self._draft is None:
            raise BulkDecisionError(
                "Decision writes require a bound working draft with WriterLock."
            )
        lock = self._draft.lock
        if not lock.is_held or lock.holder_id is None:
            raise BulkDecisionError(
                "Decision writes require a held WriterLock on the working draft."
            )
        if (
            self._authorized_holder_id is None
            or lock.holder_id != self._authorized_holder_id
        ):
            raise BulkDecisionError(
                "Decision writes require the WriterLock acquisition that "
                "authorized this store."
            )
        existing = lock.read()
        if existing is None or existing.holder_id != lock.holder_id:
            raise BulkDecisionError(
                "Decision writes require live ownership of the draft WriterLock."
            )

    def _require_task(self, task_id: str | BulkTaskId) -> BulkTask:
        key = task_id.encode() if isinstance(task_id, BulkTaskId) else str(task_id)
        task = self._task_index.get(key)
        if task is None:
            raise BulkDecisionError(f"Unknown bulk task_id={key!r}.")
        return task

    def _ensure_label(self, behavior_name: str) -> LabelDecisionState:
        name = str(behavior_name)
        state = self._labels.get(name)
        if state is None:
            state = LabelDecisionState(behavior_name=name)
            self._labels[name] = state
        return state

    def _clone_label(self, state: LabelDecisionState) -> LabelDecisionState:
        return LabelDecisionState(
            behavior_name=state.behavior_name,
            rejected_task_ids=set(state.rejected_task_ids),
            staging_mode=state.staging_mode,
            relative_to_approval_epoch_id=state.relative_to_approval_epoch_id,
            approval_state_cache=state.approval_state_cache,
            updated_at_utc=state.updated_at_utc,
        )

    def _snapshot_label(self, behavior_name: str) -> LabelDecisionState | None:
        state = self._labels.get(str(behavior_name))
        if state is None:
            return None
        return self._clone_label(state)

    def _restore_label(
        self, behavior_name: str, previous: LabelDecisionState | None
    ) -> None:
        name = str(behavior_name)
        if previous is None:
            self._labels.pop(name, None)
        else:
            self._labels[name] = previous

    def _validate_all_known_task_refs(self) -> None:
        for state in self._labels.values():
            for task_id in state.rejected_task_ids:
                if task_id not in self._task_index:
                    raise BulkDecisionError(
                        f"Unknown bulk task_id={task_id!r} in decision sidecar."
                    )
                task = self._task_index[task_id]
                if task.behavior_name != state.behavior_name:
                    raise BulkDecisionError(
                        f"Task {task_id!r} belongs to behavior "
                        f"{task.behavior_name!r}, not {state.behavior_name!r}."
                    )

    def _validate_epoch_for_store(
        self,
        epoch: AuthoritativeApprovalEpoch,
        *,
        behavior_name: str,
    ) -> None:
        if not epoch.epoch_id or not str(epoch.epoch_id).strip():
            raise BulkDecisionError("Approval epoch_id is required.")
        if epoch.behavior_name != behavior_name:
            raise BulkDecisionError(
                f"Approval epoch behavior {epoch.behavior_name!r} does not match "
                f"{behavior_name!r}."
            )
        if epoch.review_run_id != self._pins.review_run_id:
            raise BulkDecisionError(
                "Approval epoch review_run_id does not match decision store "
                f"({epoch.review_run_id!r} vs {self._pins.review_run_id!r})."
            )
        if epoch.parent_package_run_id != self._pins.parent_package_run_id:
            raise BulkDecisionError(
                "Approval epoch parent_package_run_id does not match decision store."
            )
        if int(epoch.last_event_seq) < int(epoch.first_event_seq):
            raise BulkDecisionError(
                "Approval epoch event-seq range is invalid "
                f"[{epoch.first_event_seq}, {epoch.last_event_seq}]."
            )
        if int(epoch.marker_event_seq) < int(epoch.first_event_seq) or int(
            epoch.marker_event_seq
        ) > int(epoch.last_event_seq):
            raise BulkDecisionError(
                "Approval marker_event_seq is outside the epoch event-seq range."
            )
        for task_id in (*epoch.rejected_task_ids, *epoch.retained_task_ids):
            task = self._task_index.get(str(task_id))
            if task is None:
                raise BulkDecisionError(
                    f"Approval epoch references unknown task_id={task_id!r}."
                )
            if task.behavior_name != behavior_name:
                raise BulkDecisionError(
                    f"Approval epoch task {task_id!r} is not label {behavior_name!r}."
                )
        overlap = set(epoch.rejected_task_ids) & set(epoch.retained_task_ids)
        if overlap:
            raise BulkDecisionError(
                "Approval epoch has ambiguous task intent overlap: "
                f"{sorted(overlap)!r}."
            )


def decisions_sidecar_path(draft: WorkingDraft) -> Path:
    return Path(draft.working_dir) / BULK_REVIEW_DECISIONS_FILENAME


def pins_from_working_draft(draft: WorkingDraft) -> BulkDecisionPins:
    manifest = draft.working_manifest
    review_run_id = str(manifest.get("review_run_id") or draft.review_run_id)
    parent_package_run_id = str(
        manifest.get("parent_package_run_id") or draft.parent_package_run_id
    )
    manifest_sha = manifest.get("parent_package_manifest_sha256")
    if not isinstance(manifest_sha, str) or not manifest_sha.strip():
        raise BulkDecisionError(
            "working_manifest missing required parent_package_manifest_sha256 pin."
        )
    sync_sha = manifest.get("parent_sync_index_sha256")
    bouts_sha = manifest.get("parent_behavior_bouts_sha256")
    return BulkDecisionPins(
        review_run_id=review_run_id,
        parent_package_run_id=parent_package_run_id,
        parent_package_manifest_sha256=str(manifest_sha),
        parent_sync_index_sha256=(
            None if sync_sha is None else str(sync_sha) if sync_sha != "" else None
        ),
        parent_behavior_bouts_sha256=(
            None if bouts_sha is None else str(bouts_sha) if bouts_sha != "" else None
        ),
    )


def build_proposed_approval_marker_payload(
    *,
    epoch_id: str,
    behavior_name: str,
    review_run_id: str,
    parent_package_run_id: str,
    undo_group_id: str,
    rejected_task_ids: Sequence[str],
    retained_task_ids: Sequence[str],
    first_event_seq: int,
    last_event_seq: int,
    inventory_package_run_id: str,
    residual_representation: Mapping[str, str] | None = None,
) -> ProposedApprovalMarkerPayload:
    """Construct the 1C approval-marker payload (does not write journal)."""

    rejected = tuple(str(x) for x in rejected_task_ids)
    retained = tuple(str(x) for x in retained_task_ids)
    overlap = set(rejected) & set(retained)
    if overlap:
        raise BulkDecisionError(
            f"Approval marker payload has ambiguous task overlap: {sorted(overlap)!r}."
        )
    if not epoch_id or not str(epoch_id).strip():
        raise BulkDecisionError("Approval marker epoch_id is required.")
    if int(last_event_seq) < int(first_event_seq):
        raise BulkDecisionError("Approval marker event-seq range is invalid.")
    residual = dict(
        residual_representation
        if residual_representation is not None
        else BULK_APPROVAL_RESIDUAL_REPRESENTATION
    )
    if not residual:
        raise BulkDecisionError(
            "Approval marker residual_representation must be non-empty."
        )
    return ProposedApprovalMarkerPayload(
        schema_version=BULK_APPROVAL_MARKER_SCHEMA_VERSION,
        marker_kind=OP_BULK_LABEL_APPROVAL,
        epoch_id=str(epoch_id),
        behavior_name=str(behavior_name),
        review_run_id=str(review_run_id),
        parent_package_run_id=str(parent_package_run_id),
        undo_group_id=str(undo_group_id),
        rejected_task_ids=rejected,
        retained_task_ids=retained,
        first_event_seq=int(first_event_seq),
        last_event_seq=int(last_event_seq),
        inventory_package_run_id=str(inventory_package_run_id),
        n_rejected=len(rejected),
        n_retained=len(retained),
        residual_representation=residual,
    )


def extract_structural_approval_epochs(
    events: Sequence[CorrectionEvent],
    *,
    require_complete_group: bool = True,
) -> tuple[AuthoritativeApprovalEpoch, ...]:
    """Parse marker events into structural approval-group candidates.

    Structural validation checks dense seq coverage, shared undo group, marker
    last, and removal/accept **counts**. It does **not** establish scientific
    approval authority by itself.
    """

    by_seq = {int(e.event_seq): e for e in events}
    epochs: list[AuthoritativeApprovalEpoch] = []
    for event in events:
        if event.op != OP_BULK_LABEL_APPROVAL:
            continue
        try:
            epoch = _epoch_from_marker_event(event)
            if require_complete_group:
                _assert_approval_group_complete(epoch, by_seq)
        except BulkDecisionError:
            continue
        epochs.append(epoch)
    return tuple(epochs)


def extract_authoritative_approval_epochs(
    events: Sequence[CorrectionEvent],
    *,
    require_complete_group: bool = True,
    inventory: BulkTaskInventory | None = None,
    draft_pins: BulkDecisionPins | None = None,
    cursor_event_seq: int | None = None,
    superseded_event_seqs: Collection[int] | None = None,
) -> tuple[AuthoritativeApprovalEpoch, ...]:
    """Return only contextually validated authoritative approval epochs.

    Event-only structural parsing is insufficient for authority. When
    ``inventory`` is omitted, this returns an empty tuple (fail closed) —
    use ``extract_structural_approval_epochs`` for count-based candidates.
    """

    if inventory is None:
        return ()
    by_seq = {int(e.event_seq): e for e in events}
    epochs: list[AuthoritativeApprovalEpoch] = []
    for event in events:
        if event.op != OP_BULK_LABEL_APPROVAL:
            continue
        try:
            epoch = _epoch_from_marker_event(event)
            if require_complete_group:
                _assert_approval_group_complete(epoch, by_seq)
            assert_approval_group_semantics(
                epoch,
                by_seq,
                inventory=inventory,
                draft_pins=draft_pins,
                cursor_event_seq=cursor_event_seq,
                superseded_event_seqs=superseded_event_seqs,
            )
        except BulkDecisionError:
            continue
        epochs.append(epoch)
    return tuple(epochs)


def _assert_approval_group_complete(
    epoch: AuthoritativeApprovalEpoch,
    by_seq: Mapping[int, CorrectionEvent],
) -> None:
    """Structural completeness only (counts / undo-group / marker-last)."""

    group: list[CorrectionEvent] = []
    for seq in range(int(epoch.first_event_seq), int(epoch.last_event_seq) + 1):
        event = by_seq.get(seq)
        if event is None:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} missing event_seq={seq}."
            )
        if event.undo_group_id != epoch.undo_group_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} has mixed undo groups."
            )
        group.append(event)
    if not group or group[-1].op != OP_BULK_LABEL_APPROVAL:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} does not end with approval marker."
        )
    removals = [e for e in group[:-1] if e.op == OP_SET_EXCLUSIVE_LABEL]
    accepts = [
        e
        for e in group[:-1]
        if e.op == OP_SET_BOUT_REVIEW_STATUS and e.status == STATUS_ACCEPTED
    ]
    if len(removals) != len(epoch.rejected_task_ids):
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} removal count does not match "
            "rejected task intent."
        )
    if len(accepts) != len(epoch.retained_task_ids):
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} acceptance count does not match "
            "retained task intent."
        )
    unexpected = [
        e
        for e in group[:-1]
        if e.op not in (OP_SET_EXCLUSIVE_LABEL, OP_SET_BOUT_REVIEW_STATUS)
    ]
    if unexpected:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} contains unexpected ops in group."
        )


def assert_approval_group_semantics(
    epoch: AuthoritativeApprovalEpoch,
    by_seq: Mapping[int, CorrectionEvent],
    *,
    inventory: BulkTaskInventory,
    draft_pins: BulkDecisionPins | None = None,
    cursor_event_seq: int | None = None,
    superseded_event_seqs: Collection[int] | None = None,
) -> None:
    """Semantic authority binding for one structurally complete approval group."""

    rejected = tuple(str(x) for x in epoch.rejected_task_ids)
    retained = tuple(str(x) for x in epoch.retained_task_ids)
    overlap = set(rejected) & set(retained)
    if overlap:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} has retained/rejected overlap: "
            f"{sorted(overlap)!r}."
        )

    label_tasks = inventory.by_label(epoch.behavior_name)
    label_ids = [t.task_id.encode() for t in label_tasks]
    if len(label_ids) != len(set(label_ids)):
        raise BulkDecisionError(
            f"Inventory for {epoch.behavior_name!r} has duplicate task identities."
        )
    label_id_set = set(label_ids)
    declared = set(rejected) | set(retained)
    if declared != label_id_set:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} task intent does not equal the "
            f"complete immutable inventory for {epoch.behavior_name!r}."
        )
    for task in label_tasks:
        if task.package_run_id != inventory.package_run_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} inventory task is not bound "
                "to the pinned source package."
            )

    if draft_pins is not None:
        if epoch.parent_package_run_id != draft_pins.parent_package_run_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} parent_package_run_id does "
                "not match draft pins."
            )
        if epoch.review_run_id != draft_pins.review_run_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} review_run_id does not "
                "match draft pins."
            )

    if cursor_event_seq is not None and not is_epoch_active_in_cursor(
        epoch,
        cursor_event_seq=cursor_event_seq,
        superseded_event_seqs=superseded_event_seqs,
    ):
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} is outside the active committed "
            "journal cursor."
        )

    group = [
        by_seq[seq]
        for seq in range(int(epoch.first_event_seq), int(epoch.last_event_seq) + 1)
    ]
    marker = group[-1]
    marker_payload = _parse_event_payload(marker)
    residual = marker_payload.get("residual_representation")
    if not isinstance(residual, dict):
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} missing residual_representation."
        )
    for key, expected in BULK_APPROVAL_RESIDUAL_REPRESENTATION.items():
        if residual.get(key) != expected:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} residual_representation "
                f"mismatch for {key!r}."
            )
    if str(marker_payload.get("inventory_package_run_id") or "") != str(
        inventory.package_run_id
    ):
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} inventory_package_run_id does "
            "not match the provided inventory."
        )

    task_by_id = {t.task_id.encode(): t for t in label_tasks}
    removals = [e for e in group[:-1] if e.op == OP_SET_EXCLUSIVE_LABEL]
    accepts = [
        e
        for e in group[:-1]
        if e.op == OP_SET_BOUT_REVIEW_STATUS and e.status == STATUS_ACCEPTED
    ]
    _bind_rejected_removal_events(epoch, removals, rejected, task_by_id)
    _bind_retained_acceptance_events(epoch, accepts, retained, task_by_id)


def _bind_rejected_removal_events(
    epoch: AuthoritativeApprovalEpoch,
    removals: Sequence[CorrectionEvent],
    rejected_ids: Sequence[str],
    task_by_id: Mapping[str, BulkTask],
) -> None:
    seen: set[str] = set()
    by_task: dict[str, CorrectionEvent] = {}
    for event in removals:
        payload = _parse_event_payload(event)
        task_id = str(payload.get("bulk_task_id") or "")
        if not task_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal event_seq="
                f"{event.event_seq} missing bulk_task_id binding."
            )
        if task_id in seen:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} has duplicated removal "
                f"binding for task_id={task_id!r}."
            )
        seen.add(task_id)
        by_task[task_id] = event
    missing = [tid for tid in rejected_ids if tid not in by_task]
    if missing:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} missing removal events for "
            f"rejected tasks {missing!r}."
        )
    extra = sorted(set(by_task) - set(rejected_ids))
    if extra:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} has removal events for "
            f"undeclared tasks {extra!r}."
        )
    for task_id in rejected_ids:
        event = by_task[task_id]
        task = task_by_id[task_id]
        payload = _parse_event_payload(event)
        if str(event.label) != LABEL_UNDEFINED_VALUE:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal for {task_id!r} "
                "does not set undefined."
            )
        if payload.get("undefined_reason") != UNDEFINED_REASON_MANUALLY_REMOVED:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal for {task_id!r} "
                "has wrong undefined_reason."
            )
        if str(payload.get("expected_label") or "") != task.behavior_name:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal for {task_id!r} "
                "has wrong expected_label."
            )
        if str(payload.get("expected_label") or "") != epoch.behavior_name:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal for {task_id!r} "
                "behavior does not match marker."
            )
        residual = payload.get("residual_representation")
        if isinstance(residual, dict):
            for key, expected in BULK_APPROVAL_RESIDUAL_REPRESENTATION.items():
                if residual.get(key) != expected:
                    raise BulkDecisionError(
                        f"Approval epoch {epoch.epoch_id!r} removal residual "
                        f"mismatch for {key!r}."
                    )
        if event.focal_id is None or int(event.focal_id) != int(task.focal_id):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal focal mismatch."
            )
        if event.partner_id is None or int(event.partner_id) != int(task.partner_id):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal partner mismatch."
            )
        if event.start_sample_idx is None or int(event.start_sample_idx) != int(
            task.start_sample_idx
        ):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal start mismatch."
            )
        if event.end_sample_idx is None or int(event.end_sample_idx) != int(
            task.end_sample_idx
        ):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal end mismatch."
            )
        if event.undo_group_id != epoch.undo_group_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal undo_group mismatch."
            )


def _bind_retained_acceptance_events(
    epoch: AuthoritativeApprovalEpoch,
    accepts: Sequence[CorrectionEvent],
    retained_ids: Sequence[str],
    task_by_id: Mapping[str, BulkTask],
) -> None:
    seen: set[str] = set()
    by_task: dict[str, CorrectionEvent] = {}
    for event in accepts:
        payload = _parse_event_payload(event)
        task_id = str(payload.get("bulk_task_id") or "")
        if not task_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance event_seq="
                f"{event.event_seq} missing bulk_task_id binding."
            )
        if task_id in seen:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} has duplicated acceptance "
                f"binding for task_id={task_id!r}."
            )
        seen.add(task_id)
        by_task[task_id] = event
    missing = [tid for tid in retained_ids if tid not in by_task]
    if missing:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} missing acceptance events for "
            f"retained tasks {missing!r}."
        )
    extra = sorted(set(by_task) - set(retained_ids))
    if extra:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} has acceptance events for "
            f"undeclared tasks {extra!r}."
        )
    for task_id in retained_ids:
        event = by_task[task_id]
        task = task_by_id[task_id]
        payload = _parse_event_payload(event)
        if event.status != STATUS_ACCEPTED:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} retained event is not accepted."
            )
        if str(payload.get("behavior_name") or "") not in (
            "",
            task.behavior_name,
            epoch.behavior_name,
        ):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance behavior mismatch."
            )
        if str(payload.get("expected_label") or task.behavior_name) != task.behavior_name:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance expected_label mismatch."
            )
        for key, expected in (
            ("focal_id", int(task.focal_id)),
            ("partner_id", int(task.partner_id)),
            ("start_sample_idx", int(task.start_sample_idx)),
            ("end_sample_idx", int(task.end_sample_idx)),
        ):
            if key in payload and int(payload[key]) != expected:
                raise BulkDecisionError(
                    f"Approval epoch {epoch.epoch_id!r} acceptance {key} mismatch."
                )
        target = str(event.target_bout_id or "")
        allowed_targets = {
            str(task.source_s8_bout_id or ""),
            str(task.package_bout_id or ""),
        }
        allowed_targets.discard("")
        if target not in allowed_targets:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance targets unrelated "
                f"bout_id={target!r} for task {task_id!r}."
            )
        if event.undo_group_id != epoch.undo_group_id:
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance undo_group mismatch."
            )


def _parse_event_payload(event: CorrectionEvent) -> dict[str, Any]:
    if not event.payload_json:
        return {}
    try:
        raw = json.loads(event.payload_json)
    except json.JSONDecodeError as exc:
        raise BulkDecisionError(
            f"Event payload_json is not JSON at event_seq={event.event_seq}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise BulkDecisionError(
            f"Event payload_json must be an object at event_seq={event.event_seq}."
        )
    return raw


def _epoch_from_marker_event(event: CorrectionEvent) -> AuthoritativeApprovalEpoch:
    if not event.payload_json:
        raise BulkDecisionError("Approval marker event missing payload_json.")
    try:
        raw = json.loads(event.payload_json)
    except json.JSONDecodeError as exc:
        raise BulkDecisionError(f"Approval marker payload is not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise BulkDecisionError("Approval marker payload must be a JSON object.")
    schema = raw.get("schema_version")
    if schema not in (
        BULK_APPROVAL_MARKER_SCHEMA_VERSION,
        PROPOSED_BULK_APPROVAL_MARKER_SCHEMA_VERSION,
    ):
        raise BulkDecisionError(
            f"Unsupported approval marker schema_version={schema!r}."
        )
    try:
        first_seq = int(raw["first_event_seq"])
        last_seq = int(raw["last_event_seq"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BulkDecisionError(
            "Approval marker missing or invalid event-seq range."
        ) from exc
    if int(event.event_seq) != last_seq:
        raise BulkDecisionError(
            "Approval marker event_seq does not match last_event_seq."
        )
    rejected = tuple(str(x) for x in (raw.get("rejected_task_ids") or ()))
    retained = tuple(str(x) for x in (raw.get("retained_task_ids") or ()))
    undo_group_id = str(raw.get("undo_group_id") or event.undo_group_id or "")
    epoch = AuthoritativeApprovalEpoch(
        epoch_id=str(raw.get("epoch_id") or ""),
        behavior_name=str(raw.get("behavior_name") or ""),
        undo_group_id=undo_group_id,
        marker_event_seq=int(event.event_seq),
        first_event_seq=first_seq,
        last_event_seq=last_seq,
        rejected_task_ids=rejected,
        retained_task_ids=retained,
        parent_package_run_id=str(raw.get("parent_package_run_id") or ""),
        review_run_id=str(raw.get("review_run_id") or ""),
    )
    _validate_epoch_shape(epoch)
    residual = raw.get("residual_representation")
    if not isinstance(residual, dict) or not residual:
        raise BulkDecisionError(
            "Approval marker missing residual_representation; refusing authority."
        )
    return epoch


def is_epoch_active_in_cursor(
    epoch: AuthoritativeApprovalEpoch,
    *,
    cursor_event_seq: int,
    superseded_event_seqs: Collection[int] | None = None,
) -> bool:
    """True when the epoch marker and range are fully within the active cursor."""

    superseded = {int(x) for x in (superseded_event_seqs or ())}
    if int(epoch.marker_event_seq) in superseded:
        return False
    if int(epoch.last_event_seq) > int(cursor_event_seq):
        return False
    if int(epoch.first_event_seq) < 1:
        return False
    for seq in range(int(epoch.first_event_seq), int(epoch.last_event_seq) + 1):
        if seq in superseded:
            return False
    return True


def derive_scientific_approval(
    *,
    behavior_name: str,
    authoritative_epochs: Sequence[AuthoritativeApprovalEpoch],
    cursor_event_seq: int,
    superseded_event_seqs: Collection[int] | None = None,
) -> AuthoritativeApprovalEpoch | None:
    """Return the active authoritative epoch for a label, or None.

    Sidecar state is intentionally ignored. Missing/incompatible epoch inputs
    fail closed (no speculative reconstruction).
    """

    label = str(behavior_name)
    active: list[AuthoritativeApprovalEpoch] = []
    for epoch in authoritative_epochs:
        if epoch.behavior_name != label:
            continue
        _validate_epoch_shape(epoch)
        if is_epoch_active_in_cursor(
            epoch,
            cursor_event_seq=cursor_event_seq,
            superseded_event_seqs=superseded_event_seqs,
        ):
            active.append(epoch)
    if not active:
        return None
    # Deterministic: highest marker_event_seq wins when multiple are active.
    active.sort(key=lambda e: (int(e.marker_event_seq), e.epoch_id))
    return active[-1]


def scientific_approval_from_sidecar_alone(
    store: BulkDecisionStore,
    behavior_name: str,
) -> bool:
    """Always False — sidecar cache cannot establish scientific Approved."""

    _ = store, behavior_name
    return False


def build_label_approval_views(
    *,
    store: BulkDecisionStore,
    authoritative_epochs: Sequence[AuthoritativeApprovalEpoch],
    cursor_event_seq: int,
    superseded_event_seqs: Collection[int] | None = None,
) -> dict[str, LabelApprovalView]:
    """Combine authoritative approval with current pending staging (fail closed)."""

    behaviors = set(store.inventory.available_labels) | set(store.label_states())
    for epoch in authoritative_epochs:
        _validate_epoch_shape(epoch)
        behaviors.add(epoch.behavior_name)

    views: dict[str, LabelApprovalView] = {}
    for behavior in sorted(behaviors):
        active = derive_scientific_approval(
            behavior_name=behavior,
            authoritative_epochs=authoritative_epochs,
            cursor_event_seq=cursor_event_seq,
            superseded_event_seqs=superseded_event_seqs,
        )
        state = store.label_state(behavior)
        staging_mode = (
            state.staging_mode if state is not None else BULK_STAGING_MODE_INITIAL
        )
        relative = (
            state.relative_to_approval_epoch_id if state is not None else None
        )
        pending = store.marked_task_ids(behavior)
        if staging_mode == BULK_STAGING_MODE_REOPENED:
            cache = BULK_APPROVAL_STATE_REOPENED
        elif active is not None:
            cache = BULK_APPROVAL_STATE_APPROVED
        elif pending:
            cache = BULK_APPROVAL_STATE_PENDING
        else:
            cache = BULK_APPROVAL_STATE_UNREVIEWED
        views[behavior] = LabelApprovalView(
            behavior_name=behavior,
            # Journal-derived only: reopen is sidecar staging and does not
            # clear an active prior scientific approval epoch.
            scientifically_approved=active is not None,
            active_epoch=active,
            staging_mode=staging_mode,
            relative_to_approval_epoch_id=relative,
            approval_state_cache=cache,
            pending_rejected_task_ids=pending,
        )
    return views


def _validate_epoch_shape(epoch: AuthoritativeApprovalEpoch) -> None:
    if not epoch.epoch_id or not str(epoch.epoch_id).strip():
        raise BulkDecisionError("Approval epoch_id is required.")
    if not epoch.behavior_name or not str(epoch.behavior_name).strip():
        raise BulkDecisionError("Approval epoch behavior_name is required.")
    if not epoch.undo_group_id or not str(epoch.undo_group_id).strip():
        raise BulkDecisionError("Approval epoch undo_group_id is required.")
    if int(epoch.last_event_seq) < int(epoch.first_event_seq):
        raise BulkDecisionError("Approval epoch event-seq range is invalid.")
    if int(epoch.marker_event_seq) < int(epoch.first_event_seq) or int(
        epoch.marker_event_seq
    ) > int(epoch.last_event_seq):
        raise BulkDecisionError(
            "Approval marker_event_seq is outside the epoch event-seq range."
        )
    overlap = set(epoch.rejected_task_ids) & set(epoch.retained_task_ids)
    if overlap:
        raise BulkDecisionError(
            f"Approval epoch has ambiguous task intent overlap: {sorted(overlap)!r}."
        )


def _read_sidecar_json(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BulkDecisionError(f"Unable to read decision sidecar: {exc}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BulkDecisionError(
            f"Malformed bulk_review_decisions.json: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise BulkDecisionError("bulk_review_decisions.json must be a JSON object.")
    return raw


def _parse_and_validate_sidecar(
    raw: Mapping[str, Any],
    *,
    expected_pins: BulkDecisionPins,
    inventory: BulkTaskInventory,
) -> dict[str, LabelDecisionState]:
    schema = raw.get("schema_version")
    if schema != BULK_DECISIONS_SCHEMA_VERSION:
        raise BulkDecisionError(
            f"Unsupported bulk decisions schema_version={schema!r}; "
            f"expected {BULK_DECISIONS_SCHEMA_VERSION!r}."
        )

    review_run_id = str(raw.get("review_run_id") or "")
    parent_package_run_id = str(raw.get("parent_package_run_id") or "")
    if review_run_id != expected_pins.review_run_id:
        raise BulkDecisionError(
            "Decision sidecar review_run_id mismatch "
            f"({review_run_id!r} vs {expected_pins.review_run_id!r})."
        )
    if parent_package_run_id != expected_pins.parent_package_run_id:
        raise BulkDecisionError(
            "Decision sidecar parent_package_run_id mismatch "
            f"({parent_package_run_id!r} vs {expected_pins.parent_package_run_id!r})."
        )

    live_manifest = str(raw.get("parent_package_manifest_sha256") or "")
    if live_manifest != expected_pins.parent_package_manifest_sha256:
        raise BulkDecisionError(
            "Decision sidecar parent_package_manifest_sha256 pin mismatch."
        )
    _check_optional_pin(
        raw.get("parent_sync_index_sha256"),
        expected_pins.parent_sync_index_sha256,
        field="parent_sync_index_sha256",
    )
    _check_optional_pin(
        raw.get("parent_behavior_bouts_sha256"),
        expected_pins.parent_behavior_bouts_sha256,
        field="parent_behavior_bouts_sha256",
    )

    labels_raw = raw.get("labels", {})
    if labels_raw is None:
        labels_raw = {}
    if not isinstance(labels_raw, Mapping):
        raise BulkDecisionError("Decision sidecar 'labels' must be an object.")

    task_index = {t.task_id.encode(): t for t in inventory.tasks}
    seen_task_ids: set[str] = set()
    labels: dict[str, LabelDecisionState] = {}
    for name, entry in labels_raw.items():
        behavior = str(name)
        if not isinstance(entry, Mapping):
            raise BulkDecisionError(
                f"Decision sidecar label entry for {behavior!r} must be an object."
            )
        entry_behavior = str(entry.get("behavior_name") or behavior)
        if entry_behavior != behavior:
            raise BulkDecisionError(
                f"Decision sidecar label key {behavior!r} does not match "
                f"behavior_name={entry_behavior!r}."
            )
        staging_mode = str(entry.get("staging_mode") or BULK_STAGING_MODE_INITIAL)
        if staging_mode not in BULK_STAGING_MODES:
            raise BulkDecisionError(
                f"Unsupported staging_mode={staging_mode!r} for label {behavior!r}."
            )
        cache = str(
            entry.get("approval_state_cache") or BULK_APPROVAL_STATE_UNREVIEWED
        )
        if cache not in BULK_APPROVAL_STATE_CACHE_VALUES:
            raise BulkDecisionError(
                f"Unsupported approval_state_cache={cache!r} for label {behavior!r}."
            )
        rejected_raw = entry.get("rejected_task_ids", [])
        if rejected_raw is None:
            rejected_raw = []
        if not isinstance(rejected_raw, list):
            raise BulkDecisionError(
                f"rejected_task_ids for {behavior!r} must be a list."
            )
        rejected: set[str] = set()
        for item in rejected_raw:
            task_id = str(item)
            if task_id in rejected:
                raise BulkDecisionError(
                    f"Duplicate rejected task_id={task_id!r} under label {behavior!r}."
                )
            if task_id in seen_task_ids:
                raise BulkDecisionError(
                    f"Ambiguous rejected task_id={task_id!r} appears under multiple labels."
                )
            task = task_index.get(task_id)
            if task is None:
                raise BulkDecisionError(
                    f"Unknown bulk task_id={task_id!r} in decision sidecar."
                )
            if task.behavior_name != behavior:
                raise BulkDecisionError(
                    f"Task {task_id!r} belongs to behavior {task.behavior_name!r}, "
                    f"not {behavior!r}."
                )
            rejected.add(task_id)
            seen_task_ids.add(task_id)
        relative = entry.get("relative_to_approval_epoch_id")
        relative_id = None if relative is None else str(relative)
        if relative_id == "":
            relative_id = None
        if staging_mode == BULK_STAGING_MODE_REOPENED and relative_id is None:
            raise BulkDecisionError(
                f"Reopened staging for {behavior!r} requires "
                "relative_to_approval_epoch_id."
            )
        labels[behavior] = LabelDecisionState(
            behavior_name=behavior,
            rejected_task_ids=rejected,
            staging_mode=staging_mode,
            relative_to_approval_epoch_id=relative_id,
            approval_state_cache=cache,
            updated_at_utc=(
                None
                if entry.get("updated_at_utc") is None
                else str(entry.get("updated_at_utc"))
            ),
        )
    return labels


def _check_optional_pin(raw_value: Any, expected: str | None, *, field: str) -> None:
    if expected is None:
        if raw_value not in (None, ""):
            # Sidecar recorded a pin the draft does not have — treat as mismatch.
            raise BulkDecisionError(f"Decision sidecar {field} pin mismatch.")
        return
    live = None if raw_value is None else str(raw_value)
    if live in ("",):
        live = None
    if live != expected:
        raise BulkDecisionError(f"Decision sidecar {field} pin mismatch.")

