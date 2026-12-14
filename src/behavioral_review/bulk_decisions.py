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
    BULK_APPROVAL_KIND_FIRST,
    BULK_APPROVAL_KIND_REAPPROVAL,
    BULK_APPROVAL_KINDS,
    BULK_APPROVAL_MARKER_SCHEMA_VERSION,
    BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2,
    BULK_APPROVAL_MARKER_SCHEMA_VERSIONS,
    BULK_APPROVAL_RESIDUAL_REPRESENTATION,
    BULK_APPROVAL_STATE_APPROVED,
    BULK_APPROVAL_STATE_CACHE_VALUES,
    BULK_APPROVAL_STATE_PENDING,
    BULK_APPROVAL_STATE_REOPENED,
    BULK_APPROVAL_STATE_UNREVIEWED,
    BULK_DECISIONS_SCHEMA_VERSION,
    BULK_RESTORATION_REPRESENTATION,
    BULK_REVIEW_DECISIONS_FILENAME,
    BULK_STAGING_MODE_INITIAL,
    BULK_STAGING_MODE_REOPENED,
    BULK_STAGING_MODES,
    LABEL_UNDEFINED_VALUE,
    OP_BULK_LABEL_APPROVAL,
    OP_SET_BOUT_REVIEW_STATUS,
    OP_SET_EXCLUSIVE_LABEL,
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
    approval_kind: str = BULK_APPROVAL_KIND_FIRST
    prior_epoch_id: str | None = None
    newly_removed_task_ids: tuple[str, ...] = ()
    restored_task_ids: tuple[str, ...] = ()
    unchanged_rejected_task_ids: tuple[str, ...] = ()
    unchanged_retained_task_ids: tuple[str, ...] = ()
    newly_accepted_task_ids: tuple[str, ...] = ()
    schema_version: str = BULK_APPROVAL_MARKER_SCHEMA_VERSION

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
            "approval_kind": self.approval_kind,
            "prior_epoch_id": self.prior_epoch_id,
            "newly_removed_task_ids": list(self.newly_removed_task_ids),
            "restored_task_ids": list(self.restored_task_ids),
            "unchanged_rejected_task_ids": list(self.unchanged_rejected_task_ids),
            "unchanged_retained_task_ids": list(self.unchanged_retained_task_ids),
            "newly_accepted_task_ids": list(self.newly_accepted_task_ids),
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class ProposedApprovalMarkerPayload:
    """Journal marker payload for whole-label bulk approval (1C/1D)."""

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
    approval_kind: str = BULK_APPROVAL_KIND_FIRST
    prior_epoch_id: str | None = None
    newly_removed_task_ids: tuple[str, ...] = ()
    restored_task_ids: tuple[str, ...] = ()
    unchanged_rejected_task_ids: tuple[str, ...] = ()
    unchanged_retained_task_ids: tuple[str, ...] = ()
    newly_accepted_task_ids: tuple[str, ...] = ()
    restoration_representation: Mapping[str, str] = field(
        default_factory=lambda: dict(BULK_RESTORATION_REPRESENTATION)
    )
    carried_forward_evidence: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
            "approval_kind": self.approval_kind,
        }
        if self.schema_version == BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2:
            payload.update(
                {
                    "prior_epoch_id": self.prior_epoch_id,
                    "newly_removed_task_ids": list(self.newly_removed_task_ids),
                    "restored_task_ids": list(self.restored_task_ids),
                    "unchanged_rejected_task_ids": list(
                        self.unchanged_rejected_task_ids
                    ),
                    "unchanged_retained_task_ids": list(
                        self.unchanged_retained_task_ids
                    ),
                    "newly_accepted_task_ids": list(self.newly_accepted_task_ids),
                    "restoration_representation": dict(
                        self.restoration_representation
                    ),
                    "carried_forward_evidence": [
                        dict(item) for item in self.carried_forward_evidence
                    ],
                }
            )
        return payload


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
        seed_rejected_from_epoch: bool = False,
    ) -> None:
        """Sidecar-only reopen staging relative to an explicit prior approval epoch.

        Does not mutate science. Pending marks already present are preserved
        unless ``seed_rejected_from_epoch`` is requested on a fresh reopen that
        has no existing pending decisions for the label.
        Requires a complete authoritative epoch for the same behavior/draft pins.
        """

        label = str(behavior_name)
        self._validate_epoch_for_store(relative_to_epoch, behavior_name=label)
        previous = self._snapshot_label(label)
        state = self._ensure_label(label)
        already_reopened_same = (
            state.staging_mode == BULK_STAGING_MODE_REOPENED
            and state.relative_to_approval_epoch_id == relative_to_epoch.epoch_id
        )
        state.staging_mode = BULK_STAGING_MODE_REOPENED
        state.relative_to_approval_epoch_id = relative_to_epoch.epoch_id
        state.approval_state_cache = BULK_APPROVAL_STATE_REOPENED
        if (
            seed_rejected_from_epoch
            and not already_reopened_same
            and not state.rejected_task_ids
        ):
            state.rejected_task_ids = set(relative_to_epoch.rejected_task_ids)
        state.updated_at_utc = utc_now_iso()
        try:
            self._persist_durable_change()
        except Exception:
            self._restore_label(label, previous)
            raise

    def finalize_after_committed_approval(
        self,
        *,
        behavior_name: str,
        committed_epoch: AuthoritativeApprovalEpoch,
        persist: bool = True,
    ) -> None:
        """Best-effort sidecar finalize after durable scientific approval/reapproval.

        Pending rejected ids are aligned to the committed epoch intent and
        reopened staging is cleared. Journal authority remains independent.
        """

        label = str(behavior_name)
        self._validate_epoch_for_store(committed_epoch, behavior_name=label)
        previous = self._snapshot_label(label)
        state = self._ensure_label(label)
        state.rejected_task_ids = set(committed_epoch.rejected_task_ids)
        state.staging_mode = BULK_STAGING_MODE_INITIAL
        state.relative_to_approval_epoch_id = None
        state.approval_state_cache = BULK_APPROVAL_STATE_APPROVED
        state.updated_at_utc = utc_now_iso()
        try:
            if persist:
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
        Approved. A reopened relative epoch that is missing/superseded is left
        intact for explicit conflict handling (no silent retarget).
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
                # Never overwrite reopened cache with approved solely because a
                # prior journal epoch remains active.
                if state.staging_mode == BULK_STAGING_MODE_REOPENED:
                    state.approval_state_cache = BULK_APPROVAL_STATE_REOPENED
                else:
                    state.approval_state_cache = view.approval_state_cache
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
    """Construct the 1C first-approval marker payload (does not write journal)."""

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
        approval_kind=BULK_APPROVAL_KIND_FIRST,
        newly_removed_task_ids=rejected,
        newly_accepted_task_ids=retained,
    )


def build_reapproval_marker_payload(
    *,
    epoch_id: str,
    prior_epoch_id: str,
    behavior_name: str,
    review_run_id: str,
    parent_package_run_id: str,
    undo_group_id: str,
    rejected_task_ids: Sequence[str],
    retained_task_ids: Sequence[str],
    newly_removed_task_ids: Sequence[str],
    restored_task_ids: Sequence[str],
    unchanged_rejected_task_ids: Sequence[str],
    unchanged_retained_task_ids: Sequence[str],
    newly_accepted_task_ids: Sequence[str],
    carried_forward_evidence: Sequence[Mapping[str, Any]],
    first_event_seq: int,
    last_event_seq: int,
    inventory_package_run_id: str,
    residual_representation: Mapping[str, str] | None = None,
    restoration_representation: Mapping[str, str] | None = None,
) -> ProposedApprovalMarkerPayload:
    """Construct the 1D reapproval marker payload (does not write journal)."""

    rejected = tuple(str(x) for x in rejected_task_ids)
    retained = tuple(str(x) for x in retained_task_ids)
    newly_removed = tuple(str(x) for x in newly_removed_task_ids)
    restored = tuple(str(x) for x in restored_task_ids)
    unchanged_rejected = tuple(str(x) for x in unchanged_rejected_task_ids)
    unchanged_retained = tuple(str(x) for x in unchanged_retained_task_ids)
    newly_accepted = tuple(str(x) for x in newly_accepted_task_ids)
    overlap = set(rejected) & set(retained)
    if overlap:
        raise BulkDecisionError(
            f"Reapproval marker payload has ambiguous task overlap: "
            f"{sorted(overlap)!r}."
        )
    if not epoch_id or not str(epoch_id).strip():
        raise BulkDecisionError("Reapproval marker epoch_id is required.")
    if not prior_epoch_id or not str(prior_epoch_id).strip():
        raise BulkDecisionError("Reapproval marker prior_epoch_id is required.")
    if int(last_event_seq) < int(first_event_seq):
        raise BulkDecisionError("Reapproval marker event-seq range is invalid.")
    if set(newly_removed) | set(unchanged_rejected) != set(rejected):
        raise BulkDecisionError(
            "Reapproval marker rejected partition does not equal "
            "newly_removed ∪ unchanged_rejected."
        )
    if set(restored) | set(unchanged_retained) != set(retained):
        raise BulkDecisionError(
            "Reapproval marker retained partition does not equal "
            "restored ∪ unchanged_retained."
        )
    residual = dict(
        residual_representation
        if residual_representation is not None
        else BULK_APPROVAL_RESIDUAL_REPRESENTATION
    )
    restoration = dict(
        restoration_representation
        if restoration_representation is not None
        else BULK_RESTORATION_REPRESENTATION
    )
    return ProposedApprovalMarkerPayload(
        schema_version=BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2,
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
        approval_kind=BULK_APPROVAL_KIND_REAPPROVAL,
        prior_epoch_id=str(prior_epoch_id),
        newly_removed_task_ids=newly_removed,
        restored_task_ids=restored,
        unchanged_rejected_task_ids=unchanged_rejected,
        unchanged_retained_task_ids=unchanged_retained,
        newly_accepted_task_ids=newly_accepted,
        restoration_representation=restoration,
        carried_forward_evidence=tuple(dict(item) for item in carried_forward_evidence),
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

    Validation is chronological: each approval group is checked against the
    journal prefix ending at that group. Reapproval markers must cite the
    latest already-validated applicable predecessor for their label. Later
    markers cannot repair an invalid predecessor chain. Historical groups are
    not judged against future journal events; the caller-supplied cursor only
    filters which validated epochs remain currently active.
    """

    if inventory is None:
        return ()
    by_seq = {int(e.event_seq): e for e in events}
    markers = sorted(
        (e for e in events if e.op == OP_BULK_LABEL_APPROVAL),
        key=lambda e: int(e.event_seq),
    )
    validated_by_id: dict[str, AuthoritativeApprovalEpoch] = {}
    latest_validated_by_label: dict[str, AuthoritativeApprovalEpoch] = {}
    active_epochs: list[AuthoritativeApprovalEpoch] = []
    for event in markers:
        try:
            epoch = _epoch_from_marker_event(event)
            if require_complete_group:
                _assert_approval_group_complete(epoch, by_seq)
            # Historical authority uses only the prefix ending at this group.
            historical_cursor = int(epoch.last_event_seq)
            prior_epoch = None
            if epoch.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL:
                prior_epoch = _resolve_validated_predecessor_epoch(
                    epoch,
                    validated_by_id=validated_by_id,
                    latest_validated_by_label=latest_validated_by_label,
                )
            assert_approval_group_semantics(
                epoch,
                by_seq,
                inventory=inventory,
                draft_pins=draft_pins,
                cursor_event_seq=historical_cursor,
                superseded_event_seqs=(),
                prior_epoch=prior_epoch,
                require_resolved_predecessor=True,
            )
        except BulkDecisionError:
            # Do not record invalid epochs as predecessor candidates.
            continue
        validated_by_id[epoch.epoch_id] = epoch
        latest_validated_by_label[epoch.behavior_name] = epoch
        if cursor_event_seq is None or is_epoch_active_in_cursor(
            epoch,
            cursor_event_seq=cursor_event_seq,
            superseded_event_seqs=superseded_event_seqs,
        ):
            active_epochs.append(epoch)
    return tuple(active_epochs)


def assert_candidate_approval_events_authoritative(
    *,
    active_events: Sequence[CorrectionEvent],
    candidate_events: Sequence[CorrectionEvent],
    inventory: BulkTaskInventory,
    draft_pins: BulkDecisionPins | None,
    expected_epoch_id: str,
) -> AuthoritativeApprovalEpoch:
    """Validate a prepared approval/reapproval group before scientific commit.

    Combines the active journal prefix with candidate events and runs the same
    semantic authority contract used by ``extract_authoritative_approval_epochs``.
    Raises ``BulkDecisionError`` when the candidate marker is malformed or not
    authoritative — callers must fail closed without appending to the journal.
    """

    if not candidate_events:
        raise BulkDecisionError("Candidate approval group is empty.")
    markers = [e for e in candidate_events if e.op == OP_BULK_LABEL_APPROVAL]
    if len(markers) != 1:
        raise BulkDecisionError(
            "Candidate approval group must contain exactly one approval marker."
        )
    marker = markers[-1]
    if int(marker.event_seq) != int(candidate_events[-1].event_seq):
        raise BulkDecisionError(
            "Candidate approval group must end with the approval marker."
        )
    combined = [*active_events, *candidate_events]
    by_seq = {int(e.event_seq): e for e in combined}
    epoch = _epoch_from_marker_event(marker)
    if epoch.epoch_id != str(expected_epoch_id):
        raise BulkDecisionError(
            f"Candidate approval epoch_id={epoch.epoch_id!r} does not match "
            f"expected {expected_epoch_id!r}."
        )
    _assert_approval_group_complete(epoch, by_seq)
    prior_epoch = None
    if epoch.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL:
        prefix_events = [
            e for e in combined if int(e.event_seq) < int(epoch.first_event_seq)
        ]
        prefix_cursor = int(epoch.first_event_seq) - 1
        prefix_epochs = extract_authoritative_approval_epochs(
            prefix_events,
            inventory=inventory,
            draft_pins=draft_pins,
            cursor_event_seq=prefix_cursor if prefix_cursor >= 0 else 0,
            superseded_event_seqs=(),
        )
        validated_by_id = {e.epoch_id: e for e in prefix_epochs}
        latest_validated_by_label: dict[str, AuthoritativeApprovalEpoch] = {}
        for prior in prefix_epochs:
            latest_validated_by_label[prior.behavior_name] = prior
        prior_epoch = _resolve_validated_predecessor_epoch(
            epoch,
            validated_by_id=validated_by_id,
            latest_validated_by_label=latest_validated_by_label,
        )
    assert_approval_group_semantics(
        epoch,
        by_seq,
        inventory=inventory,
        draft_pins=draft_pins,
        cursor_event_seq=int(epoch.last_event_seq),
        superseded_event_seqs=(),
        prior_epoch=prior_epoch,
        require_resolved_predecessor=True,
    )
    return epoch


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
    exclusive_writes = [e for e in group[:-1] if e.op == OP_SET_EXCLUSIVE_LABEL]
    accepts = [
        e
        for e in group[:-1]
        if e.op == OP_SET_BOUT_REVIEW_STATUS and e.status == STATUS_ACCEPTED
    ]
    unexpected = [
        e
        for e in group[:-1]
        if e.op not in (OP_SET_EXCLUSIVE_LABEL, OP_SET_BOUT_REVIEW_STATUS)
    ]
    if unexpected:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} contains unexpected ops in group."
        )
    if epoch.approval_kind == BULK_APPROVAL_KIND_FIRST:
        if len(exclusive_writes) != len(epoch.rejected_task_ids):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} removal count does not match "
                "rejected task intent."
            )
        if len(accepts) != len(epoch.retained_task_ids):
            raise BulkDecisionError(
                f"Approval epoch {epoch.epoch_id!r} acceptance count does not match "
                "retained task intent."
            )
        return
    if epoch.approval_kind != BULK_APPROVAL_KIND_REAPPROVAL:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} has unsupported approval_kind="
            f"{epoch.approval_kind!r}."
        )
    removals = [
        e
        for e in exclusive_writes
        if str(e.label) == LABEL_UNDEFINED_VALUE
        and bool(_parse_event_payload(e).get("bulk_removal"))
    ]
    restorations = [
        e
        for e in exclusive_writes
        if bool(_parse_event_payload(e).get("bulk_restoration"))
    ]
    if len(removals) != len(epoch.newly_removed_task_ids):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} newly-removed count does not "
            "match removal events."
        )
    if len(restorations) != len(epoch.restored_task_ids):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} restored count does not match "
            "restoration events."
        )
    if len(accepts) != len(epoch.newly_accepted_task_ids):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} newly-accepted count does not "
            "match acceptance events."
        )
    if len(exclusive_writes) != len(removals) + len(restorations):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} has exclusive writes that are "
            "neither bulk removals nor bulk restorations."
        )


def assert_approval_group_semantics(
    epoch: AuthoritativeApprovalEpoch,
    by_seq: Mapping[int, CorrectionEvent],
    *,
    inventory: BulkTaskInventory,
    draft_pins: BulkDecisionPins | None = None,
    cursor_event_seq: int | None = None,
    superseded_event_seqs: Collection[int] | None = None,
    prior_epoch: AuthoritativeApprovalEpoch | None = None,
    require_resolved_predecessor: bool = False,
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
    exclusive_writes = [e for e in group[:-1] if e.op == OP_SET_EXCLUSIVE_LABEL]
    accepts = [
        e
        for e in group[:-1]
        if e.op == OP_SET_BOUT_REVIEW_STATUS and e.status == STATUS_ACCEPTED
    ]
    if epoch.approval_kind == BULK_APPROVAL_KIND_FIRST:
        _bind_rejected_removal_events(epoch, exclusive_writes, rejected, task_by_id)
        _bind_retained_acceptance_events(epoch, accepts, retained, task_by_id)
        return
    if epoch.approval_kind != BULK_APPROVAL_KIND_REAPPROVAL:
        raise BulkDecisionError(
            f"Approval epoch {epoch.epoch_id!r} unsupported approval_kind="
            f"{epoch.approval_kind!r}."
        )
    if not epoch.prior_epoch_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} missing prior_epoch_id."
        )

    resolved_prior = prior_epoch
    if resolved_prior is None:
        resolved_prior = _lookup_predecessor_epoch_from_events(epoch, by_seq)
    if resolved_prior is None:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id="
            f"{epoch.prior_epoch_id!r} does not resolve to an applicable "
            "predecessor in the active journal prefix."
        )
    if require_resolved_predecessor and prior_epoch is None:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} lacks a chronologically "
            "validated predecessor authority."
        )
    _assert_predecessor_authority(epoch, resolved_prior)
    _assert_reapproval_transition_matches_prior(epoch, resolved_prior)

    newly_removed = tuple(str(x) for x in epoch.newly_removed_task_ids)
    restored = tuple(str(x) for x in epoch.restored_task_ids)
    unchanged_rejected = tuple(str(x) for x in epoch.unchanged_rejected_task_ids)
    unchanged_retained = tuple(str(x) for x in epoch.unchanged_retained_task_ids)
    newly_accepted = tuple(str(x) for x in epoch.newly_accepted_task_ids)
    if set(newly_removed) | set(unchanged_rejected) != set(rejected):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} rejected partition mismatch."
        )
    if set(restored) | set(unchanged_retained) != set(retained):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} retained partition mismatch."
        )
    if set(newly_accepted) - set(retained):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} newly_accepted not ⊆ retained."
        )
    removals = [
        e
        for e in exclusive_writes
        if str(e.label) == LABEL_UNDEFINED_VALUE
        and bool(_parse_event_payload(e).get("bulk_removal"))
    ]
    restorations = [
        e
        for e in exclusive_writes
        if bool(_parse_event_payload(e).get("bulk_restoration"))
    ]
    _bind_rejected_removal_events(epoch, removals, newly_removed, task_by_id)
    _bind_restoration_events(epoch, restorations, restored, task_by_id)
    _bind_retained_acceptance_events(epoch, accepts, newly_accepted, task_by_id)
    restoration_rep = marker_payload.get("restoration_representation")
    if not isinstance(restoration_rep, dict):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} missing "
            "restoration_representation."
        )
    for key, expected in BULK_RESTORATION_REPRESENTATION.items():
        if restoration_rep.get(key) != expected:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration_representation "
                f"mismatch for {key!r}."
            )
    carried = marker_payload.get("carried_forward_evidence")
    if not isinstance(carried, list):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} missing carried_forward_evidence."
        )
    carried_ids = {
        str(item.get("task_id"))
        for item in carried
        if isinstance(item, dict) and item.get("task_id") is not None
    }
    expected_carried = set(unchanged_rejected) | set(unchanged_retained)
    if carried_ids != expected_carried:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} carried_forward_evidence does "
            "not cover unchanged rejected/retained tasks."
        )
    _assert_carried_forward_evidence_items(
        epoch,
        carried,
        unchanged_rejected=set(unchanged_rejected),
        unchanged_retained=set(unchanged_retained),
        prior_epoch=resolved_prior,
    )


def _resolve_validated_predecessor_epoch(
    epoch: AuthoritativeApprovalEpoch,
    *,
    validated_by_id: Mapping[str, AuthoritativeApprovalEpoch],
    latest_validated_by_label: Mapping[str, AuthoritativeApprovalEpoch],
) -> AuthoritativeApprovalEpoch:
    """Resolve the chronologically validated latest applicable predecessor."""

    prior_id = str(epoch.prior_epoch_id or "").strip()
    if not prior_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} missing prior_epoch_id."
        )
    if prior_id == epoch.epoch_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} cannot cite itself as prior."
        )
    prior = validated_by_id.get(prior_id)
    if prior is None:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id={prior_id!r} "
            "is missing or was not semantically validated in the applicable "
            "active journal prefix."
        )
    latest = latest_validated_by_label.get(epoch.behavior_name)
    if latest is None or latest.epoch_id != prior.epoch_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id={prior_id!r} "
            "is not the latest validated applicable predecessor for "
            f"{epoch.behavior_name!r} at this historical journal position."
        )
    return prior


def _lookup_predecessor_epoch_from_events(
    epoch: AuthoritativeApprovalEpoch,
    by_seq: Mapping[int, CorrectionEvent],
) -> AuthoritativeApprovalEpoch | None:
    """Best-effort structural lookup of prior_epoch_id within ``by_seq``."""

    prior_id = str(epoch.prior_epoch_id or "").strip()
    if not prior_id:
        return None
    for event in by_seq.values():
        if event.op != OP_BULK_LABEL_APPROVAL:
            continue
        try:
            candidate = _epoch_from_marker_event(event)
        except BulkDecisionError:
            continue
        if candidate.epoch_id != prior_id:
            continue
        if int(candidate.last_event_seq) >= int(epoch.first_event_seq):
            continue
        return candidate
    return None


def _assert_predecessor_authority(
    epoch: AuthoritativeApprovalEpoch,
    prior: AuthoritativeApprovalEpoch,
) -> None:
    if prior.epoch_id != str(epoch.prior_epoch_id):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} resolved predecessor "
            f"{prior.epoch_id!r} does not match prior_epoch_id="
            f"{epoch.prior_epoch_id!r}."
        )
    if prior.epoch_id == epoch.epoch_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} cannot cite itself as prior."
        )
    if prior.behavior_name != epoch.behavior_name:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id="
            f"{prior.epoch_id!r} belongs to another behavior label "
            f"({prior.behavior_name!r})."
        )
    if prior.review_run_id != epoch.review_run_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id="
            f"{prior.epoch_id!r} belongs to another review run."
        )
    if prior.parent_package_run_id != epoch.parent_package_run_id:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id="
            f"{prior.epoch_id!r} belongs to another pinned source package."
        )
    if int(prior.last_event_seq) >= int(epoch.first_event_seq):
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} prior_epoch_id="
            f"{prior.epoch_id!r} does not precede the current reapproval group."
        )


def _assert_reapproval_transition_matches_prior(
    epoch: AuthoritativeApprovalEpoch,
    prior: AuthoritativeApprovalEpoch,
) -> None:
    """Derive expected transition sets from the validated predecessor intent."""

    prior_rejected = {str(x) for x in prior.rejected_task_ids}
    prior_retained = {str(x) for x in prior.retained_task_ids}
    new_rejected = {str(x) for x in epoch.rejected_task_ids}
    new_retained = {str(x) for x in epoch.retained_task_ids}
    expected_newly_removed = new_rejected - prior_rejected
    expected_restored = prior_rejected - new_rejected
    expected_carried_rejected = prior_rejected & new_rejected
    expected_carried_retained = prior_retained & new_retained
    if {str(x) for x in epoch.newly_removed_task_ids} != expected_newly_removed:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} newly_removed_task_ids do not "
            "match the transition from the validated predecessor intent."
        )
    if {str(x) for x in epoch.restored_task_ids} != expected_restored:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} restored_task_ids do not "
            "match the transition from the validated predecessor intent."
        )
    if {str(x) for x in epoch.unchanged_rejected_task_ids} != expected_carried_rejected:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} unchanged_rejected_task_ids do "
            "not match the carried rejected intersection with the predecessor."
        )
    if {str(x) for x in epoch.unchanged_retained_task_ids} != expected_carried_retained:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} unchanged_retained_task_ids do "
            "not match the carried retained intersection with the predecessor."
        )


def _assert_carried_forward_evidence_items(
    epoch: AuthoritativeApprovalEpoch,
    carried: Sequence[Any],
    *,
    unchanged_rejected: set[str],
    unchanged_retained: set[str],
    prior_epoch: AuthoritativeApprovalEpoch,
) -> None:
    allowed_rejected_kinds = {
        "carried_forward_bulk_removal",
        "satisfied_removal_intent_preserved",
    }
    allowed_retained_kinds = {
        "unchanged_classification_valid",
        "prior_acceptance_still_valid",
    }
    seen: set[str] = set()
    for item in carried:
        if not isinstance(item, dict):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} has malformed "
                "carried_forward_evidence item."
            )
        task_id = str(item.get("task_id") or "")
        if not task_id or task_id in seen:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} has missing/duplicated "
                "carried_forward_evidence task identity."
            )
        seen.add(task_id)
        kind = str(item.get("evidence_kind") or "")
        decision = str(item.get("decision") or "")
        prior_id = str(item.get("prior_epoch_id") or "")
        if prior_id and prior_id != prior_epoch.epoch_id:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} carried_forward_evidence "
                f"for {task_id!r} cites unexpected prior_epoch_id={prior_id!r}."
            )
        if task_id in unchanged_rejected:
            if decision not in ("", "rejected"):
                raise BulkDecisionError(
                    f"Reapproval epoch {epoch.epoch_id!r} carried evidence for "
                    f"rejected task {task_id!r} has decision={decision!r}."
                )
            if kind not in allowed_rejected_kinds:
                raise BulkDecisionError(
                    f"Reapproval epoch {epoch.epoch_id!r} carried evidence for "
                    f"rejected task {task_id!r} has unsupported "
                    f"evidence_kind={kind!r}."
                )
            if kind == "carried_forward_bulk_removal":
                if item.get("bulk_restoration_ownership_established") is False:
                    raise BulkDecisionError(
                        f"Reapproval epoch {epoch.epoch_id!r} claims bulk "
                        f"removal ownership for {task_id!r} while reporting it "
                        "as not established."
                    )
            elif (
                kind == "satisfied_removal_intent_preserved"
                and item.get("bulk_restoration_ownership_established") is True
            ):
                raise BulkDecisionError(
                    f"Reapproval epoch {epoch.epoch_id!r} preserves "
                    f"satisfied removal for {task_id!r} while falsely "
                    "claiming bulk restoration ownership."
                )
        elif task_id in unchanged_retained:
            if decision not in ("", "retained"):
                raise BulkDecisionError(
                    f"Reapproval epoch {epoch.epoch_id!r} carried evidence for "
                    f"retained task {task_id!r} has decision={decision!r}."
                )
            if kind not in allowed_retained_kinds:
                raise BulkDecisionError(
                    f"Reapproval epoch {epoch.epoch_id!r} carried evidence for "
                    f"retained task {task_id!r} has unsupported "
                    f"evidence_kind={kind!r}."
                )
        else:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} carried_forward_evidence "
                f"includes undeclared task {task_id!r}."
            )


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


def _bind_restoration_events(
    epoch: AuthoritativeApprovalEpoch,
    restorations: Sequence[CorrectionEvent],
    restored_ids: Sequence[str],
    task_by_id: Mapping[str, BulkTask],
) -> None:
    seen: set[str] = set()
    by_task: dict[str, CorrectionEvent] = {}
    for event in restorations:
        payload = _parse_event_payload(event)
        task_id = str(payload.get("bulk_task_id") or "")
        if not task_id:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration event_seq="
                f"{event.event_seq} missing bulk_task_id binding."
            )
        if task_id in seen:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} has duplicated restoration "
                f"binding for task_id={task_id!r}."
            )
        seen.add(task_id)
        by_task[task_id] = event
    missing = [tid for tid in restored_ids if tid not in by_task]
    if missing:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} missing restoration events for "
            f"tasks {missing!r}."
        )
    extra = sorted(set(by_task) - set(restored_ids))
    if extra:
        raise BulkDecisionError(
            f"Reapproval epoch {epoch.epoch_id!r} has restoration events for "
            f"undeclared tasks {extra!r}."
        )
    for task_id in restored_ids:
        event = by_task[task_id]
        task = task_by_id[task_id]
        payload = _parse_event_payload(event)
        if str(event.label) != task.behavior_name:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration for {task_id!r} "
                "does not restore the automated label."
            )
        if not bool(payload.get("bulk_restoration")):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration for {task_id!r} "
                "missing bulk_restoration flag."
            )
        if str(payload.get("expected_label") or "") != LABEL_UNDEFINED_VALUE:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration for {task_id!r} "
                "has wrong expected_label."
            )
        if (
            payload.get("expected_undefined_reason")
            != UNDEFINED_REASON_MANUALLY_REMOVED
        ):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration for {task_id!r} "
                "has wrong expected_undefined_reason."
            )
        if str(payload.get("original_automated_label") or "") != task.behavior_name:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration for {task_id!r} "
                "has wrong original_automated_label."
            )
        if event.focal_id is None or int(event.focal_id) != int(task.focal_id):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration focal mismatch."
            )
        if event.partner_id is None or int(event.partner_id) != int(task.partner_id):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration partner mismatch."
            )
        if event.start_sample_idx is None or int(event.start_sample_idx) != int(
            task.start_sample_idx
        ):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration start mismatch."
            )
        if event.end_sample_idx is None or int(event.end_sample_idx) != int(
            task.end_sample_idx
        ):
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration end mismatch."
            )
        if event.undo_group_id != epoch.undo_group_id:
            raise BulkDecisionError(
                f"Reapproval epoch {epoch.epoch_id!r} restoration undo_group mismatch."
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
    schema = str(raw.get("schema_version") or "")
    if schema not in BULK_APPROVAL_MARKER_SCHEMA_VERSIONS:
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
    approval_kind = str(raw.get("approval_kind") or BULK_APPROVAL_KIND_FIRST)
    if approval_kind not in BULK_APPROVAL_KINDS:
        raise BulkDecisionError(
            f"Unsupported approval_kind={approval_kind!r}."
        )
    prior_epoch_id = raw.get("prior_epoch_id")
    newly_removed = tuple(str(x) for x in (raw.get("newly_removed_task_ids") or ()))
    restored = tuple(str(x) for x in (raw.get("restored_task_ids") or ()))
    unchanged_rejected = tuple(
        str(x) for x in (raw.get("unchanged_rejected_task_ids") or ())
    )
    unchanged_retained = tuple(
        str(x) for x in (raw.get("unchanged_retained_task_ids") or ())
    )
    newly_accepted = tuple(str(x) for x in (raw.get("newly_accepted_task_ids") or ()))
    if schema == BULK_APPROVAL_MARKER_SCHEMA_VERSION:
        # First-approval v1: transition sets are implied by the final partition.
        approval_kind = BULK_APPROVAL_KIND_FIRST
        newly_removed = rejected
        restored = ()
        unchanged_rejected = ()
        unchanged_retained = ()
        newly_accepted = retained
        prior_epoch_id = None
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
        approval_kind=approval_kind,
        prior_epoch_id=(
            None if prior_epoch_id is None else str(prior_epoch_id) or None
        ),
        newly_removed_task_ids=newly_removed,
        restored_task_ids=restored,
        unchanged_rejected_task_ids=unchanged_rejected,
        unchanged_retained_task_ids=unchanged_retained,
        newly_accepted_task_ids=newly_accepted,
        schema_version=schema,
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
    if epoch.approval_kind not in BULK_APPROVAL_KINDS:
        raise BulkDecisionError(
            f"Approval epoch has unsupported approval_kind={epoch.approval_kind!r}."
        )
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
    if epoch.approval_kind == BULK_APPROVAL_KIND_REAPPROVAL and not epoch.prior_epoch_id:
        raise BulkDecisionError(
            "Reapproval epoch requires prior_epoch_id."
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

