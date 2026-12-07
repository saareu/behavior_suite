"""Immutable automated exclusive-bout inventory for S10 Bulk Review (Increment 1A).

Builds durable review tasks from packaged S9 exclusive bouts only. Filtering and
sorting are presentation-only and never change task identities or mutate source
tables. Contact / Side-by-side / undefined are excluded; mutually_disengaged and
engaged are included when present. No Qt dependency.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from behavioral_review.contracts import (
    BOUT_ID_KIND_PACKAGE,
    BOUT_ID_KIND_SOURCE_S8,
    BULK_TASK_INVENTORY_SCHEMA_VERSION,
    BULK_TASK_SCHEMA_VERSION,
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    LABEL_UNDEFINED_VALUE,
    InspectionError,
)

DEFAULT_BULK_SORT = "time"
_EXCLUDED_PARALLEL_CHANNELS = frozenset({CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE})
_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "bout_id",
    "channel",
    "behavior_name",
    "focal_id",
    "partner_id",
    "start_sample_idx",
    "end_sample_idx",
)


@dataclass(frozen=True, slots=True)
class BulkTaskId:
    """Durable identity for one automated exclusive bout task.

    Prefer ``source_s8_bout_id`` lineage; fall back to packaged ``bout_id``.
    Gallery row indices and regenerated ``reviewed_bout_id`` are never sole
    durable identity.
    """

    parent_package_run_id: str
    source_bout_id: str
    source_bout_id_kind: str
    channel: str
    focal_id: int
    partner_id: int
    behavior_name: str
    start_sample_idx: int
    end_sample_idx: int

    def encode(self) -> str:
        return "|".join(
            (
                str(self.parent_package_run_id),
                str(self.source_bout_id_kind),
                str(self.source_bout_id),
                str(self.channel),
                str(int(self.focal_id)),
                str(int(self.partner_id)),
                str(self.behavior_name),
                str(int(self.start_sample_idx)),
                str(int(self.end_sample_idx)),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_package_run_id": self.parent_package_run_id,
            "source_bout_id": self.source_bout_id,
            "source_bout_id_kind": self.source_bout_id_kind,
            "channel": self.channel,
            "focal_id": int(self.focal_id),
            "partner_id": int(self.partner_id),
            "behavior_name": self.behavior_name,
            "start_sample_idx": int(self.start_sample_idx),
            "end_sample_idx": int(self.end_sample_idx),
            "encoded": self.encode(),
        }


@dataclass(frozen=True, slots=True)
class BulkTask:
    """One reviewable automated exclusive bout from the immutable S9 inventory."""

    schema_version: str
    task_id: BulkTaskId
    package_bout_id: str
    source_s8_bout_id: str | None
    package_run_id: str
    channel: str
    identity_grain: str
    behavior_name: str
    focal_id: int
    partner_id: int
    start_sample_idx: int
    end_sample_idx: int
    bout_duration_frames: int
    bout_duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id.to_dict(),
            "package_bout_id": self.package_bout_id,
            "source_s8_bout_id": self.source_s8_bout_id,
            "package_run_id": self.package_run_id,
            "channel": self.channel,
            "identity_grain": self.identity_grain,
            "behavior_name": self.behavior_name,
            "focal_id": int(self.focal_id),
            "partner_id": int(self.partner_id),
            "start_sample_idx": int(self.start_sample_idx),
            "end_sample_idx": int(self.end_sample_idx),
            "bout_duration_frames": int(self.bout_duration_frames),
            "bout_duration_sec": float(self.bout_duration_sec),
        }


@dataclass(frozen=True, slots=True)
class BulkTaskQuery:
    """Presentation-only filters; never mutate inventory identities."""

    labels: frozenset[str] | None = None
    focal_ids: frozenset[int] | None = None
    sort: str = DEFAULT_BULK_SORT

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": sorted(self.labels) if self.labels is not None else None,
            "focal_ids": (
                sorted(self.focal_ids) if self.focal_ids is not None else None
            ),
            "sort": self.sort,
        }


@dataclass(frozen=True, slots=True)
class BulkTaskInventory:
    """Complete exclusive automated-bout inventory for one pinned S9 package."""

    schema_version: str
    package_run_id: str
    package_dir: str | None
    tasks: tuple[BulkTask, ...]
    available_labels: tuple[str, ...]
    available_focal_ids: tuple[int, ...]
    n_tasks: int
    query: BulkTaskQuery

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "package_run_id": self.package_run_id,
            "package_dir": self.package_dir,
            "n_tasks": self.n_tasks,
            "available_labels": list(self.available_labels),
            "available_focal_ids": list(self.available_focal_ids),
            "query": self.query.to_dict(),
            "task_ids": [t.task_id.encode() for t in self.tasks],
        }

    def task_by_id(self, task_id: str | BulkTaskId) -> BulkTask:
        key = task_id.encode() if isinstance(task_id, BulkTaskId) else str(task_id)
        for task in self.tasks:
            if task.task_id.encode() == key:
                return task
        raise InspectionError(f"Unknown bulk task_id={key!r}.")

    def by_label(self, label: str) -> tuple[BulkTask, ...]:
        target = str(label)
        return tuple(t for t in self.tasks if t.behavior_name == target)

    def by_focal(self, focal_id: int) -> tuple[BulkTask, ...]:
        target = int(focal_id)
        return tuple(t for t in self.tasks if t.focal_id == target)

    def apply_query(self, query: BulkTaskQuery | None = None) -> BulkTaskInventory:
        """Return a filtered/sorted view without changing task identities."""

        q = query or BulkTaskQuery()
        filtered = apply_bulk_task_query(self.tasks, q)
        return BulkTaskInventory(
            schema_version=self.schema_version,
            package_run_id=self.package_run_id,
            package_dir=self.package_dir,
            tasks=filtered,
            available_labels=self.available_labels,
            available_focal_ids=self.available_focal_ids,
            n_tasks=len(filtered),
            query=q,
        )


def build_bulk_task_inventory(
    behavior_bouts: pd.DataFrame,
    *,
    package_run_id: str,
    package_dir: str | None = None,
    query: BulkTaskQuery | None = None,
) -> BulkTaskInventory:
    """Build the complete immutable automated exclusive-bout inventory.

    Source authority is the packaged S9 exclusive bout table. Does not truncate,
    sample channel heads, or mutate ``behavior_bouts``.
    """

    package_run_id = str(package_run_id).strip()
    if not package_run_id:
        raise InspectionError("package_run_id is required for bulk task inventory.")
    if behavior_bouts is None:
        raise InspectionError("behavior_bouts table is required.")

    _validate_required_source_fields(behavior_bouts)
    exclusive = _exclusive_reviewable_rows(behavior_bouts)
    tasks: list[BulkTask] = []
    seen: dict[str, str] = {}
    for _, row in exclusive.iterrows():
        task = _task_from_row(row, package_run_id=package_run_id)
        encoded = task.task_id.encode()
        prior = seen.get(encoded)
        if prior is not None:
            raise InspectionError(
                "Duplicate or ambiguous bulk task identity "
                f"{encoded!r} for package_bout_id={task.package_bout_id!r} "
                f"(collides with package_bout_id={prior!r})."
            )
        seen[encoded] = task.package_bout_id
        tasks.append(task)

    # Deterministic base order: time, then stable package bout id.
    ordered = tuple(_sort_tasks(tasks, sort=DEFAULT_BULK_SORT))
    available_labels = tuple(sorted({t.behavior_name for t in ordered}))
    available_focal_ids = tuple(sorted({t.focal_id for t in ordered}))
    inventory = BulkTaskInventory(
        schema_version=BULK_TASK_INVENTORY_SCHEMA_VERSION,
        package_run_id=package_run_id,
        package_dir=package_dir,
        tasks=ordered,
        available_labels=available_labels,
        available_focal_ids=available_focal_ids,
        n_tasks=len(ordered),
        query=BulkTaskQuery(),
    )
    if query is None:
        return inventory
    return inventory.apply_query(query)


def apply_bulk_task_query(
    tasks: Sequence[BulkTask],
    query: BulkTaskQuery,
) -> tuple[BulkTask, ...]:
    """Filter + deterministically sort tasks (display only)."""

    filtered: list[BulkTask] = []
    for task in tasks:
        if query.labels is not None and task.behavior_name not in query.labels:
            continue
        if query.focal_ids is not None and task.focal_id not in query.focal_ids:
            continue
        filtered.append(task)
    return tuple(_sort_tasks(filtered, sort=query.sort))


def is_bulk_reviewable_behavior(behavior_name: str, *, channel: str) -> bool:
    """True when a packaged bout row belongs in the bulk exclusive inventory."""

    ch = str(channel)
    if ch in _EXCLUDED_PARALLEL_CHANNELS:
        return False
    if ch != CHANNEL_EXCLUSIVE:
        return False
    return str(behavior_name) != LABEL_UNDEFINED_VALUE


def _exclusive_reviewable_rows(behavior_bouts: pd.DataFrame) -> pd.DataFrame:
    if behavior_bouts.empty:
        return behavior_bouts.iloc[0:0].copy()
    channels = behavior_bouts["channel"].astype(str)
    labels = behavior_bouts["behavior_name"].astype(str)
    mask = channels.eq(CHANNEL_EXCLUSIVE) & labels.ne(LABEL_UNDEFINED_VALUE)
    return behavior_bouts.loc[mask].copy().reset_index(drop=True)


def _validate_required_source_fields(behavior_bouts: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED_SOURCE_COLUMNS if c not in behavior_bouts.columns]
    if missing:
        raise InspectionError(
            f"Bulk task inventory source missing required columns: {missing}."
        )


def _task_from_row(row: Mapping[str, Any] | pd.Series, *, package_run_id: str) -> BulkTask:
    channel = str(row["channel"])
    if channel != CHANNEL_EXCLUSIVE:
        raise InspectionError(
            f"Bulk inventory only accepts exclusive channel rows; got {channel!r}."
        )
    behavior = str(row["behavior_name"])
    if behavior == LABEL_UNDEFINED_VALUE:
        raise InspectionError("undefined bouts are not bulk-reviewable tasks.")

    package_bout_id = _required_str(row.get("bout_id"), field="bout_id")
    source_s8 = _optional_str(row.get("source_s8_bout_id"))
    if source_s8:
        source_bout_id = source_s8
        source_kind = BOUT_ID_KIND_SOURCE_S8
    else:
        source_bout_id = package_bout_id
        source_kind = BOUT_ID_KIND_PACKAGE

    focal_id = _required_int(row.get("focal_id"), field="focal_id")
    partner_id = _required_int(row.get("partner_id"), field="partner_id")
    start = _required_int(row.get("start_sample_idx"), field="start_sample_idx")
    end = _required_int(row.get("end_sample_idx"), field="end_sample_idx")
    if end < start:
        raise InspectionError(
            f"Invalid inclusive dense interval for bout {package_bout_id!r}: "
            f"[{start}, {end}]."
        )

    if _has_field(row, "bout_duration_frames"):
        duration_frames = _required_int(
            row.get("bout_duration_frames"), field="bout_duration_frames"
        )
    else:
        duration_frames = end - start + 1
    expected_frames = end - start + 1
    if duration_frames != expected_frames:
        raise InspectionError(
            f"Inclusive duration mismatch for bout {package_bout_id!r}: "
            f"bout_duration_frames={duration_frames} != {expected_frames}."
        )

    if _has_field(row, "bout_duration_sec"):
        raw_sec = row.get("bout_duration_sec")
        if raw_sec is None or (
            isinstance(raw_sec, float) and pd.isna(raw_sec)
        ) or pd.isna(raw_sec):
            raise InspectionError(
                f"Bulk task source missing required field 'bout_duration_sec' "
                f"for bout {package_bout_id!r}."
            )
        duration_sec = float(raw_sec)
    else:
        duration_sec = float(duration_frames) / 120.0

    row_package = _optional_str(row.get("package_run_id"))
    if row_package is not None and row_package != package_run_id:
        raise InspectionError(
            f"Row package_run_id={row_package!r} does not match inventory "
            f"package_run_id={package_run_id!r}."
        )

    identity_grain = _optional_str(row.get("identity_grain")) or "directional"
    task_id = BulkTaskId(
        parent_package_run_id=package_run_id,
        source_bout_id=source_bout_id,
        source_bout_id_kind=source_kind,
        channel=CHANNEL_EXCLUSIVE,
        focal_id=focal_id,
        partner_id=partner_id,
        behavior_name=behavior,
        start_sample_idx=start,
        end_sample_idx=end,
    )
    return BulkTask(
        schema_version=BULK_TASK_SCHEMA_VERSION,
        task_id=task_id,
        package_bout_id=package_bout_id,
        source_s8_bout_id=source_s8,
        package_run_id=package_run_id,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain=identity_grain,
        behavior_name=behavior,
        focal_id=focal_id,
        partner_id=partner_id,
        start_sample_idx=start,
        end_sample_idx=end,
        bout_duration_frames=duration_frames,
        bout_duration_sec=duration_sec,
    )


def _sort_tasks(tasks: Sequence[BulkTask], *, sort: str) -> list[BulkTask]:
    key = str(sort or DEFAULT_BULK_SORT).strip().lower()
    if key == "duration":
        return sorted(
            tasks,
            key=lambda t: (
                t.bout_duration_frames,
                t.start_sample_idx,
                t.end_sample_idx,
                t.package_bout_id,
            ),
        )
    if key == "label":
        return sorted(
            tasks,
            key=lambda t: (
                t.behavior_name,
                t.start_sample_idx,
                t.end_sample_idx,
                t.package_bout_id,
            ),
        )
    if key == "focal":
        return sorted(
            tasks,
            key=lambda t: (
                t.focal_id,
                t.start_sample_idx,
                t.end_sample_idx,
                t.package_bout_id,
            ),
        )
    return sorted(
        tasks,
        key=lambda t: (
            t.start_sample_idx,
            t.end_sample_idx,
            t.package_bout_id,
        ),
    )


def _has_field(row: Mapping[str, Any] | pd.Series, name: str) -> bool:
    if isinstance(row, pd.Series):
        return name in row.index
    return name in row


def _required_str(value: Any, *, field: str) -> str:
    text = _optional_str(value)
    if text is None:
        raise InspectionError(f"Bulk task source missing required field {field!r}.")
    return text


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _required_int(value: Any, *, field: str) -> int:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        raise InspectionError(f"Bulk task source missing required field {field!r}.")
    return int(value)
