"""Read-only Bulk Review gallery adapter (Sprint 2 Animated Label Gallery).

Builds presentation cards from the immutable ``BulkTaskInventory`` and maps
each task's inclusive dense interval onto prepared-video preview windows via
``SyncMap`` + existing ``build_preview_plan``. Never mutates science, journal,
pending decisions, or source artifacts. No Qt dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from behavioral_review.bulk_tasks import (
    DEFAULT_BULK_SORT,
    BulkTask,
    BulkTaskId,
    BulkTaskInventory,
    BulkTaskQuery,
    apply_bulk_task_query,
)
from behavioral_review.contracts import (
    BULK_GALLERY_SORT_DURATION_ASC,
    BULK_GALLERY_SORT_DURATION_DESC,
    BULK_GALLERY_SORT_TIME,
    CHANNEL_EXCLUSIVE,
    GALLERY_CARD_SCHEMA_VERSION,
    GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    GALLERY_INDEX_SCHEMA_VERSION,
    GALLERY_SOURCE_BULK,
    STATUS_UNREVIEWED,
    InspectionError,
    SyncMappingError,
)
from behavioral_review.gallery import (
    GalleryCard,
    GalleryGroup,
    GalleryIndex,
    GalleryQuery,
    GallerySourceRef,
    build_preview_plan,
    infer_prepared_timing,
)
from behavioral_review.sync import SyncMap

BULK_CARD_ID_PREFIX = "bulk:"

_DISPLAY_LABELS: dict[str, str] = {
    "nose_to_nose": "Nose-to-nose",
    "nose_to_body": "Nose-to-body",
    "nose_to_tail": "Nose-to-tail",
    "approach": "Approach",
    "retract": "Retract",
    "engaged": "Engaged",
    "mutually_disengaged": "Mutually disengaged",
}

_SUPPORTED_SORTS = frozenset(
    {
        BULK_GALLERY_SORT_TIME,
        BULK_GALLERY_SORT_DURATION_ASC,
        BULK_GALLERY_SORT_DURATION_DESC,
        "duration",  # legacy alias → ascending
        "label",
        "focal",
    }
)


@dataclass(frozen=True, slots=True)
class BulkGalleryCardBinding:
    """Stable association between a displayed card and an immutable bulk task."""

    card_id: str
    task_id_encoded: str
    task: BulkTask
    start_time_sec: float
    display_id: str
    mapping_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "task_id_encoded": self.task_id_encoded,
            "display_id": self.display_id,
            "start_time_sec": self.start_time_sec,
            "mapping_error": self.mapping_error,
            "task": self.task.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BulkGalleryPresentation:
    """One-label bulk gallery view over the complete immutable inventory."""

    inventory: BulkTaskInventory
    behavior_name: str | None
    label_task_count: int
    displayed_task_count: int
    gallery_index: GalleryIndex | None
    bindings: tuple[BulkGalleryCardBinding, ...]
    available_labels: tuple[str, ...]
    available_focal_ids: tuple[int, ...]
    focal_filter: int | None
    sort: str
    preview_pad_sec: float
    empty_reason: str | None = None
    mapping_errors: tuple[str, ...] = ()

    def binding_for_card(self, card_id: str) -> BulkGalleryCardBinding:
        for binding in self.bindings:
            if binding.card_id == card_id:
                return binding
        raise InspectionError(f"Unknown bulk gallery card_id={card_id!r}.")

    def task_for_card(self, card_id: str) -> BulkTask:
        return self.binding_for_card(card_id).task

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_run_id": self.inventory.package_run_id,
            "behavior_name": self.behavior_name,
            "label_task_count": self.label_task_count,
            "displayed_task_count": self.displayed_task_count,
            "available_labels": list(self.available_labels),
            "available_focal_ids": list(self.available_focal_ids),
            "focal_filter": self.focal_filter,
            "sort": self.sort,
            "preview_pad_sec": self.preview_pad_sec,
            "empty_reason": self.empty_reason,
            "mapping_errors": list(self.mapping_errors),
            "card_ids": [b.card_id for b in self.bindings],
            "task_ids": [b.task_id_encoded for b in self.bindings],
            "n_gallery_cards": (
                int(self.gallery_index.n_cards) if self.gallery_index is not None else 0
            ),
        }


def bulk_gallery_card_id(task_id: str | BulkTaskId | BulkTask) -> str:
    """Stable gallery card id derived from immutable bulk task identity."""

    if isinstance(task_id, BulkTask):
        encoded = task_id.task_id.encode()
    elif isinstance(task_id, BulkTaskId):
        encoded = task_id.encode()
    else:
        encoded = str(task_id)
    if encoded.startswith(BULK_CARD_ID_PREFIX):
        return encoded
    return f"{BULK_CARD_ID_PREFIX}{encoded}"


def parse_bulk_gallery_card_id(card_id: str) -> str:
    """Return the encoded ``BulkTaskId`` embedded in a bulk gallery card id."""

    text = str(card_id)
    if text.startswith(BULK_CARD_ID_PREFIX):
        return text[len(BULK_CARD_ID_PREFIX) :]
    raise InspectionError(f"Not a bulk gallery card_id={card_id!r}.")


def display_label_for_behavior(behavior_name: str) -> str:
    """Human-readable label for UI; canonical name remains the inventory key."""

    name = str(behavior_name)
    return _DISPLAY_LABELS.get(name, name.replace("_", " ").strip().title())


def normalize_bulk_gallery_sort(sort: str | None) -> str:
    key = str(sort or DEFAULT_BULK_SORT).strip().lower() or DEFAULT_BULK_SORT
    if key == "duration":
        return BULK_GALLERY_SORT_DURATION_ASC
    if key not in _SUPPORTED_SORTS:
        raise InspectionError(
            f"Unsupported bulk gallery sort={sort!r}. "
            f"Supported: {sorted(_SUPPORTED_SORTS)}."
        )
    return key


def build_bulk_gallery_presentation(
    inventory: BulkTaskInventory,
    sync: SyncMap,
    *,
    behavior_name: str | None,
    focal_id: int | None = None,
    sort: str = BULK_GALLERY_SORT_TIME,
    source_fps: float | None = None,
    source_n_frames: int | None = None,
    pre_context_sec: float = GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    post_context_sec: float = GALLERY_DEFAULT_PREVIEW_PAD_SEC,
) -> BulkGalleryPresentation:
    """Build a read-only gallery presentation for one inventory label.

    Filtering/sorting are presentation-only. The complete label inventory remains
    accessible via ``inventory``; ``label_task_count`` reports the unfiltered
    label size while ``displayed_task_count`` reflects the current view.
    """

    if inventory is None:
        raise InspectionError("BulkTaskInventory is required.")
    sort_key = normalize_bulk_gallery_sort(sort)
    available_labels = tuple(inventory.available_labels)
    available_focals = tuple(inventory.available_focal_ids)
    pad = float(pre_context_sec)

    if not available_labels:
        empty = _empty_index(
            package_run_id=inventory.package_run_id,
            package_dir=inventory.package_dir,
            query=_gallery_query(behavior_name, focal_id, sort_key),
        )
        return BulkGalleryPresentation(
            inventory=inventory,
            behavior_name=None,
            label_task_count=0,
            displayed_task_count=0,
            gallery_index=empty,
            bindings=(),
            available_labels=available_labels,
            available_focal_ids=available_focals,
            focal_filter=focal_id,
            sort=sort_key,
            preview_pad_sec=pad,
            empty_reason="no_reviewable_behavior",
        )

    selected = str(behavior_name) if behavior_name else None
    if selected is None:
        selected = available_labels[0]
    if selected not in available_labels:
        return BulkGalleryPresentation(
            inventory=inventory,
            behavior_name=selected,
            label_task_count=0,
            displayed_task_count=0,
            gallery_index=_empty_index(
                package_run_id=inventory.package_run_id,
                package_dir=inventory.package_dir,
                query=_gallery_query(selected, focal_id, sort_key),
            ),
            bindings=(),
            available_labels=available_labels,
            available_focal_ids=available_focals,
            focal_filter=focal_id,
            sort=sort_key,
            preview_pad_sec=pad,
            empty_reason="label_not_in_inventory",
        )

    label_tasks = inventory.by_label(selected)
    label_count = len(label_tasks)
    query = BulkTaskQuery(
        labels=frozenset({selected}),
        focal_ids=frozenset({int(focal_id)}) if focal_id is not None else None,
        sort=sort_key,
    )
    view_tasks = apply_bulk_task_query(label_tasks, query)
    if not view_tasks:
        return BulkGalleryPresentation(
            inventory=inventory,
            behavior_name=selected,
            label_task_count=label_count,
            displayed_task_count=0,
            gallery_index=_empty_index(
                package_run_id=inventory.package_run_id,
                package_dir=inventory.package_dir,
                query=_gallery_query(selected, focal_id, sort_key),
            ),
            bindings=(),
            available_labels=available_labels,
            available_focal_ids=available_focals,
            focal_filter=focal_id,
            sort=sort_key,
            preview_pad_sec=pad,
            empty_reason="no_tasks_matching_filter",
        )

    fps, n_frames = infer_prepared_timing(
        sync, source_fps=source_fps, source_n_frames=source_n_frames
    )
    cards: list[GalleryCard] = []
    bindings: list[BulkGalleryCardBinding] = []
    mapping_errors: list[str] = []
    for task in view_tasks:
        card, binding = bulk_task_to_gallery_card(
            task,
            sync,
            source_fps=fps,
            source_n_frames=n_frames,
            pre_context_sec=pre_context_sec,
            post_context_sec=post_context_sec,
            include_unmapped=True,
        )
        assert card is not None
        if binding.mapping_error is not None:
            mapping_errors.append(
                f"{binding.task_id_encoded}: {binding.mapping_error}"
            )
        cards.append(card)
        bindings.append(binding)

    group = GalleryGroup(
        label=selected,
        cards=tuple(cards),
        n_cards=len(cards),
        status_counts={STATUS_UNREVIEWED: len(cards)},
    )
    index = GalleryIndex(
        schema_version=GALLERY_INDEX_SCHEMA_VERSION,
        source=GallerySourceRef(
            source_kind=GALLERY_SOURCE_BULK,
            package_run_id=str(inventory.package_run_id),
            review_run_id=None,
            package_dir=inventory.package_dir,
            review_run_dir=None,
        ),
        cards=tuple(cards),
        groups=(group,),
        query=_gallery_query(selected, focal_id, sort_key),
        n_cards=len(cards),
        n_groups=1 if cards else 0,
        available_labels=available_labels,
        available_focal_ids=available_focals,
        status_counts={STATUS_UNREVIEWED: len(cards)},
    )
    return BulkGalleryPresentation(
        inventory=inventory,
        behavior_name=selected,
        label_task_count=label_count,
        displayed_task_count=len(view_tasks),
        gallery_index=index,
        bindings=tuple(bindings),
        available_labels=available_labels,
        available_focal_ids=available_focals,
        focal_filter=focal_id,
        sort=sort_key,
        preview_pad_sec=pad,
        empty_reason=None,
        mapping_errors=tuple(mapping_errors),
    )


def bulk_task_to_gallery_card(
    task: BulkTask,
    sync: SyncMap,
    *,
    source_fps: float,
    source_n_frames: int,
    pre_context_sec: float = GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    post_context_sec: float = GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    include_unmapped: bool = True,
) -> tuple[GalleryCard | None, BulkGalleryCardBinding]:
    """Map one immutable bulk task onto a decode card.

    Scientific endpoints remain the inclusive dense interval on the task.
    Preview padding expands prepared-frame clip bounds only and is not part of
    the scientific bout duration. Mapping failures keep the task accessible as a
    card with ``mapping_error`` set (no substitute clip).
    """

    encoded = task.task_id.encode()
    card_id = bulk_gallery_card_id(encoded)
    display_id = _concise_display_id(task)
    mapping_error: str | None = None
    prep_start = 0
    prep_end = 0
    start_time_sec = _fallback_start_time_sec(task, sync)
    try:
        seek = sync.bout_seek(
            start_sample_idx=int(task.start_sample_idx),
            end_sample_idx=int(task.end_sample_idx),
            bout_id=task.package_bout_id,
            bout_duration_frames=int(task.bout_duration_frames),
        )
        prep_start = int(seek.prepared_frame_idx_start)
        prep_end = int(seek.prepared_frame_idx_end)
        if prep_end < prep_start:
            raise SyncMappingError(
                f"Prepared endpoints inverted for task {encoded!r}: "
                f"[{prep_start}, {prep_end}]."
            )
        start_time_sec = float(seek.start.time_sec)
        plan = build_preview_plan(
            prepared_frame_idx_start=prep_start,
            prepared_frame_idx_end=prep_end,
            source_fps=float(source_fps),
            source_n_frames=int(source_n_frames),
            pre_context_sec=float(pre_context_sec),
            post_context_sec=float(post_context_sec),
        )
    except (SyncMappingError, InspectionError, ValueError, TypeError) as exc:
        mapping_error = str(exc)
        if not include_unmapped:
            binding = BulkGalleryCardBinding(
                card_id=card_id,
                task_id_encoded=encoded,
                task=task,
                start_time_sec=start_time_sec,
                display_id=display_id,
                mapping_error=mapping_error,
            )
            return None, binding
        # Placeholder plan keeps scheduler registration valid; UI shows the error.
        plan = build_preview_plan(
            prepared_frame_idx_start=0,
            prepared_frame_idx_end=0,
            source_fps=float(source_fps),
            source_n_frames=max(1, int(source_n_frames)),
            pre_context_sec=0.0,
            post_context_sec=0.0,
        )
        prep_start = 0
        prep_end = 0

    card = GalleryCard(
        schema_version=GALLERY_CARD_SCHEMA_VERSION,
        card_id=card_id,
        bout_id=task.package_bout_id,
        source_kind=GALLERY_SOURCE_BULK,
        channel=CHANNEL_EXCLUSIVE,
        identity_grain=str(task.identity_grain),
        automated_label=task.behavior_name,
        effective_label=task.behavior_name,
        corrected=False,
        focal_id=int(task.focal_id),
        partner_id=int(task.partner_id),
        start_sample_idx=int(task.start_sample_idx),
        end_sample_idx=int(task.end_sample_idx),
        bout_duration_frames=int(task.bout_duration_frames),
        bout_duration_sec=float(task.bout_duration_sec),
        prepared_frame_idx_start=prep_start,
        prepared_frame_idx_end=prep_end,
        status=STATUS_UNREVIEWED,
        void_reason=None,
        source_s8_bout_id=task.source_s8_bout_id,
        package_bout_id=task.package_bout_id,
        reviewed_bout_id=None,
        preview_plan=plan,
    )
    binding = BulkGalleryCardBinding(
        card_id=card_id,
        task_id_encoded=encoded,
        task=task,
        start_time_sec=start_time_sec,
        display_id=display_id,
        mapping_error=mapping_error,
    )
    return card, binding


def eligible_bulk_playback_card_ids(
    *,
    visible_card_ids: Sequence[str],
    playback_mode: str,
    paused: bool,
    hovered_card_id: str | None,
    expanded_card_id: str | None = None,
) -> tuple[str, ...]:
    """Compute decode-eligible card ids for the current playback policy."""

    if paused:
        return ()
    visible = tuple(str(x) for x in visible_card_ids)
    visible_set = set(visible)
    if expanded_card_id and str(expanded_card_id) in visible_set:
        # Expanded inspection always remains eligible when on-screen.
        expanded = str(expanded_card_id)
    elif expanded_card_id:
        expanded = str(expanded_card_id)
    else:
        expanded = None

    mode = str(playback_mode or "autoplay").strip().lower()
    if mode == "hover":
        if hovered_card_id and str(hovered_card_id) in visible_set:
            ids = [str(hovered_card_id)]
        else:
            ids = []
        if expanded and expanded not in ids:
            ids.append(expanded)
        return tuple(ids)

    # Default autoplay: all visible cards; keep expanded eligible even if
    # temporarily scrolled away while the dialog is open.
    ids = list(visible)
    if expanded and expanded not in visible_set:
        ids.append(expanded)
    return tuple(ids)


def _gallery_query(
    behavior_name: str | None,
    focal_id: int | None,
    sort: str,
) -> GalleryQuery:
    return GalleryQuery(
        labels=frozenset({str(behavior_name)}) if behavior_name else None,
        focal_ids=frozenset({int(focal_id)}) if focal_id is not None else None,
        sort=str(sort),
    )


def _empty_index(
    *,
    package_run_id: str,
    package_dir: str | None,
    query: GalleryQuery,
) -> GalleryIndex:
    return GalleryIndex(
        schema_version=GALLERY_INDEX_SCHEMA_VERSION,
        source=GallerySourceRef(
            source_kind=GALLERY_SOURCE_BULK,
            package_run_id=str(package_run_id),
            package_dir=package_dir,
        ),
        cards=(),
        groups=(),
        query=query,
        n_cards=0,
        n_groups=0,
        available_labels=(),
        available_focal_ids=(),
        status_counts={},
    )


def _concise_display_id(task: BulkTask) -> str:
    if task.source_s8_bout_id:
        return str(task.source_s8_bout_id)
    return str(task.package_bout_id)


def _fallback_start_time_sec(task: BulkTask, sync: SyncMap) -> float:
    try:
        return float(sync.mapping_at_sample(int(task.start_sample_idx)).time_sec)
    except (SyncMappingError, InspectionError, ValueError, TypeError):
        # Dense authority fallback: TARGET_FPS analysis clock.
        return float(task.start_sample_idx) / float(getattr(sync, "fps", 120.0) or 120.0)
