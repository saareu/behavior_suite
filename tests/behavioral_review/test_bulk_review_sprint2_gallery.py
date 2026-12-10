"""Sprint 2 Animated Label Gallery: inventory presentation + media bounds."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from behavioral_review.bulk_gallery import (
    build_bulk_gallery_presentation,
    bulk_gallery_card_id,
    display_label_for_behavior,
    eligible_bulk_playback_card_ids,
    normalize_bulk_gallery_sort,
    parse_bulk_gallery_card_id,
)
from behavioral_review.bulk_tasks import (
    BulkTaskQuery,
    apply_bulk_task_query,
    build_bulk_task_inventory,
)
from behavioral_review.contracts import (
    BULK_GALLERY_PLAYBACK_AUTOPLAY,
    BULK_GALLERY_PLAYBACK_HOVER,
    BULK_GALLERY_SORT_DURATION_ASC,
    BULK_GALLERY_SORT_DURATION_DESC,
    BULK_GALLERY_SORT_TIME,
    CHANNEL_CONTACT,
    CHANNEL_EXCLUSIVE,
    CHANNEL_SIDE_BY_SIDE,
    GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
    GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
    GALLERY_SOURCE_BULK,
    LABEL_UNDEFINED_VALUE,
)
from behavioral_review.gallery_preview import GalleryPreviewScheduler
from behavioral_review.session import open_inspection_session
from behavioral_review.source import (
    assert_no_upstream_writes,
    snapshot_upstream_fingerprints,
)
from behavioral_review.sync import SyncMap
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row, _rich_inventory_frame


def _open_package(tmp_path: Path, **kwargs):
    built = build_mini_review_package(tmp_path, **kwargs)
    with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
        session = open_inspection_session(
            built["package_dir"],
            require_video=True,
            require_s8_states=True,
            decode_initial_frame=False,
        )
    return built, session


def _synthetic_sync(n: int = 240) -> SyncMap:
    rows = []
    for i in range(n):
        t = i / 120.0
        rows.append(
            {
                "schema_version": "results_package_sync_index_v1",
                "sample_idx": i,
                "dense_frame_idx": i,
                "time_sec": t,
                # 1:1 dense↔prepared keeps residual 0 for exact samples.
                "prepared_frame_idx": i,
                "prepared_time_sec": t,
                "is_exact_source_sample": True,
                "timing_residual_sec": 0.0,
            }
        )
    return SyncMap.from_sync_index(pd.DataFrame(rows))


def _large_inventory_frame(n_tasks: int, package_run_id: str = "pkg_scale") -> pd.DataFrame:
    rows = []
    labels = [
        "approach",
        "retract",
        "engaged",
        "mutually_disengaged",
        "nose_to_nose",
    ]
    for i in range(n_tasks):
        start = i * 2
        end = start + (i % 5)
        rows.append(
            _bout_row(
                package_run_id=package_run_id,
                bout_key=f"t{i:04d}",
                behavior_name=labels[i % len(labels)],
                channel=CHANNEL_EXCLUSIVE,
                focal_id=i % 2,
                partner_id=1 - (i % 2),
                start=start,
                end=end,
            )
        )
    # Non-reviewable noise that must stay excluded.
    rows.append(
        _bout_row(
            package_run_id=package_run_id,
            bout_key="undef",
            behavior_name=LABEL_UNDEFINED_VALUE,
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=0,
            end=1,
        )
    )
    rows.append(
        _bout_row(
            package_run_id=package_run_id,
            bout_key="contact",
            behavior_name="contact",
            channel=CHANNEL_CONTACT,
            focal_id=None,
            partner_id=None,
            start=0,
            end=3,
        )
    )
    rows.append(
        _bout_row(
            package_run_id=package_run_id,
            bout_key="sbs",
            behavior_name="side_by_side",
            channel=CHANNEL_SIDE_BY_SIDE,
            focal_id=None,
            partner_id=None,
            start=0,
            end=3,
        )
    )
    return pd.DataFrame(rows)


def test_dynamic_behavior_list_and_complete_inventory() -> None:
    frame = _rich_inventory_frame("pkg_s2")
    inventory = build_bulk_task_inventory(frame, package_run_id="pkg_s2")
    assert "engaged" in inventory.available_labels
    assert "mutually_disengaged" in inventory.available_labels
    assert LABEL_UNDEFINED_VALUE not in inventory.available_labels
    assert "contact" not in inventory.available_labels
    assert "side_by_side" not in inventory.available_labels
    sync = _synthetic_sync(80)
    presentation = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="approach",
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    assert presentation.label_task_count == len(inventory.by_label("approach"))
    assert presentation.displayed_task_count == presentation.label_task_count
    assert presentation.gallery_index is not None
    assert presentation.gallery_index.source.source_kind == GALLERY_SOURCE_BULK
    assert presentation.gallery_index.n_cards == presentation.displayed_task_count


def test_focal_filter_and_deterministic_sort_preserve_task_identity() -> None:
    frame = _rich_inventory_frame("pkg_s2_sort")
    inventory = build_bulk_task_inventory(frame, package_run_id="pkg_s2_sort")
    sync = _synthetic_sync(80)
    both = build_bulk_gallery_presentation(
        inventory, sync, behavior_name="approach", focal_id=None
    )
    assert both.displayed_task_count == 2
    focals = {b.task.focal_id for b in both.bindings}
    assert focals == {0, 1}

    focal0 = build_bulk_gallery_presentation(
        inventory, sync, behavior_name="approach", focal_id=0
    )
    assert focal0.displayed_task_count == 1
    assert focal0.bindings[0].task.focal_id == 0
    # Complete label inventory unchanged.
    assert focal0.label_task_count == both.label_task_count

    asc = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="approach",
        sort=BULK_GALLERY_SORT_DURATION_ASC,
    )
    desc = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="approach",
        sort=BULK_GALLERY_SORT_DURATION_DESC,
    )
    asc_ids = [b.task_id_encoded for b in asc.bindings]
    desc_ids = [b.task_id_encoded for b in desc.bindings]
    assert set(asc_ids) == set(desc_ids)
    assert asc_ids != desc_ids or len(asc_ids) <= 1
    # Identity is encoded BulkTaskId, not filtered index.
    for binding in asc.bindings:
        assert binding.card_id == bulk_gallery_card_id(binding.task_id_encoded)
        assert parse_bulk_gallery_card_id(binding.card_id) == binding.task_id_encoded
        assert binding.task_id_encoded == binding.task.task_id.encode()


def test_no_artificial_truncation_at_scale() -> None:
    for n in (20, 100, 500, 1000):
        frame = _large_inventory_frame(n)
        t0 = time.perf_counter()
        inventory = build_bulk_task_inventory(frame, package_run_id="pkg_scale")
        inventory_ms = (time.perf_counter() - t0) * 1000.0
        assert inventory.n_tasks == n
        sync = _synthetic_sync(max(240, n * 2 + 10))
        label = inventory.available_labels[0]
        t1 = time.perf_counter()
        presentation = build_bulk_gallery_presentation(
            inventory,
            sync,
            behavior_name=label,
            pre_context_sec=0.0,
            post_context_sec=0.0,
        )
        build_ms = (time.perf_counter() - t1) * 1000.0
        assert presentation.displayed_task_count == len(inventory.by_label(label))
        assert presentation.gallery_index is not None
        assert presentation.gallery_index.n_cards == presentation.displayed_task_count
        # Soft budget: record-only; do not truncate to pass.
        assert inventory_ms < 30_000.0
        assert build_ms < 30_000.0


def test_clip_mapping_uses_sync_and_keeps_padding_separate(tmp_path: Path) -> None:
    built, session = _open_package(tmp_path)
    inventory = build_bulk_task_inventory(
        session.source.behavior_bouts,
        package_run_id=built["package_run_id"],
        package_dir=str(built["package_dir"]),
    )
    assert inventory.n_tasks >= 1
    label = inventory.available_labels[0]
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name=label,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    assert presentation.gallery_index is not None
    for card, binding in zip(
        presentation.gallery_index.cards, presentation.bindings, strict=True
    ):
        seek = session.sync.bout_seek(
            start_sample_idx=binding.task.start_sample_idx,
            end_sample_idx=binding.task.end_sample_idx,
            bout_duration_frames=binding.task.bout_duration_frames,
        )
        assert card.prepared_frame_idx_start == seek.prepared_frame_idx_start
        assert card.prepared_frame_idx_end == seek.prepared_frame_idx_end
        # Scientific duration unchanged by preview pad.
        assert card.bout_duration_sec == binding.task.bout_duration_sec
        assert card.preview_plan.pre_context_sec == 0.5
        assert abs(binding.start_time_sec - float(seek.start.time_sec)) < 1e-9


def test_playback_eligibility_and_hover_pause() -> None:
    visible = ("bulk:a", "bulk:b", "bulk:c")
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_AUTOPLAY,
        paused=False,
        hovered_card_id="bulk:b",
    ) == visible
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_AUTOPLAY,
        paused=True,
        hovered_card_id="bulk:b",
    ) == ()
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_HOVER,
        paused=False,
        hovered_card_id="bulk:b",
    ) == ("bulk:b",)
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_HOVER,
        paused=False,
        hovered_card_id="bulk:missing",
    ) == ()
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_HOVER,
        paused=False,
        hovered_card_id=None,
        expanded_card_id="bulk:c",
    ) == ("bulk:c",)


def test_scheduler_bounds_and_stale_reject_after_label_change(tmp_path: Path) -> None:
    built, session = _open_package(tmp_path)
    inventory = build_bulk_task_inventory(
        session.source.behavior_bouts,
        package_run_id=built["package_run_id"],
    )
    labels = list(inventory.available_labels)
    assert labels
    first = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name=labels[0],
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    assert first.gallery_index is not None
    assert session.video is not None
    scheduler = GalleryPreviewScheduler(
        session.video.video_path,
        max_concurrent=GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
        max_queued=GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
        source_token="bulk:gen1",
    )
    try:
        scheduler.register_cards(first.gallery_index.cards)
        visible = [c.card_id for c in first.gallery_index.cards[:2]]
        scheduler.set_visible_card_ids(visible)
        _ = scheduler.tick()
        stats = scheduler.stats()
        assert stats["max_concurrent"] == GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS
        assert stats["max_queued"] == GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS
        assert stats["n_visible"] <= len(visible)
        rejected = scheduler.invalidate(new_source_token="bulk:gen2")
        assert rejected >= 0
        # After invalidate, prior generation work must not be accepted.
        stale = scheduler.drain_completed()
        assert all(
            frame.request.source_token == "bulk:gen2" or not frame.ok
            for frame in stale
        ) or stale == []
        if len(labels) > 1:
            second = build_bulk_gallery_presentation(
                inventory,
                session.sync,
                behavior_name=labels[1],
                pre_context_sec=0.0,
                post_context_sec=0.0,
            )
            assert second.gallery_index is not None
            scheduler.register_cards(second.gallery_index.cards)
            scheduler.set_visible_card_ids(
                [c.card_id for c in second.gallery_index.cards[:1]]
            )
            frames = scheduler.tick()
            for frame in frames:
                assert frame.request.card_id.startswith("bulk:")
                assert frame.request.card_id in {
                    c.card_id for c in second.gallery_index.cards
                }
    finally:
        scheduler.close()


def test_read_only_gallery_does_not_mutate_source(tmp_path: Path) -> None:
    built, session = _open_package(tmp_path)
    fingerprints = snapshot_upstream_fingerprints(session.source)
    inventory = build_bulk_task_inventory(
        session.source.behavior_bouts,
        package_run_id=built["package_run_id"],
    )
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name=inventory.available_labels[0],
    )
    assert presentation.gallery_index is not None
    if session.video is not None:
        scheduler = GalleryPreviewScheduler(
            session.video.video_path,
            source_token="bulk-readonly",
        )
        try:
            scheduler.register_cards(presentation.gallery_index.cards)
            scheduler.set_visible_card_ids(
                [presentation.gallery_index.cards[0].card_id]
            )
            scheduler.tick()
            scheduler.drain_completed()
        finally:
            scheduler.close()
    src = session.source
    assert_no_upstream_writes(
        package_dir=src.package_dir,
        s8_run_dir=src.source_s8.run_dir,
        video_path=src.source_video.path if src.source_video else None,
        snapshots=fingerprints,
    )


def test_display_label_and_sort_helpers() -> None:
    assert display_label_for_behavior("mutually_disengaged") == "Mutually disengaged"
    assert normalize_bulk_gallery_sort("duration") == BULK_GALLERY_SORT_DURATION_ASC
    assert normalize_bulk_gallery_sort("time") == BULK_GALLERY_SORT_TIME
    tasks = build_bulk_task_inventory(
        _rich_inventory_frame("pkg_q"), package_run_id="pkg_q"
    ).by_label("approach")
    ordered = apply_bulk_task_query(
        tasks, BulkTaskQuery(sort=BULK_GALLERY_SORT_DURATION_DESC)
    )
    durations = [t.bout_duration_frames for t in ordered]
    assert durations == sorted(durations, reverse=True)


def test_empty_filter_and_missing_label_states() -> None:
    inventory = build_bulk_task_inventory(
        _rich_inventory_frame("pkg_empty"), package_run_id="pkg_empty"
    )
    sync = _synthetic_sync(80)
    missing = build_bulk_gallery_presentation(
        inventory, sync, behavior_name="nose_to_tail"
    )
    assert missing.empty_reason == "label_not_in_inventory"
    filtered = build_bulk_gallery_presentation(
        inventory, sync, behavior_name="approach", focal_id=99
    )
    assert filtered.empty_reason == "no_tasks_matching_filter"
    assert filtered.label_task_count == 2
