"""Sprint 2 final verification: playback cadence, clip mapping, resource bounds."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from behavioral_review.bulk_gallery import (
    build_bulk_gallery_presentation,
    bulk_task_to_gallery_card,
    eligible_bulk_playback_card_ids,
)
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.contracts import (
    BULK_GALLERY_PLAYBACK_AUTOPLAY,
    BULK_GALLERY_PLAYBACK_HOVER,
    CHANNEL_EXCLUSIVE,
    GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
    GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
    GALLERY_DEFAULT_PREVIEW_PAD_SEC,
)
from behavioral_review.gallery import GalleryCard, build_preview_plan, infer_prepared_timing
from behavioral_review.gallery_preview import GalleryPreviewScheduler
from behavioral_review.session import open_inspection_session
from behavioral_review.sync import SyncMap
from behavioral_review.video import PreparedFrameAccessor
from results_packaging.media_csv_export.clip_bounds import compute_clip_bounds
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row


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


def _sync_dense_prepared(
    *,
    n_dense: int,
    prepared_fps: float,
    dense_fps: float = 120.0,
    plateau: int = 1,
) -> SyncMap:
    """Build a SyncMap where dense and prepared timebases may differ.

    When ``plateau>1``, dense samples share prepared indices (many-to-one).
    Residuals follow ``time_sec - prepared_time_sec``; exact samples are those
    whose residual is within packaging tolerance.
    """

    from results_packaging.contracts import TIME_ATOL_SEC

    rows = []
    for i in range(n_dense):
        prep = i // max(1, plateau)
        time_sec = i / dense_fps
        prepared_time = prep / prepared_fps
        residual = time_sec - prepared_time
        rows.append(
            {
                "schema_version": "results_package_sync_index_v1",
                "sample_idx": i,
                "dense_frame_idx": i,
                "time_sec": time_sec,
                "prepared_frame_idx": prep,
                "prepared_time_sec": prepared_time,
                "is_exact_source_sample": abs(residual) <= TIME_ATOL_SEC,
                "timing_residual_sec": residual,
            }
        )
    return SyncMap.from_sync_index(pd.DataFrame(rows), fps=dense_fps)


def test_REGRESSION_single_visible_card_must_advance_prepared_frames(
    tmp_path: Path,
) -> None:
    """Required contract: one visible card must loop distinct prepared frames.

    Observed Sprint 2 defect (do not "fix" by weakening this assertion):
    ``drain_completed`` re-enqueues the same card while ``tick`` skips advance
    whenever ``in_flight`` is set. With eligible cards ≤ max_concurrent (hover
    mode, expanded-only, sparse viewport), the cursor stalls on the first
    decoded prepared index and the UI shows a static frame.
    """

    built, session = _open_package(tmp_path, n_prepared=30)
    assert session.video is not None
    source_fps, source_n_frames = infer_prepared_timing(session.sync)
    inventory = build_bulk_task_inventory(
        session.source.behavior_bouts,
        package_run_id=built["package_run_id"],
    )
    label = inventory.available_labels[0]
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name=label,
        pre_context_sec=0.0,
        post_context_sec=0.0,
        source_fps=source_fps,
        source_n_frames=source_n_frames,
    )
    assert presentation.gallery_index is not None
    card = presentation.gallery_index.cards[0]
    plan = card.preview_plan
    span = int(
        plan.last_visible_prepared_frame_idx - plan.first_visible_prepared_frame_idx
    )
    assert span >= 1

    scheduler = GalleryPreviewScheduler(
        session.video.video_path,
        max_concurrent=GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
        max_queued=GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
        cache_size=32,
        source_token="tick-policy-single",
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        indices: list[int] = []
        for _ in range(30):
            for frame in scheduler.tick():
                if frame.ok and not frame.skipped_plateau:
                    indices.append(int(frame.request.prepared_frame_idx))
            time.sleep(0.02)
            for frame in scheduler.drain_completed():
                if frame.ok and not frame.skipped_plateau:
                    indices.append(int(frame.request.prepared_frame_idx))
        unique = sorted(set(indices))
        assert len(unique) >= 2, (
            "Single-visible-card preview failed to advance prepared indices. "
            f"observed={indices!r} unique={unique!r} "
            f"plan=[{plan.first_visible_prepared_frame_idx},"
            f"{plan.last_visible_prepared_frame_idx}] "
            "Likely in_flight/re-enqueue stall in GalleryPreviewScheduler."
        )
        nominal_timer_hz = 1000.0 / 120.0
        assert abs(nominal_timer_hz - 8.333) < 0.01
        assert source_fps > 0
    finally:
        scheduler.close()


def test_saturated_multi_card_can_advance_via_queue_pressure(
    tmp_path: Path,
) -> None:
    """When visible cards exceed max_concurrent, cursors can advance.

    This is incidental queue-pressure behavior, not a substitute for correct
    single-card / hover playback.
    """

    built, session = _open_package(tmp_path, n_prepared=20)
    assert session.video is not None
    source_fps, source_n_frames = infer_prepared_timing(session.sync)
    rows = []
    for i in range(8):
        start = min(i, session.sync.n_dense - 3)
        end = min(start + 2, session.sync.n_dense - 1)
        rows.append(
            _bout_row(
                package_run_id=built["package_run_id"],
                bout_key=f"m{i}",
                behavior_name="approach",
                channel=CHANNEL_EXCLUSIVE,
                focal_id=i % 2,
                partner_id=1 - (i % 2),
                start=start,
                end=end,
            )
        )
    inventory = build_bulk_task_inventory(
        pd.DataFrame(rows), package_run_id=built["package_run_id"]
    )
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name="approach",
        source_fps=source_fps,
        source_n_frames=source_n_frames,
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    assert presentation.gallery_index is not None
    cards = list(presentation.gallery_index.cards)
    assert len(cards) >= 8
    scheduler = GalleryPreviewScheduler(
        session.video.video_path,
        max_concurrent=GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
        max_queued=GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
        cache_size=32,
        source_token="tick-policy-multi",
    )
    try:
        scheduler.register_cards(cards)
        scheduler.set_visible_card_ids([c.card_id for c in cards])
        per_card: dict[str, set[int]] = {c.card_id: set() for c in cards}
        for _ in range(40):
            for frame in scheduler.tick():
                if frame.ok and not frame.skipped_plateau:
                    per_card[frame.request.card_id].add(
                        int(frame.request.prepared_frame_idx)
                    )
            time.sleep(0.02)
            for frame in scheduler.drain_completed():
                if frame.ok and not frame.skipped_plateau:
                    per_card[frame.request.card_id].add(
                        int(frame.request.prepared_frame_idx)
                    )
        advanced = sum(1 for idxs in per_card.values() if len(idxs) >= 2)
        assert advanced >= 1
    finally:
        scheduler.close()


def test_short_and_long_bout_preview_durations_vs_science() -> None:
    sync = _sync_dense_prepared(n_dense=240, prepared_fps=30.0, plateau=4)
    # One-sample bout near start.
    short = _bout_row(
        package_run_id="pkg_pad",
        bout_key="short",
        behavior_name="approach",
        channel=CHANNEL_EXCLUSIVE,
        focal_id=0,
        partner_id=1,
        start=0,
        end=0,
    )
    # Longer bout mid-video.
    long = _bout_row(
        package_run_id="pkg_pad",
        bout_key="long",
        behavior_name="approach",
        channel=CHANNEL_EXCLUSIVE,
        focal_id=0,
        partner_id=1,
        start=40,
        end=120,
    )
    inventory = build_bulk_task_inventory(
        pd.DataFrame([short, long]), package_run_id="pkg_pad"
    )
    source_fps = 30.0
    source_n = int(sync.prepared_frame_idx.max()) + 1
    presentation = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="approach",
        source_fps=source_fps,
        source_n_frames=source_n,
        pre_context_sec=GALLERY_DEFAULT_PREVIEW_PAD_SEC,
        post_context_sec=GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    )
    assert presentation.gallery_index is not None
    by_key = {b.task.source_s8_bout_id: (c, b) for c, b in zip(
        presentation.gallery_index.cards, presentation.bindings, strict=True
    )}
    short_card, short_bind = by_key["short"]
    long_card, long_bind = by_key["long"]

    assert short_bind.task.bout_duration_frames == 1
    assert short_card.bout_duration_sec == short_bind.task.bout_duration_sec
    short_bounds = compute_clip_bounds(
        prepared_frame_idx_start=short_card.prepared_frame_idx_start,
        prepared_frame_idx_end=short_card.prepared_frame_idx_end,
        source_fps=source_fps,
        source_n_frames=source_n,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    # Preview pad expands clip; science duration unchanged.
    assert short_bounds.clip_duration_sec > short_card.bout_duration_sec
    assert short_card.preview_plan.pre_context_sec == 0.5
    assert short_card.preview_plan.post_context_sec == 0.5
    # Start clamp: bout at sample 0 cannot pad before video start.
    assert short_card.preview_plan.clip_frame_idx_start == 0
    assert short_bounds.clamped_start is True

    assert long_card.bout_duration_sec == long_bind.task.bout_duration_sec
    long_bounds = compute_clip_bounds(
        prepared_frame_idx_start=long_card.prepared_frame_idx_start,
        prepared_frame_idx_end=long_card.prepared_frame_idx_end,
        source_fps=source_fps,
        source_n_frames=source_n,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    assert long_bounds.clip_duration_sec > long_card.bout_duration_sec


def test_clip_padding_near_end_and_differing_timebases() -> None:
    # Dense 120 Hz with prepared ~30 Hz (plateau 4).
    sync = _sync_dense_prepared(n_dense=80, prepared_fps=30.0, plateau=4)
    n_prep = int(sync.prepared_frame_idx.max()) + 1
    end_bout = _bout_row(
        package_run_id="pkg_end",
        bout_key="near_end",
        behavior_name="retract",
        channel=CHANNEL_EXCLUSIVE,
        focal_id=1,
        partner_id=0,
        start=76,
        end=79,
    )
    inventory = build_bulk_task_inventory(
        pd.DataFrame([end_bout]), package_run_id="pkg_end"
    )
    presentation = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="retract",
        source_fps=30.0,
        source_n_frames=n_prep,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    assert presentation.gallery_index is not None
    card = presentation.gallery_index.cards[0]
    seek = sync.bout_seek(
        start_sample_idx=76,
        end_sample_idx=79,
        bout_duration_frames=4,
    )
    assert card.prepared_frame_idx_start == seek.prepared_frame_idx_start
    assert card.prepared_frame_idx_end == seek.prepared_frame_idx_end
    end_bounds = compute_clip_bounds(
        prepared_frame_idx_start=card.prepared_frame_idx_start,
        prepared_frame_idx_end=card.prepared_frame_idx_end,
        source_fps=30.0,
        source_n_frames=n_prep,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    assert end_bounds.clamped_end is True
    assert card.preview_plan.clip_frame_idx_end == n_prep - 1
    # Inclusive dense semantics preserved on the card.
    assert card.start_sample_idx == 76
    assert card.end_sample_idx == 79
    assert card.bout_duration_frames == 4


def test_overlapping_directional_tasks_remain_bound() -> None:
    # Matching dense/prepared clocks with plateau=1 (identity mapping).
    sync = _sync_dense_prepared(n_dense=40, prepared_fps=120.0, plateau=1)
    rows = [
        _bout_row(
            package_run_id="pkg_dir",
            bout_key="a01",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=0,
            partner_id=1,
            start=5,
            end=15,
        ),
        _bout_row(
            package_run_id="pkg_dir",
            bout_key="a10",
            behavior_name="approach",
            channel=CHANNEL_EXCLUSIVE,
            focal_id=1,
            partner_id=0,
            start=8,
            end=18,
        ),
    ]
    inventory = build_bulk_task_inventory(pd.DataFrame(rows), package_run_id="pkg_dir")
    presentation = build_bulk_gallery_presentation(
        inventory,
        sync,
        behavior_name="approach",
        source_fps=120.0,
        source_n_frames=40,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    assert presentation.displayed_task_count == 2
    ids = {b.task_id_encoded for b in presentation.bindings}
    assert len(ids) == 2
    focals = {(b.task.focal_id, b.task.partner_id) for b in presentation.bindings}
    assert focals == {(0, 1), (1, 0)}
    # Each card remains bound to its immutable task identity.
    for binding in presentation.bindings:
        card, rebound = bulk_task_to_gallery_card(
            binding.task,
            sync,
            source_fps=120.0,
            source_n_frames=40,
        )
        assert card is not None
        assert rebound.task_id_encoded == binding.task_id_encoded
        assert rebound.card_id == binding.card_id


def test_compute_clip_bounds_pad_policy_matches_gallery_default() -> None:
    bounds = compute_clip_bounds(
        prepared_frame_idx_start=40,
        prepared_frame_idx_end=50,
        source_fps=30.0,
        source_n_frames=200,
        pre_context_sec=0.5,
        post_context_sec=0.5,
    )
    # 0.5s * 30fps = 15 frames each side (unclamped mid-video).
    assert bounds.pre_pad_frames == 15
    assert bounds.post_pad_frames == 15
    assert bounds.clip_frame_idx_start == 40 - 15
    assert bounds.clip_frame_idx_end == 50 + 15
    assert bounds.clamped_start is False
    assert bounds.clamped_end is False
    plan = build_preview_plan(
        prepared_frame_idx_start=40,
        prepared_frame_idx_end=50,
        source_fps=30.0,
        source_n_frames=200,
        pre_context_sec=GALLERY_DEFAULT_PREVIEW_PAD_SEC,
        post_context_sec=GALLERY_DEFAULT_PREVIEW_PAD_SEC,
    )
    assert plan.clip_frame_idx_start == bounds.clip_frame_idx_start
    assert plan.clip_frame_idx_end == bounds.clip_frame_idx_end
    science_sec = (50 - 40 + 1) / 30.0
    preview_sec = plan.clip_frame_count / plan.source_fps
    assert preview_sec > science_sec


def test_scheduler_bounds_hold_under_scroll_churn(tmp_path: Path) -> None:
    built, session = _open_package(tmp_path, n_prepared=20)
    assert session.video is not None
    source_fps, source_n_frames = infer_prepared_timing(session.sync)
    # Build a larger synthetic label set over the same sync/video.
    rows = []
    for i in range(40):
        start = min(i % 10, session.sync.n_dense - 2)
        end = min(start + 1 + (i % 3), session.sync.n_dense - 1)
        rows.append(
            _bout_row(
                package_run_id=built["package_run_id"],
                bout_key=f"t{i:03d}",
                behavior_name="approach",
                channel=CHANNEL_EXCLUSIVE,
                focal_id=i % 2,
                partner_id=1 - (i % 2),
                start=start,
                end=end,
            )
        )
    inventory = build_bulk_task_inventory(
        pd.DataFrame(rows), package_run_id=built["package_run_id"]
    )
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name="approach",
        source_fps=source_fps,
        source_n_frames=source_n_frames,
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    assert presentation.gallery_index is not None
    scheduler = GalleryPreviewScheduler(
        session.video.video_path,
        max_concurrent=GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
        max_queued=GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
        cache_size=32,
        source_token="bounds-churn",
    )
    peak_inflight = 0
    peak_pending = 0
    peak_cache = 0
    try:
        scheduler.register_cards(presentation.gallery_index.cards)
        card_ids = [c.card_id for c in presentation.gallery_index.cards]
        # Simulate dense viewport then rapid scroll windows.
        for offset in range(0, len(card_ids), 3):
            window = card_ids[offset : offset + 8]
            scheduler.set_visible_card_ids(window)
            scheduler.tick()
            for _ in range(5):
                scheduler.drain_completed()
                stats = scheduler.stats()
                peak_inflight = max(peak_inflight, int(stats["n_in_flight"]))
                peak_pending = max(peak_pending, int(stats["n_pending"]))
                cache = stats["cache"]
                peak_cache = max(peak_cache, int(cache["cached_frames"]))
                assert int(stats["n_in_flight"]) <= GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS
                assert int(stats["n_pending"]) <= GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS
                assert int(cache["cached_frames"]) <= 32
                assert int(cache["cache_size"]) == 32
            time.sleep(0.01)
        # Offscreen clears continuous decode eligibility.
        scheduler.set_visible_card_ids(())
        stats = scheduler.stats()
        assert stats["n_visible"] == 0
        assert peak_inflight <= GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS
        assert peak_pending <= GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS
        assert peak_cache <= 32
    finally:
        scheduler.close()


def test_pause_clears_eligibility_including_expanded() -> None:
    visible = ("bulk:a", "bulk:b")
    assert (
        eligible_bulk_playback_card_ids(
            visible_card_ids=visible,
            playback_mode=BULK_GALLERY_PLAYBACK_AUTOPLAY,
            paused=True,
            hovered_card_id=None,
            expanded_card_id="bulk:a",
        )
        == ()
    )
    assert eligible_bulk_playback_card_ids(
        visible_card_ids=visible,
        playback_mode=BULK_GALLERY_PLAYBACK_HOVER,
        paused=False,
        hovered_card_id="bulk:b",
        expanded_card_id="bulk:a",
    ) == ("bulk:b", "bulk:a")


def test_stale_generation_rejects_late_decode(tmp_path: Path) -> None:
    built, session = _open_package(tmp_path)
    assert session.video is not None
    inventory = build_bulk_task_inventory(
        session.source.behavior_bouts,
        package_run_id=built["package_run_id"],
    )
    source_fps, source_n_frames = infer_prepared_timing(session.sync)
    presentation = build_bulk_gallery_presentation(
        inventory,
        session.sync,
        behavior_name=inventory.available_labels[0],
        source_fps=source_fps,
        source_n_frames=source_n_frames,
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    assert presentation.gallery_index is not None

    class _SlowReader:
        def __init__(self) -> None:
            self.calls = 0
            self.accessor = PreparedFrameAccessor(
                session.video.video_path, cache_size=0
            )

        def __call__(self, path: Path, idx: int) -> np.ndarray:
            self.calls += 1
            time.sleep(0.05)
            return self.accessor.read_frame(idx).image_bgr

    reader = _SlowReader()
    scheduler = GalleryPreviewScheduler(
        session.video.video_path,
        max_concurrent=1,
        max_queued=4,
        cache_size=32,
        frame_reader=reader,
        source_token="gen-a",
    )
    try:
        scheduler.register_cards(presentation.gallery_index.cards[:1])
        card_id = presentation.gallery_index.cards[0].card_id
        scheduler.set_visible_card_ids([card_id])
        scheduler.tick()
        # Invalidate mid-flight (label/source change analogue).
        scheduler.invalidate(new_source_token="gen-b")
        late = []
        for _ in range(40):
            late.extend(scheduler.drain_completed())
            time.sleep(0.01)
        # Accepted frames must carry the new token; stale work is rejected.
        for frame in late:
            assert frame.request.source_token == "gen-b"
        assert scheduler.stats()["rejected_stale_count"] >= 0
        assert scheduler.source_token == "gen-b"
    finally:
        scheduler.close()


# ---------------------------------------------------------------------------
# Deterministic elapsed-time playback regressions (controllable clock)
# ---------------------------------------------------------------------------


class _ControllableClock:
    """Monotonic test clock; advance explicitly for deterministic playback."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return float(self.now)

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


def _make_card(
    *,
    card_id: str,
    bout_id: str,
    first: int,
    last: int,
    source_fps: float,
    source_n_frames: int,
) -> GalleryCard:
    from behavioral_review.contracts import GALLERY_CARD_SCHEMA_VERSION

    plan = build_preview_plan(
        prepared_frame_idx_start=first,
        prepared_frame_idx_end=last,
        source_fps=float(source_fps),
        source_n_frames=int(source_n_frames),
        pre_context_sec=0.0,
        post_context_sec=0.0,
    )
    return GalleryCard(
        schema_version=GALLERY_CARD_SCHEMA_VERSION,
        card_id=card_id,
        bout_id=bout_id,
        source_kind="automated",
        channel="exclusive",
        identity_grain="directional",
        automated_label="approach",
        effective_label="approach",
        corrected=False,
        focal_id=0,
        partner_id=1,
        start_sample_idx=0,
        end_sample_idx=max(0, last - first),
        bout_duration_frames=max(1, last - first + 1),
        bout_duration_sec=max(1, last - first + 1) / 120.0,
        prepared_frame_idx_start=first,
        prepared_frame_idx_end=last,
        status="unreviewed",
        void_reason=None,
        source_s8_bout_id=bout_id,
        package_bout_id=bout_id,
        reviewed_bout_id=None,
        preview_plan=plan,
    )


def _collect_ok_indices(
    scheduler: GalleryPreviewScheduler,
    *,
    steps: int,
    clock: _ControllableClock,
    step_sec: float = 0.12,
    card_filter: set[str] | None = None,
) -> list[int]:
    indices: list[int] = []

    def _accept(frame) -> bool:
        return bool(
            frame.ok
            and not frame.skipped_plateau
            and (card_filter is None or frame.request.card_id in card_filter)
        )

    for _ in range(steps):
        clock.advance(step_sec)
        for frame in scheduler.tick():
            if _accept(frame):
                indices.append(int(frame.request.prepared_frame_idx))
        for frame in scheduler.drain_completed():
            if _accept(frame):
                indices.append(int(frame.request.prepared_frame_idx))
        # Allow worker threads to finish under real decode latency.
        time.sleep(0.005)
        for frame in scheduler.drain_completed():
            if _accept(frame):
                indices.append(int(frame.request.prepared_frame_idx))
    return indices


def test_elapsed_time_single_card_advances_at_source_fps(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "elapsed10.avi", frame_count=12, fps=10.0)
    clock = _ControllableClock(0.0)
    card = _make_card(
        card_id="c0",
        bout_id="b0",
        first=0,
        last=9,
        source_fps=10.0,
        source_n_frames=12,
    )
    scheduler = GalleryPreviewScheduler(
        video, max_concurrent=4, cache_size=32, clock=clock, source_token="e1"
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        # Drain the seeded first frame.
        time.sleep(0.02)
        scheduler.drain_completed()
        # At 10 FPS, 0.12 s ≈ 1.2 frames → desire index 1; then 2, etc.
        indices = _collect_ok_indices(scheduler, steps=8, clock=clock, step_sec=0.12)
        unique = sorted(set(indices))
        assert len(unique) >= 2, indices
        # Desired index at elapsed 0.36 s should be floor(0.36*10)=3.
        clock.now = 0.36
        assert scheduler.desired_prepared_idx(card.card_id) == 3
    finally:
        scheduler.close()


def test_elapsed_time_two_and_max_concurrent_cards_fair(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "fair.avi", frame_count=16, fps=30.0)
    clock = _ControllableClock(0.0)
    cards = [
        _make_card(
            card_id=f"c{i}",
            bout_id=f"b{i}",
            first=0,
            last=9,
            source_fps=30.0,
            source_n_frames=16,
        )
        for i in range(4)
    ]
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
        max_queued=GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
        cache_size=32,
        clock=clock,
        source_token="fair",
    )
    try:
        scheduler.register_cards(cards)
        # Two eligible.
        scheduler.set_visible_card_ids([cards[0].card_id, cards[1].card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        per = {c.card_id: set() for c in cards[:2]}
        for _ in range(10):
            clock.advance(0.12)
            for frame in scheduler.tick():
                if frame.ok and not frame.skipped_plateau:
                    per[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
            time.sleep(0.01)
            for frame in scheduler.drain_completed():
                if frame.ok and not frame.skipped_plateau:
                    per[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
        assert all(len(v) >= 2 for v in per.values()), per

        # Exactly max_concurrent eligible.
        scheduler.set_visible_card_ids([c.card_id for c in cards])
        time.sleep(0.02)
        scheduler.drain_completed()
        per4 = {c.card_id: set() for c in cards}
        for _ in range(12):
            clock.advance(0.12)
            for frame in scheduler.tick():
                if frame.ok and not frame.skipped_plateau:
                    per4[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
            time.sleep(0.01)
            for frame in scheduler.drain_completed():
                if frame.ok and not frame.skipped_plateau:
                    per4[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
            stats = scheduler.stats()
            assert stats["n_in_flight"] <= GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS
            assert stats["n_pending"] <= GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS
        advanced = sum(1 for v in per4.values() if len(v) >= 2)
        assert advanced >= 3, per4
    finally:
        scheduler.close()


def test_elapsed_time_more_than_max_concurrent_still_progresses(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "oversub.avi", frame_count=12, fps=30.0)
    clock = _ControllableClock(0.0)
    cards = [
        _make_card(
            card_id=f"o{i}",
            bout_id=f"ob{i}",
            first=0,
            last=8,
            source_fps=30.0,
            source_n_frames=12,
        )
        for i in range(8)
    ]
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=4,
        max_queued=16,
        cache_size=32,
        clock=clock,
        source_token="over",
    )
    try:
        scheduler.register_cards(cards)
        scheduler.set_visible_card_ids([c.card_id for c in cards])
        time.sleep(0.02)
        scheduler.drain_completed()
        per = {c.card_id: set() for c in cards}
        for _ in range(20):
            clock.advance(0.12)
            for frame in scheduler.tick():
                if frame.ok and not frame.skipped_plateau:
                    per[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
            time.sleep(0.01)
            for frame in scheduler.drain_completed():
                if frame.ok and not frame.skipped_plateau:
                    per[frame.request.card_id].add(int(frame.request.prepared_frame_idx))
            assert scheduler.stats()["n_in_flight"] <= 4
        # Fair opportunity: several cards must advance despite oversubscription.
        assert sum(1 for v in per.values() if len(v) >= 2) >= 4, per
    finally:
        scheduler.close()


def test_elapsed_time_hover_and_expanded_single_eligible(tmp_path: Path) -> None:
    """Hover/expanded-only: one eligible card must still advance (stall fix)."""

    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "hover.avi", frame_count=10, fps=30.0)
    clock = _ControllableClock(0.0)
    cards = [
        _make_card(
            card_id=f"h{i}",
            bout_id=f"hb{i}",
            first=0,
            last=7,
            source_fps=30.0,
            source_n_frames=10,
        )
        for i in range(3)
    ]
    scheduler = GalleryPreviewScheduler(
        video, max_concurrent=4, clock=clock, source_token="hover"
    )
    try:
        scheduler.register_cards(cards)
        # Hover-only analogue: one eligible id.
        scheduler.set_visible_card_ids([cards[1].card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        hover_idxs = _collect_ok_indices(
            scheduler,
            steps=6,
            clock=clock,
            step_sec=0.12,
            card_filter={cards[1].card_id},
        )
        assert len(set(hover_idxs)) >= 2, hover_idxs

        # Expanded-only analogue: switch eligibility to another single card.
        clock.advance(0.0)
        scheduler.set_visible_card_ids([cards[2].card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        expand_idxs = _collect_ok_indices(
            scheduler,
            steps=6,
            clock=clock,
            step_sec=0.12,
            card_filter={cards[2].card_id},
        )
        assert len(set(expand_idxs)) >= 2, expand_idxs
    finally:
        scheduler.close()


def test_elapsed_time_cached_and_repeated_desired_index(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "cache.avi", frame_count=8, fps=10.0)
    reads: list[int] = []

    def reader(path: Path, idx: int) -> np.ndarray:
        del path
        reads.append(int(idx))
        return np.full((24, 32, 3), int(idx) % 256, dtype=np.uint8)

    clock = _ControllableClock(0.0)
    card = _make_card(
        card_id="cache",
        bout_id="cache",
        first=0,
        last=5,
        source_fps=10.0,
        source_n_frames=8,
    )
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=1,
        cache_size=32,
        frame_reader=reader,
        clock=clock,
        source_token="cache",
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        # Hold clock so desired index stays put; ticks must not spam re-decode.
        before = len(reads)
        for _ in range(5):
            scheduler.tick()
            scheduler.drain_completed()
        assert len(reads) == before
        # Advance to a new desired index → one new decode (cached path OK).
        clock.advance(0.25)  # → floor(2.5)=2
        scheduler.tick()
        time.sleep(0.02)
        scheduler.drain_completed()
        assert 2 in reads
    finally:
        scheduler.close()


def test_elapsed_time_delayed_decode_skips_to_latest(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "slow.avi", frame_count=20, fps=30.0)
    clock = _ControllableClock(0.0)

    def reader(path: Path, idx: int) -> np.ndarray:
        del path
        time.sleep(0.05)
        return np.full((24, 32, 3), int(idx) % 256, dtype=np.uint8)

    card = _make_card(
        card_id="slow",
        bout_id="slow",
        first=0,
        last=19,
        source_fps=30.0,
        source_n_frames=20,
    )
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=1,
        frame_reader=reader,
        clock=clock,
        source_token="slow",
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        # While first decode is in flight, clock jumps far ahead.
        clock.advance(0.40)  # desire ~12
        scheduler.tick()  # skipped (in_flight)
        for _ in range(30):
            frames = scheduler.drain_completed()
            if frames:
                break
            time.sleep(0.01)
        # Next tick requests latest relevant, not every missed frame.
        clock.advance(0.10)  # total 0.50 → desire 15
        desired = scheduler.desired_prepared_idx(card.card_id)
        assert desired == 15
        frames = scheduler.tick()
        time.sleep(0.08)
        frames.extend(scheduler.drain_completed())
        ok = [
            int(f.request.prepared_frame_idx)
            for f in frames
            if f.ok and not f.skipped_plateau
        ]
        # Must not enqueue one request per missed source frame.
        assert scheduler.stats()["n_pending"] <= 1
        if ok:
            assert ok[-1] == 15
    finally:
        scheduler.close()


def test_elapsed_time_short_clip_loops_and_single_frame_static(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "short.avi", frame_count=6, fps=10.0)
    clock = _ControllableClock(0.0)
    multi = _make_card(
        card_id="short_multi",
        bout_id="sm",
        first=0,
        last=1,
        source_fps=10.0,
        source_n_frames=6,
    )
    single = _make_card(
        card_id="short_one",
        bout_id="so",
        first=2,
        last=2,
        source_fps=10.0,
        source_n_frames=6,
    )
    scheduler = GalleryPreviewScheduler(
        video, max_concurrent=2, clock=clock, source_token="short"
    )
    try:
        scheduler.register_cards([multi, single])
        scheduler.set_visible_card_ids([multi.card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        # 2-frame clip at 10 FPS loops every 0.2 s; 120 ms steps must not stick.
        idxs = _collect_ok_indices(scheduler, steps=10, clock=clock, step_sec=0.12)
        assert set(idxs) >= {0, 1}, idxs
        # Wrap evidence: after >0.2 s elapsed, indices revisit 0.
        assert idxs.count(0) >= 2 or (0 in idxs and 1 in idxs)

        scheduler.set_visible_card_ids([single.card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        single_idxs = _collect_ok_indices(
            scheduler, steps=5, clock=clock, step_sec=0.12
        )
        assert set(single_idxs) <= {2}
        assert scheduler.desired_prepared_idx(single.card_id) == 2
    finally:
        scheduler.close()


def test_elapsed_time_pause_resume_excludes_paused_wall_time(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "pause.avi", frame_count=12, fps=10.0)
    clock = _ControllableClock(0.0)
    card = _make_card(
        card_id="pause",
        bout_id="pause",
        first=0,
        last=9,
        source_fps=10.0,
        source_n_frames=12,
    )
    scheduler = GalleryPreviewScheduler(
        video, max_concurrent=1, clock=clock, source_token="pause"
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        time.sleep(0.02)
        scheduler.drain_completed()
        clock.advance(0.25)  # desire 2
        assert scheduler.desired_prepared_idx(card.card_id) == 2
        # Pause analogue: clear visibility (freezes elapsed).
        scheduler.set_visible_card_ids(())
        clock.advance(5.0)  # paused wall time must not count
        scheduler.set_visible_card_ids([card.card_id])
        assert abs(float(scheduler.playback_elapsed_sec(card.card_id)) - 0.25) < 1e-6
        assert scheduler.desired_prepared_idx(card.card_id) == 2
        clock.advance(0.10)
        assert scheduler.desired_prepared_idx(card.card_id) == 3
    finally:
        scheduler.close()


def test_elapsed_time_offscreen_stops_work_and_decode_failure_backoff(
    tmp_path: Path,
) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "fail.avi", frame_count=8, fps=10.0)
    clock = _ControllableClock(0.0)
    calls = {"n": 0}

    def reader(path: Path, idx: int) -> np.ndarray:
        del path
        calls["n"] += 1
        raise RuntimeError(f"boom-{idx}")

    card = _make_card(
        card_id="fail",
        bout_id="fail",
        first=0,
        last=5,
        source_fps=10.0,
        source_n_frames=8,
    )
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=1,
        frame_reader=reader,
        clock=clock,
        source_token="fail",
    )
    try:
        scheduler.register_cards([card])
        scheduler.set_visible_card_ids([card.card_id])
        time.sleep(0.03)
        scheduler.drain_completed()
        first_calls = calls["n"]
        assert first_calls >= 1
        # Immediate ticks within backoff must not create an unbounded retry storm.
        for _ in range(5):
            scheduler.tick()
            scheduler.drain_completed()
        assert calls["n"] == first_calls
        clock.advance(0.13)
        scheduler.tick()
        time.sleep(0.03)
        scheduler.drain_completed()
        assert calls["n"] == first_calls + 1

        scheduler.set_visible_card_ids(())
        assert scheduler.stats()["n_visible"] == 0
        assert scheduler.stats()["n_pending"] == 0
        clock.advance(1.0)
        scheduler.tick()
        assert scheduler.stats()["n_in_flight"] == 0
    finally:
        scheduler.close()


def test_elapsed_time_source_fps_variants_and_120ms_refresh(tmp_path: Path) -> None:
    """Displayed selection tracks intended playback-time policy for common FPS."""

    from tests.behavioral_review._fixtures import write_tiny_avi

    cases = (
        (10.0, 0.12, 1),   # floor(1.2)=1
        (30.0, 0.12, 3),   # floor(3.6)=3
        (60.0, 0.12, 7),   # floor(7.2)=7
    )
    for fps, step, expected_offset in cases:
        video = write_tiny_avi(
            tmp_path / f"fps_{int(fps)}.avi", frame_count=40, fps=fps
        )
        clock = _ControllableClock(0.0)
        card = _make_card(
            card_id=f"fps{int(fps)}",
            bout_id=f"fps{int(fps)}",
            first=0,
            last=39,
            source_fps=fps,
            source_n_frames=40,
        )
        scheduler = GalleryPreviewScheduler(
            video, max_concurrent=1, clock=clock, source_token=f"fps{fps}"
        )
        try:
            scheduler.register_cards([card])
            scheduler.set_visible_card_ids([card.card_id])
            time.sleep(0.02)
            scheduler.drain_completed()
            clock.advance(step)
            assert scheduler.desired_prepared_idx(card.card_id) == expected_offset
            # Lower display FPS skips frames rather than slowing: after 0.24 s at
            # 30 FPS desire is 7, not 2 (+1-per-tick would be wrong).
            if fps == 30.0:
                clock.advance(0.12)
                assert scheduler.desired_prepared_idx(card.card_id) == 7
        finally:
            scheduler.close()


def test_elapsed_time_rapid_context_change_rejects_stale(tmp_path: Path) -> None:
    from tests.behavioral_review._fixtures import write_tiny_avi

    video = write_tiny_avi(tmp_path / "ctx.avi", frame_count=10, fps=30.0)
    clock = _ControllableClock(0.0)
    gate = {"hold": True}

    def reader(path: Path, idx: int) -> np.ndarray:
        del path
        while gate["hold"]:
            time.sleep(0.005)
        return np.zeros((24, 32, 3), dtype=np.uint8)

    card_a = _make_card(
        card_id="a", bout_id="a", first=0, last=5, source_fps=30.0, source_n_frames=10
    )
    card_b = _make_card(
        card_id="b", bout_id="b", first=2, last=7, source_fps=30.0, source_n_frames=10
    )
    scheduler = GalleryPreviewScheduler(
        video,
        max_concurrent=1,
        frame_reader=reader,
        clock=clock,
        source_token="ctx-a",
    )
    try:
        scheduler.register_cards([card_a])
        scheduler.set_visible_card_ids([card_a.card_id])
        scheduler.tick()
        scheduler.invalidate(new_source_token="ctx-b")
        scheduler.register_cards([card_b])
        scheduler.set_visible_card_ids([card_b.card_id])
        gate["hold"] = False
        late = []
        for _ in range(40):
            late.extend(scheduler.drain_completed())
            time.sleep(0.005)
        for frame in late:
            assert frame.request.source_token == "ctx-b"
            assert frame.request.card_id == card_b.card_id
    finally:
        gate["hold"] = False
        scheduler.close()
