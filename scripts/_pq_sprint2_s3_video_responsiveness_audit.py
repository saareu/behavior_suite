"""Measure S3 async frame-request latency on the E-session prepared video.

This is a disposable audit harness for Product Quality Sprint 2. It does not
modify scientific artifacts. Compare against the Sprint 2 baseline numbers in
``docs/roadmap/product_quality_sprint_2_responsive_s3_video.md``.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtWidgets import QApplication

from ui.controllers.tracking_review_controller import TrackingReviewController
from ui.pages.tracking_review_page import TrackingReviewPage

SESSION = ROOT / "test_cases" / "E_full_session_integration"
RUN = (
    SESSION
    / "tracking_correction"
    / "current_lab_two_mouse_headstage_v1__20260919T181948"
)


def _wait_displayed(page: TrackingReviewPage, frame_idx: int, timeout_sec: float = 120.0) -> float:
    app = QApplication.instance()
    assert app is not None
    deadline = time.monotonic() + timeout_sec
    started = time.perf_counter()
    while time.monotonic() < deadline:
        app.processEvents()
        if (
            page.controller.displayed_frame_idx == frame_idx
            and not page.controller.frame_pending
        ):
            return time.perf_counter() - started
        time.sleep(0.001)
    raise TimeoutError(f"Timed out waiting for frame {frame_idx}")


def _ticks(duration_sec: float = 0.2) -> int:
    from PySide6.QtCore import QTimer

    app = QApplication.instance()
    assert app is not None
    count = [0]
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: count.__setitem__(0, count[0] + 1))
    timer.start()
    end = time.monotonic() + duration_sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.002)
    timer.stop()
    return count[0]


def main() -> int:
    if not RUN.is_dir():
        print(f"E-session run missing: {RUN}")
        return 2

    app = QApplication.instance() or QApplication([])
    controller = TrackingReviewController()
    page = TrackingReviewPage(controller)
    page.show()

    print(f"run={RUN}")
    tracemalloc.start()
    t0 = time.perf_counter()
    page.open_run(RUN)
    cold = _wait_displayed(page, 0)
    print(f"cold_request_to_display_frame0_sec={cold:.4f}")
    print(f"open_run_schedule_sec={time.perf_counter() - t0 - cold:.4f}")

    sequential: list[float] = []
    for frame_idx in range(1, 31):
        controller.set_frame(frame_idx)
        started = time.perf_counter()
        page._refresh_view()
        sequential.append(_wait_displayed(page, frame_idx))
        _ = started
    print(
        "sequential_request_to_display_ms="
        f"avg={statistics.mean(sequential)*1000:.1f} "
        f"min={min(sequential)*1000:.1f} max={max(sequential)*1000:.1f}"
    )

    # Hold a seek while pumping the GUI to measure event-loop responsiveness.
    gate_start = time.perf_counter()
    controller.set_frame(5000)
    page._refresh_view()
    ticks_during_seek = _ticks(0.25)
    seek_latency = _wait_displayed(page, 5000)
    print(f"seek_frame_5000_request_to_display_sec={seek_latency:.4f}")
    print(f"gui_timer_ticks_during_first_250ms_of_seek={ticks_during_seek}")
    print(f"seek_wall_including_tick_probe_sec={time.perf_counter() - gate_start:.4f}")

    random_seeks = [100, 8000, 2000, 15000, 500, 12000, 3000, 25000, 750, 18000]
    random_latencies: list[float] = []
    for frame_idx in random_seeks:
        if frame_idx >= controller.require_session().frame_count:
            continue
        controller.set_frame(frame_idx)
        page._refresh_view()
        random_latencies.append(_wait_displayed(page, frame_idx))
    if random_latencies:
        print(
            "random_seek_request_to_display_ms="
            f"avg={statistics.mean(random_latencies)*1000:.1f} "
            f"min={min(random_latencies)*1000:.1f} "
            f"max={max(random_latencies)*1000:.1f} n={len(random_latencies)}"
        )

    # Playback metrics — do NOT equate timer ticks with decoded/displayed frames.
    # - playhead_delta: scientific current_frame advance over the window
    # - displayed_index_delta: last successfully applied frame index delta
    #   (can jump across coalesced requests; NOT distinct images presented)
    # - decode/display throughput would require counting apply_frame_snapshot
    #   accepts; this harness reports playhead + displayed-index catch-up only.
    controller.set_frame(0)
    page._refresh_view()
    _wait_displayed(page, 0)
    playhead_before = controller.require_session().current_frame
    displayed_before = controller.displayed_frame_idx or 0
    applied_accepts = [0]

    def _count_applied(result: object) -> None:
        from ui.controllers.tracking_review_controller import FrameRenderSnapshot

        if isinstance(result, FrameRenderSnapshot) and result.error is None:
            # Count decoder completions that reach the GUI; stale rejects still
            # count as completed decode work, not as distinct display updates.
            applied_accepts[0] += 1

    page._frame_decoder.snapshot_ready.connect(_count_applied)
    page._start_playback()
    play_start = time.perf_counter()
    while time.perf_counter() - play_start < 2.0:
        app.processEvents()
        time.sleep(0.002)
    page._stop_playback()
    playhead_at_stop = controller.require_session().current_frame
    # Allow in-flight frame to settle for displayed-index catch-up.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and controller.frame_pending:
        app.processEvents()
        time.sleep(0.005)
    displayed_after = controller.displayed_frame_idx or displayed_before
    playhead_delta = max(0, playhead_at_stop - playhead_before)
    displayed_index_delta = max(0, displayed_after - displayed_before)
    print("playback_window_sec=2.00")
    print(f"playback_playhead_delta_frames={playhead_delta}")
    print(f"playback_playhead_advance_per_sec={playhead_delta / 2.0:.2f}")
    print(f"playback_decoder_snapshots_emitted={applied_accepts[0]}")
    print(f"playback_decoder_snapshots_per_sec={applied_accepts[0] / 2.0:.2f}")
    print(
        "playback_displayed_index_delta="
        f"{displayed_index_delta} "
        "(index catch-up only; coalesced skips are not distinct presents)"
    )
    print(
        "playback_displayed_index_delta_per_sec="
        f"{displayed_index_delta / 2.0:.2f} "
        "(NOT distinct frame images / sec)"
    )
    print(f"playback_playhead_frame_at_stop={playhead_at_stop}")
    print(f"playback_displayed_frame_after_catchup={displayed_after}")
    # Legacy misnamed line retained for log comparability; interpret as index delta.
    print(
        "legacy_misnamed_playback_delivered_fps="
        f"{displayed_index_delta / 2.0:.2f} "
        "(was reported as 119 FPS; means displayed-index catch-up rate, "
        "not decoded or distinctly presented frames)"
    )

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"tracemalloc_current_mib={current / (1024 * 1024):.2f}")
    print(f"tracemalloc_peak_mib={peak / (1024 * 1024):.2f}")

    page.close()
    page.deleteLater()
    app.processEvents()
    print("cleanup=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
