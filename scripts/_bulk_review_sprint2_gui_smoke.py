"""Programmatic GUI smoke for S10 Bulk Review Sprint 2 (Animated Label Gallery).

Evidence class: programmatic GUI smoke (offscreen Qt by default).
This is NOT laboratory acceptance and does NOT claim visible human playback
verification unless QT_QPA_PLATFORM is unset and an operator observes the window.

Synthetic eligibility patches are used only for disposable mini fixtures and are
disclosed below. Scientific source artifacts are not modified.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Default to offscreen unless the operator explicitly wants a visible window.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402
from tests.behavioral_review.test_bulk_review_1a import _bout_row  # noqa: E402
from tests.ui.test_behavioral_review_gui import (  # noqa: E402
    _controller_with_package,
)

from behavioral_review.bulk_gallery import build_bulk_gallery_presentation  # noqa: E402
from behavioral_review.bulk_tasks import build_bulk_task_inventory  # noqa: E402
from behavioral_review.contracts import (  # noqa: E402
    CHANNEL_EXCLUSIVE,
    GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
    GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
    GALLERY_DEFAULT_PREVIEW_PAD_SEC,
)
from behavioral_review.sync import SyncMap  # noqa: E402
from ui.controllers.behavioral_review_controller import (  # noqa: E402
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
    VIEW_MODE_TIMELINE,
)
from ui.pages.behavioral_review_page import (  # noqa: E402
    _GALLERY_PREVIEW_TICK_MS,
    BehavioralReviewPage,
)
from ui.widgets.bulk_label_gallery_view import BulkLabelGalleryView  # noqa: E402


def _synthetic_sync(n: int) -> SyncMap:
    rows = []
    for i in range(n):
        t = i / 120.0
        rows.append(
            {
                "schema_version": "results_package_sync_index_v1",
                "sample_idx": i,
                "dense_frame_idx": i,
                "time_sec": t,
                "prepared_frame_idx": i,
                "prepared_time_sec": t,
                "is_exact_source_sample": True,
                "timing_residual_sec": 0.0,
            }
        )
    return SyncMap.from_sync_index(pd.DataFrame(rows))


def _measure_qt_scalability(app: QApplication) -> list[dict[str, float | int]]:
    """Offscreen widget/layout timings for selected-label card counts."""

    sync = _synthetic_sync(max(240, 1000 * 2 + 10))
    view = BulkLabelGalleryView()
    window = QMainWindow()
    window.setCentralWidget(view)
    window.resize(1100, 800)
    window.show()
    app.processEvents()
    rows_out: list[dict[str, float | int]] = []
    for n in (20, 100, 500, 1000):
        rows = []
        for i in range(n):
            start = i * 2
            end = start + (i % 5)
            rows.append(
                _bout_row(
                    package_run_id="pkg_smoke_scale",
                    bout_key=f"t{i:04d}",
                    behavior_name="approach",
                    channel=CHANNEL_EXCLUSIVE,
                    focal_id=i % 2,
                    partner_id=1 - (i % 2),
                    start=start,
                    end=end,
                )
            )
        inventory = build_bulk_task_inventory(
            pd.DataFrame(rows), package_run_id="pkg_smoke_scale"
        )
        t0 = time.perf_counter()
        presentation = build_bulk_gallery_presentation(
            inventory,
            sync,
            behavior_name="approach",
            pre_context_sec=0.0,
            post_context_sec=0.0,
        )
        model_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        view.set_presentation(presentation)
        app.processEvents()
        widget_ms = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        view.set_columns(2)
        app.processEvents()
        density_ms = (time.perf_counter() - t2) * 1000.0
        view.set_columns(3)
        bar = view.scroll.verticalScrollBar()
        # scroll_ms = aggregate wall time of scrollbar setValue + one
        # processEvents drain (layout/widget updates + queued events). It is
        # NOT isolated GUI-thread blocking, media scheduling, or a pure
        # event-loop lag probe.
        t3 = time.perf_counter()
        bar.setValue(min(bar.maximum(), max(1, bar.maximum() // 2)))
        app.processEvents()
        scroll_ms = (time.perf_counter() - t3) * 1000.0
        # Separate responsiveness probe: time to drain an already-queued
        # empty processEvents after scroll (event-loop turnaround).
        t4 = time.perf_counter()
        app.processEvents()
        event_loop_ms = (time.perf_counter() - t4) * 1000.0
        # Repeated scroll churn: sustained stalls vs occasional construction cost.
        churn_ms: list[float] = []
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0, 0.0):
            target = int(bar.maximum() * frac)
            tc = time.perf_counter()
            bar.setValue(target)
            app.processEvents()
            churn_ms.append((time.perf_counter() - tc) * 1000.0)
        rows_out.append(
            {
                "n_selected_label_cards": n,
                "card_model_ms": round(model_ms, 2),
                "qt_widget_ms": round(widget_ms, 2),
                "density_change_ms": round(density_ms, 2),
                "scroll_ms": round(scroll_ms, 2),
                "scroll_ms_meaning": (
                    "aggregate_setValue_plus_one_processEvents_wall_ms"
                ),
                "event_loop_turnaround_ms": round(event_loop_ms, 2),
                "scroll_churn_ms": [round(x, 2) for x in churn_ms],
                "scroll_churn_max_ms": round(max(churn_ms) if churn_ms else 0.0, 2),
                "cards_created": len(view._cards),  # noqa: SLF001
            }
        )
    window.close()
    app.processEvents()
    return rows_out


def main() -> int:
    app = QApplication.instance() or QApplication([])
    evidence: dict[str, object] = {
        "evidence_class": (
            "programmatic_gui_smoke"
            if os.environ.get("QT_QPA_PLATFORM") == "offscreen"
            else "actual_visible_gui_observation_attempt"
        ),
        "laboratory_acceptance": False,
        "eligibility": {
            "fixture": "build_mini_review_package disposable",
            "genuine_eligibility": False,
            "synthetic_eligibility_patch": True,
            "disclosure": (
                "_controller_with_package forces currently_eligible=True for "
                "mini fixtures; scientific artifacts are not rewritten."
            ),
        },
        "steps": [],
        "resource_bounds": {
            "max_concurrent_decode_jobs": GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS,
            "max_queued_work": GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS,
            "scheduler_frame_cache_default": 32,
            "gallery_tick_ms": _GALLERY_PREVIEW_TICK_MS,
            "preview_pad_sec": GALLERY_DEFAULT_PREVIEW_PAD_SEC,
            "preview_frame_rate_policy": (
                "Elapsed-time playback: monotonic clock maps clip position via "
                "prepared-video source_fps; 120 ms timer only samples/displays. "
                "Lower display refresh skips source frames rather than slowing. "
                "Expanded inspection uses the same shared scheduler policy."
            ),
        },
        "playback_measurements": {},
        "qt_scalability_offscreen": [],
        "scroll_ms_definition": {
            "measures": (
                "Aggregate wall duration of scrollbar setValue + one "
                "QApplication.processEvents() drain"
            ),
            "includes": [
                "widget/layout update work triggered by the scroll",
                "queued event-loop processing during that drain",
            ],
            "does_not_isolate": [
                "pure GUI-thread blocking exclusive of other work",
                "media/decode scheduling cost",
                "sustained interaction lag across many scrolls",
            ],
            "supplemental_probes": [
                "event_loop_turnaround_ms",
                "scroll_churn_ms",
            ],
        },
    }

    evidence["qt_scalability_offscreen"] = _measure_qt_scalability(app)

    with tempfile.TemporaryDirectory(prefix="bulk_s2_smoke_") as tmp:
        tmp_path = Path(tmp)
        controller, built = _controller_with_package(tmp_path, n_prepared=20)
        evidence["fixture_package_run_id"] = built["package_run_id"]
        evidence["eligibility"]["session_root"] = str(built["session_root"])

        page = BehavioralReviewPage(controller=controller)
        window = QMainWindow()
        window.setCentralWidget(page)
        window.resize(1100, 800)
        window.show()
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append("open_s10_page")

        assert controller.state.editing_session is not None
        evidence["steps"].append("select_usable_source")

        t0 = time.perf_counter()
        controller.set_view_mode(VIEW_MODE_BULK)
        page.refresh_from_state()
        app.processEvents()
        enter_ms = (time.perf_counter() - t0) * 1000.0
        presentation = controller.state.bulk_presentation
        assert presentation is not None
        evidence["steps"].append("enter_bulk_review")
        evidence["inventory_n_tasks"] = presentation.inventory.n_tasks
        evidence["available_labels"] = list(presentation.available_labels)
        evidence["enter_bulk_ms"] = round(enter_ms, 2)

        label = presentation.behavior_name
        assert label
        controller.set_bulk_behavior(label)
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append(f"select_label:{label}")
        evidence["label_task_count"] = presentation.label_task_count

        visible = list(page.bulk_gallery_view.visible_card_ids())
        controller.set_gallery_visible_cards(visible)
        page._start_gallery_previews()  # noqa: SLF001

        distinct_indices: list[int] = []
        tick_wall: list[float] = []
        per_card_indices: dict[str, list[int]] = {}
        t_first = None
        t_loop_start = time.perf_counter()
        # Sample near the production 120 ms refresh so elapsed-time mapping can
        # advance multi-frame clips under real monotonic time.
        for _ in range(24):
            t_tick = time.perf_counter()
            frames = controller.tick_gallery_previews()
            app.processEvents()
            for frame in frames:
                if frame.ok and not frame.skipped_plateau:
                    idx = int(frame.request.prepared_frame_idx)
                    cid = str(frame.request.card_id)
                    per_card_indices.setdefault(cid, [])
                    if t_first is None:
                        t_first = time.perf_counter()
                    if not distinct_indices or distinct_indices[-1] != idx:
                        distinct_indices.append(idx)
                        tick_wall.append(t_tick - t_loop_start)
                    if (
                        not per_card_indices[cid]
                        or per_card_indices[cid][-1] != idx
                    ):
                        per_card_indices[cid].append(idx)
            time.sleep(_GALLERY_PREVIEW_TICK_MS / 1000.0)

        cards_with_motion = sum(
            1 for idxs in per_card_indices.values() if len(set(idxs)) >= 2
        )
        evidence["steps"].append("autoplay_visible_previews")
        evidence["visible_card_count"] = len(visible)
        evidence["time_to_first_preview_tick_observed"] = t_first is not None
        evidence["playback_measurements"] = {
            "timer_interval_ms": _GALLERY_PREVIEW_TICK_MS,
            "nominal_timer_hz": round(1000.0 / _GALLERY_PREVIEW_TICK_MS, 3),
            "distinct_prepared_indices_observed": distinct_indices[:24],
            "n_distinct_indices": len(set(distinct_indices)),
            "n_index_transitions": len(distinct_indices),
            "wall_times_sec_at_distinct_index": [round(x, 4) for x in tick_wall[:24]],
            "cards_with_multi_frame_motion": cards_with_motion,
            "per_card_distinct_counts": {
                cid: len(set(idxs)) for cid, idxs in per_card_indices.items()
            },
            "advance_policy": "elapsed_time_prepared_fps",
            "expanded_uses_same_sampling_rate": True,
            "animation_evidence": (
                "programmatic_distinct_prepared_indices"
                if len(set(distinct_indices)) >= 2
                else "insufficient_distinct_frames"
            ),
        }
        stats = controller.bulk_scheduler_stats()
        evidence["scheduler_stats_after_autoplay"] = stats
        evidence["observed_peak_bounds"] = {
            "n_in_flight": stats.get("n_in_flight"),
            "n_pending": stats.get("n_pending"),
            "cache_size": (stats.get("cache") or {}).get("cache_size"),
            "cached_frames": (stats.get("cache") or {}).get("cached_frames"),
        }

        page.bulk_gallery_view.scroll.verticalScrollBar().setValue(80)
        app.processEvents()
        evidence["steps"].append("scroll_additional_tasks")
        evidence["visible_after_scroll"] = list(
            page.bulk_gallery_view.visible_card_ids()
        )

        focals = presentation.available_focal_ids
        if focals:
            controller.set_bulk_focal_filter(int(focals[0]))
            page.refresh_from_state()
            app.processEvents()
            evidence["steps"].append(f"focal_filter:{focals[0]}")
            controller.set_bulk_focal_filter(None)
            page.refresh_from_state()

        controller.set_bulk_sort("duration_desc")
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append("sort_duration_desc")

        controller.set_bulk_columns(2)
        page.bulk_gallery_view.set_columns(2)
        app.processEvents()
        evidence["steps"].append("density_columns_2")

        controller.set_bulk_playback_paused(True)
        controller.set_gallery_visible_cards(
            list(page.bulk_gallery_view.visible_card_ids())
        )
        paused_frames = controller.tick_gallery_previews()
        evidence["steps"].append("pause_playback")
        evidence["frames_while_paused"] = len(paused_frames)
        controller.set_bulk_playback_paused(False)
        controller.set_gallery_visible_cards(
            list(page.bulk_gallery_view.visible_card_ids())
        )
        page._start_gallery_previews()  # noqa: SLF001
        evidence["steps"].append("resume_playback")

        controller.set_bulk_playback_mode("hover")
        page.refresh_from_state()
        hover_indices: list[int] = []
        if presentation.bindings:
            hover_id = presentation.bindings[0].card_id
            controller.set_bulk_hovered_card(hover_id)
            controller.set_gallery_visible_cards(
                list(page.bulk_gallery_view.visible_card_ids())
            )
            for _ in range(12):
                frames = controller.tick_gallery_previews()
                for frame in frames:
                    if (
                        frame.ok
                        and not frame.skipped_plateau
                        and frame.request.card_id == hover_id
                    ):
                        hover_indices.append(int(frame.request.prepared_frame_idx))
                app.processEvents()
                time.sleep(_GALLERY_PREVIEW_TICK_MS / 1000.0)
        evidence["steps"].append("hover_playback_mode")
        evidence["hover_distinct_indices"] = sorted(set(hover_indices))[:12]
        evidence["hover_animation_evidence"] = (
            "programmatic_distinct_prepared_indices"
            if len(set(hover_indices)) >= 2
            else "insufficient_distinct_frames"
        )

        if presentation.bindings:
            card_id = presentation.bindings[0].card_id
            page._bulk_expand_card(card_id)  # noqa: SLF001
            app.processEvents()
            expand_indices: list[int] = []
            for _ in range(12):
                frames = controller.tick_gallery_previews()
                for frame in frames:
                    if (
                        frame.ok
                        and not frame.skipped_plateau
                        and frame.request.card_id == card_id
                    ):
                        expand_indices.append(int(frame.request.prepared_frame_idx))
                app.processEvents()
                time.sleep(_GALLERY_PREVIEW_TICK_MS / 1000.0)
            evidence["steps"].append(f"expand:{card_id[:48]}")
            evidence["expanded_distinct_indices"] = sorted(set(expand_indices))[:12]
            evidence["expanded_animation_evidence"] = (
                "programmatic_distinct_prepared_indices"
                if len(set(expand_indices)) >= 2
                else "insufficient_distinct_frames"
            )
            page._close_bulk_expanded_dialog()  # noqa: SLF001
            evidence["steps"].append("close_expanded")

        # Pause/resume + loop wrap probes under elapsed-time policy.
        loop_indices: list[int] = []
        if presentation.bindings:
            controller.set_bulk_playback_mode("autoplay")
            controller.set_bulk_playback_paused(False)
            controller.set_gallery_visible_cards(
                [presentation.bindings[0].card_id]
            )
            for _ in range(20):
                frames = controller.tick_gallery_previews()
                for frame in frames:
                    if frame.ok and not frame.skipped_plateau:
                        loop_indices.append(int(frame.request.prepared_frame_idx))
                app.processEvents()
                time.sleep(_GALLERY_PREVIEW_TICK_MS / 1000.0)
        evidence["loop_probe_indices"] = loop_indices[:24]
        evidence["loop_wrap_suggested"] = (
            len(loop_indices) >= 2 and loop_indices[0] in loop_indices[1:]
        )

        other_labels = [
            lab for lab in presentation.available_labels if lab != label
        ]
        if other_labels:
            controller.set_bulk_behavior(other_labels[0])
            page.refresh_from_state()
            app.processEvents()
            evidence["steps"].append(f"change_label:{other_labels[0]}")

        controller.set_view_mode(VIEW_MODE_GALLERY)
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append("switch_detailed_gallery")
        controller.set_view_mode(VIEW_MODE_TIMELINE)
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append("switch_detailed_timeline")
        controller.set_view_mode(VIEW_MODE_BULK)
        page.refresh_from_state()
        app.processEvents()
        evidence["steps"].append("return_bulk_review")

        page.shutdown_gallery_surface()
        window.close()
        app.processEvents()
        evidence["steps"].append("close_page")
        evidence["read_only_ok"] = (
            controller.state.draft_open is False
            and controller.state.editing_active is False
        )
        evidence["visible_playback_visually_verified"] = False
        evidence["manual_visible_desktop_instructions"] = (
            "Unset QT_QPA_PLATFORM (or set to windows), run "
            "`python scripts/_bulk_review_sprint2_gui_smoke.py`, open Bulk Review, "
            "select a multi-bout label, and confirm looping preview frames change "
            "on visible cards. Do not treat eligibility-bypassed mini fixtures as "
            "laboratory acceptance."
        )
        evidence["notes"] = (
            "Offscreen smoke exercises workspace controls, scheduler ticks, and "
            "programmatic distinct prepared-frame indices. A static screenshot "
            "alone is not proof of working playback. Final laboratory acceptance "
            "remains Sprint 5."
        )

    out = ROOT / "docs" / "roadmap" / "_bulk_review_sprint2_gui_smoke_evidence.json"
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
