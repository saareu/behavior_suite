"""Programmatic offscreen Sprint 4 focal/crop Bulk Review smoke.

Evidence class: programmatic GUI smoke (not laboratory acceptance, not visible
desktop observation). Uses synthetic eligibility patches on disposable fixtures.
Pose lineage is typically unavailable on mini fixtures — fallback behavior is
exercised honestly and disclosed.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402
from tests.ui.test_bulk_review_sprint3_controller import (  # noqa: E402
    _review_controller,
)

from behavioral_review import (  # noqa: E402
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
)
from ui.controllers.behavioral_review_controller import VIEW_MODE_BULK  # noqa: E402
from ui.pages.behavioral_review_page import BehavioralReviewPage  # noqa: E402

_APPLICATION = QApplication.instance() or QApplication([])


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def main() -> int:
    evidence: dict = {
        "evidence_class": "programmatic_gui_smoke",
        "visible_desktop_observation": False,
        "laboratory_acceptance": False,
        "synthetic_eligibility_patch": True,
        "pose_lineage_disclosure": (
            "Mini Sprint fixtures typically lack S6→S4→S3 pose lineage; "
            "full-arena fallback and unavailable focal indicator are expected."
        ),
        "steps": [],
        "performance": {},
        "exit_notes": [],
    }
    out_path = ROOT / "docs" / "roadmap" / "_bulk_review_sprint4_gui_smoke_evidence.json"
    with tempfile.TemporaryDirectory(prefix="bulk_s4_smoke_") as tmp:
        tmp_path = Path(tmp)
        with _review_controller(tmp_path, rich=True) as (controller, built):
            page = BehavioralReviewPage(controller=controller)
            page.show()
            page.refresh_from_state()
            controller.set_view_mode(VIEW_MODE_BULK)
            page.refresh_from_state()
            evidence["steps"].append(
                {
                    "step": "enter_bulk_review",
                    "behavior": controller.state.bulk_behavior_name,
                    "displayed": (
                        controller.state.bulk_presentation.displayed_task_count
                        if controller.state.bulk_presentation
                        else 0
                    ),
                }
            )

            # Prefer a behavior with multiple directional tasks when present.
            inventory = controller.state.bulk_inventory
            if inventory is not None:
                for label in inventory.available_labels:
                    tasks = inventory.by_label(label)
                    focals = {t.focal_id for t in tasks}
                    if len(tasks) >= 2 and len(focals) >= 2:
                        controller.set_bulk_behavior(label)
                        page.refresh_from_state()
                        evidence["steps"].append(
                            {
                                "step": "select_multi_directional_behavior",
                                "behavior": label,
                                "task_count": len(tasks),
                                "focal_ids": sorted(focals),
                            }
                        )
                        break

            modes = [
                (BULK_VIEW_MODE_FULL_ARENA, False, "full_arena_no_overlay"),
                (BULK_VIEW_MODE_FULL_ARENA, True, "full_arena_with_focal"),
                (BULK_VIEW_MODE_FOCUSED_CROP, True, "crop_with_focal"),
                (BULK_VIEW_MODE_FOCUSED_CROP, False, "crop_without_focal"),
            ]
            for view_mode, show_focal, name in modes:
                t0 = time.perf_counter()
                controller.set_bulk_viewing_mode(view_mode)
                controller.set_bulk_show_focal_indicator(show_focal)
                page.refresh_from_state()
                evidence["steps"].append(
                    {
                        "step": name,
                        "viewing_mode": controller.state.bulk_viewing_mode,
                        "show_focal": controller.state.bulk_show_focal_indicator,
                        "display_status": controller.state.bulk_display_status,
                        "ui_ms": _ms(t0),
                    }
                )

            presentation = controller.state.bulk_presentation
            assert presentation is not None and presentation.bindings
            first = presentation.bindings[0]
            controller.set_bulk_expanded_card(first.card_id)
            page.refresh_from_state()
            evidence["steps"].append({"step": "expand_card", "card_id": first.card_id})

            # Opposite focal if available.
            opposite = next(
                (
                    b
                    for b in presentation.bindings
                    if b.task.focal_id != first.task.focal_id
                ),
                None,
            )
            if opposite is not None:
                controller.set_bulk_selected_card(opposite.card_id)
                page.refresh_from_state()
                evidence["steps"].append(
                    {
                        "step": "switch_opposite_focal",
                        "from_focal": first.task.focal_id,
                        "to_focal": opposite.task.focal_id,
                    }
                )

            # Mark/unmark with display modes active — science/staging unchanged path.
            controller.set_reviewer_id("s4_smoke")
            controller.enter_editing_mode()
            controller.create_draft(review_root=controller.state.session_root / "drafts")
            controller.set_view_mode(VIEW_MODE_BULK)
            page.refresh_from_state()
            controller.set_bulk_viewing_mode(BULK_VIEW_MODE_FOCUSED_CROP)
            controller.set_bulk_show_focal_indicator(True)
            t0 = time.perf_counter()
            controller.set_bulk_task_marked(first.task_id_encoded, True)
            mark_ms = _ms(t0)
            page.refresh_from_state()
            marked = (
                controller.state.bulk_label_presentation.aggregates.pending_rejected_count
                if controller.state.bulk_label_presentation is not None
                else None
            )
            evidence["steps"].append(
                {
                    "step": "mark_with_display_modes_active",
                    "marked_count": marked,
                    "mark_persist_ms": mark_ms,
                    "viewing_mode": controller.state.bulk_viewing_mode,
                }
            )
            controller.set_bulk_task_marked(first.task_id_encoded, False)
            page.refresh_from_state()
            evidence["steps"].append({"step": "unmark"})

            # Label / workspace switch.
            if inventory is not None and len(inventory.available_labels) > 1:
                other = next(
                    lab
                    for lab in inventory.available_labels
                    if lab != controller.state.bulk_behavior_name
                )
                controller.set_bulk_behavior(other)
                page.refresh_from_state()
                evidence["steps"].append({"step": "switch_label", "behavior": other})

            controller.set_view_mode(VIEW_MODE_BULK)
            page.close()
            evidence["steps"].append({"step": "close_page"})
            evidence["fixture_package"] = str(built.get("package_run_id", ""))
            evidence["pose_session_available"] = bool(
                controller.state.bulk_focal_display_session
                and controller.state.bulk_focal_display_session.pose_available
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
