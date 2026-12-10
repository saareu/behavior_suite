"""Programmatic offscreen Sprint 3 Interactive Bulk Review smoke.

Evidence class: programmatic GUI smoke (not laboratory acceptance, not visible
desktop observation). Uses synthetic eligibility patches on disposable fixtures.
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

from behavioral_review.contracts import (  # noqa: E402
    BULK_PRESENTATION_FILTER_MARKED,
    BULK_PRESENTATION_FILTER_RETAINED,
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
        "steps": [],
        "performance": {},
        "exit_notes": [],
    }
    with tempfile.TemporaryDirectory(prefix="bulk_s3_smoke_") as tmp:
        tmp_path = Path(tmp)
        with _review_controller(tmp_path, rich=True) as (controller, built):
            page = BehavioralReviewPage(controller=controller)
            page.show()
            page.refresh_from_state()
            controller.set_view_mode(VIEW_MODE_BULK)
            page.refresh_from_state()
            evidence["steps"].append(
                {
                    "step": "inspection_bulk",
                    "draft_open": controller.state.draft_open,
                    "editing_available": controller.state.bulk_editing_available,
                }
            )

            controller.set_reviewer_id("s3_smoke")
            controller.enter_editing_mode()
            controller.create_draft(review_root=controller.state.session_root / "drafts")
            controller.set_view_mode(VIEW_MODE_BULK)
            page.refresh_from_state()
            evidence["steps"].append(
                {
                    "step": "editable_bulk",
                    "draft_open": controller.state.draft_open,
                    "editing_available": controller.state.bulk_editing_available,
                }
            )

            presentation = controller.state.bulk_presentation
            assert presentation is not None
            bindings = list(presentation.bindings)
            mark_persist_ms = []
            mark_ui_ms = []
            for binding in bindings[: min(4, len(bindings))]:
                t0 = time.perf_counter()
                controller.set_bulk_task_marked(binding.task_id_encoded, True)
                persist_ms = _ms(t0)
                t1 = time.perf_counter()
                page.refresh_from_state()
                ui_ms = _ms(t1)
                mark_persist_ms.append(persist_ms)
                mark_ui_ms.append(ui_ms)

            evidence["performance"]["mark_persist_ms"] = mark_persist_ms
            evidence["performance"]["mark_ui_refresh_ms"] = mark_ui_ms
            aggregates = (
                controller.state.bulk_label_presentation.aggregates
                if controller.state.bulk_label_presentation is not None
                else None
            )
            evidence["steps"].append(
                {
                    "step": "marks",
                    "pending_rejected": (
                        aggregates.pending_rejected_count if aggregates else None
                    ),
                    "label_task_count": presentation.label_task_count,
                }
            )

            controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_MARKED)
            page.refresh_from_state()
            marked_shown = controller.state.bulk_presentation.displayed_task_count
            controller.set_bulk_presentation_filter(BULK_PRESENTATION_FILTER_RETAINED)
            page.refresh_from_state()
            retained_shown = controller.state.bulk_presentation.displayed_task_count
            evidence["steps"].append(
                {
                    "step": "filters",
                    "marked_shown": marked_shown,
                    "retained_shown": retained_shown,
                    "complete_label": presentation.label_task_count,
                }
            )

            preview = controller.build_publish_preview()
            evidence["steps"].append(
                {
                    "step": "publish_preview_pending_warnings",
                    "warnings": list(preview.pending_bulk_warnings),
                }
            )

            t0 = time.perf_counter()
            identity = controller.begin_bulk_approve_label()
            result = controller.edit_worker(identity)
            accepted = controller.apply_edit_snapshot(result)
            approve_ms = _ms(t0)
            evidence["performance"]["approve_wall_ms"] = approve_ms
            op_result = result.bulk_operation_result
            evidence["steps"].append(
                {
                    "step": "approve",
                    "accepted": accepted,
                    "outcome_kind": controller.state.bulk_outcome_kind,
                    "can_undo": controller.state.can_undo,
                    "scientifically_committed": getattr(
                        op_result, "scientifically_committed", None
                    ),
                }
            )
            evidence["performance"]["selected_label_n"] = presentation.label_task_count
            evidence["package_run_id"] = built.get("package_run_id")

    out = ROOT / "docs" / "roadmap" / "_bulk_review_sprint3_gui_smoke_evidence.json"
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
