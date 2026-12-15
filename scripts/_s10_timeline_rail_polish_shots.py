"""Capture Detailed Timeline rail polish screenshots (offscreen geometry evidence)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMainWindow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests.ui.test_behavioral_review_gui import _controller_with_package  # noqa: E402
from ui.controllers.behavioral_review_controller import VIEW_MODE_TIMELINE  # noqa: E402
from ui.pages.behavioral_review_page import BehavioralReviewPage  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication([])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "_ops_evidence" / f"sprint_s10_timeline_rail_polish__{stamp}"
    shots = out_dir / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)

    controller, _built = _controller_with_package(out_dir / "fixture_session")
    page = BehavioralReviewPage(controller=controller)
    window = QMainWindow()
    window.setCentralWidget(page)
    window.setFixedSize(1366, 768)
    window.show()
    page.discovery_toggle.setChecked(False)
    controller.set_view_mode(VIEW_MODE_TIMELINE)
    page.refresh_from_state()
    app.processEvents()

    win_id = controller.begin_window_request(half_window=40, include_s7=False)
    win = controller.window_worker(win_id)
    controller.apply_window_snapshot(win)
    page.refresh_from_state()
    app.processEvents()

    # Default collapsed advanced / history; parallel lanes hidden.
    window.grab().save(str(shots / "timeline_default_collapsed.png"))

    page.advanced_parallel_toggle.setChecked(True)
    page.changed_intervals_toggle.setChecked(True)
    app.processEvents()
    # Scroll rail to show advanced + history.
    bar = page.timeline_rail.verticalScrollBar()
    bar.setValue(bar.maximum())
    app.processEvents()
    window.grab().save(str(shots / "timeline_advanced_expanded.png"))

    page.show_parallel_lanes_check.setChecked(True)
    app.processEvents()
    window.grab().save(str(shots / "timeline_parallel_lanes_visible.png"))

    meta = {
        "qt_platform": os.environ.get("QT_QPA_PLATFORM"),
        "apply_behavior_text": page.apply_exclusive_button.text(),
        "advanced_title": page.advanced_parallel_toggle.text(),
        "show_parallel_default": False,
        "parallel_pred_labels": [
            page.parallel_pred_combo.itemText(i)
            for i in range(page.parallel_pred_combo.count())
        ],
        "channel_labels": [
            page.channel_combo.itemText(i) for i in range(page.channel_combo.count())
        ],
        "has_rail_undo": hasattr(page, "undo_button"),
        "screenshots": sorted(p.name for p in shots.glob("*.png")),
        "note": (
            "Offscreen screenshots are geometry/terminology evidence only; "
            "stop for final desktop verification."
        ),
    }
    (out_dir / "polish_report.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps({"out_dir": str(out_dir), **meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
