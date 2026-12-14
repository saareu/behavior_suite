"""Visible Windows GUI smoke for Product Quality Sprint 2 (operator-level).

Launches the real Tracking Review page against the E-session S3 run, exercises
scrub/play/step briefly, and writes a short evidence note. Does not accept
tracking or modify scientific artifacts.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Force the native Windows Qt platform for visible validation.
import os

os.environ.pop("QT_QPA_PLATFORM", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ui.controllers.tracking_review_controller import TrackingReviewController
from ui.pages.tracking_review_page import TrackingReviewPage

SESSION = ROOT / "test_cases" / "E_full_session_integration"
RUN = (
    SESSION
    / "tracking_correction"
    / "current_lab_two_mouse_headstage_v1__20260919T181948"
)
EVIDENCE = ROOT / "docs" / "roadmap" / "_pq_sprint2_visible_gui_evidence.txt"


def main() -> int:
    if not RUN.is_dir():
        print(f"missing run: {RUN}")
        return 2
    app = QApplication.instance() or QApplication(sys.argv)
    page = TrackingReviewPage(TrackingReviewController())
    page.setWindowTitle("PQ Sprint 2 — S3 visible smoke")
    page.resize(1100, 720)
    page.show()
    page.raise_()
    page.activateWindow()

    notes: list[str] = []
    notes.append(f"run={RUN}")
    notes.append(f"platform={app.platformName()}")

    page.open_run(RUN)

    def _wait_frame(frame_idx: int, timeout_sec: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            app.processEvents()
            if (
                page.controller.displayed_frame_idx == frame_idx
                and not page.controller.frame_pending
            ):
                return True
            time.sleep(0.01)
        return False

    ok0 = _wait_frame(0)
    notes.append(f"frame0_displayed={ok0}")

    # Rapid scrub across distant frames.
    for frame_idx in (500, 5000, 15000, 25000, 100):
        if frame_idx >= page.controller.require_session().frame_count:
            continue
        page.controller.set_frame(frame_idx)
        page._refresh_view()
        app.processEvents()
    final = page.controller.require_session().current_frame
    ok_scrub = _wait_frame(final, timeout_sec=90.0)
    notes.append(f"rapid_scrub_final={final} displayed={ok_scrub}")
    notes.append(f"pending_chrome={page.frame_pending_label.text()!r}")

    # Step + short playback.
    page._step_forward()
    step_target = page.controller.require_session().current_frame
    ok_step = _wait_frame(step_target, timeout_sec=60.0)
    notes.append(f"step_forward_to={step_target} displayed={ok_step}")

    page._start_playback()
    play_start = time.perf_counter()
    while time.perf_counter() - play_start < 1.5:
        app.processEvents()
        time.sleep(0.01)
    page._stop_playback()
    notes.append(
        f"playback_playhead={page.controller.require_session().current_frame} "
        f"displayed={page.controller.displayed_frame_idx}"
    )

    # Controlled reversible swap/undo on frame 0 (not acceptance).
    page.controller.set_frame(0)
    page._refresh_view()
    _wait_frame(0, timeout_sec=60.0)
    before = page.controller.edit_revision
    page.controller.swap_identities(0, 0)
    page._refresh_view()
    notes.append(
        f"swap_identities_frame=0 edit_revision={before}->{page.controller.edit_revision}"
    )
    _wait_frame(0, timeout_sec=60.0)
    page.controller.undo_last_manual_edit()
    page._refresh_view()
    _wait_frame(0, timeout_sec=60.0)
    notes.append(f"undo_edit_revision={page.controller.edit_revision}")

    # Keep the window visible briefly for operator observation.
    visible_until = time.monotonic() + 3.0
    while time.monotonic() < visible_until:
        app.processEvents()
        time.sleep(0.05)

    page.shutdown_frame_decoder()
    page.close()
    page.deleteLater()
    app.processEvents()
    notes.append("cleanup=ok")
    EVIDENCE.write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n".join(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
