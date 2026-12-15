"""Capture S10 four-workspace geometry evidence (Session E when available).

Writes screenshots + dimension JSON under _ops_evidence (not research discovery).
Offscreen Qt is geometry evidence only — not human usability acceptance.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMainWindow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ui.controllers.behavioral_review_controller import (  # noqa: E402
    VIEW_MODE_BULK,
    VIEW_MODE_GALLERY,
    VIEW_MODE_PUBLISH_EXPORT,
    VIEW_MODE_TIMELINE,
    BehavioralReviewController,
)
from ui.pages.behavioral_review_page import BehavioralReviewPage  # noqa: E402

SESSION_E = ROOT / "test_cases" / "E_full_session_integration"
PACKAGE_E = (
    SESSION_E / "results_package" / "results_package__20261029T182538"
)


def _dims(widget) -> dict[str, int | bool]:
    return {
        "x": int(widget.x()),
        "y": int(widget.y()),
        "width": int(widget.width()),
        "height": int(widget.height()),
        "visible": bool(widget.isVisible()),
    }


def _measure(page: BehavioralReviewPage, mode: str) -> dict:
    data = {
        "view_mode": mode,
        "page": _dims(page),
        "page_minimum_size_hint": {
            "width": int(page.minimumSizeHint().width()),
            "height": int(page.minimumSizeHint().height()),
        },
        "viewer_group": _dims(page.viewer_group),
        "timeline_rail": _dims(page.timeline_rail),
        "view_stack": _dims(page.view_stack),
        "gallery_view": _dims(page.gallery_view),
        "bulk_gallery_view": _dims(page.bulk_gallery_view),
        "publish_group": _dims(page.publish_group),
        "discovery_panel": _dims(page.discovery_panel),
    }
    if mode == VIEW_MODE_TIMELINE:
        data.update(
            {
                "timeline_group": _dims(page.timeline_group),
                "bouts_group": _dims(page.bouts_group),
                "bout_table": _dims(page.bout_table),
                "edits_group": _dims(page.edits_group),
                "timeline_v_splitter_sizes": list(page.timeline_v_splitter.sizes()),
                "body_splitter_sizes": list(page.body_splitter.sizes()),
                "timeline_rail_scroll_max": int(
                    page.timeline_rail.verticalScrollBar().maximum()
                ),
            }
        )
    return data


def _open_session_e(controller: BehavioralReviewController) -> dict:
    if not PACKAGE_E.is_dir():
        return {"opened": False, "reason": f"missing package {PACKAGE_E}"}
    try:
        identity = controller.prepare_session(SESSION_E)
        snap = controller.collect_discovery_snapshot(identity)
        controller.apply_discovery_snapshot(snap)
    except Exception as exc:  # noqa: BLE001
        return {"opened": False, "reason": f"discovery failed: {exc}"}
    options = list(controller.state.s9_options or ())
    target = None
    for opt in options:
        if str(getattr(opt, "run_id", "")) == "results_package__20261029T182538":
            target = opt
            break
        if "20261029T182538" in str(getattr(opt, "run_dir", "")):
            target = opt
            break
    if target is None:
        for opt in options:
            if bool(getattr(opt, "currently_eligible", False)):
                target = opt
                break
    if target is None and options:
        target = options[0]
    if target is None:
        return {
            "opened": False,
            "reason": "no discovered S9 packages",
            "n_options": 0,
        }
    try:
        controller.select_s9_package(str(target.run_id))
        open_id = controller.begin_open_automated()
        open_snap = controller.open_source_worker(open_id)
        ok = controller.apply_open_snapshot(open_snap)
    except Exception as exc:  # noqa: BLE001
        return {
            "opened": False,
            "reason": f"open failed: {exc}",
            "selected": str(target.run_id),
        }
    return {
        "opened": bool(ok) and controller.state.editing_session is not None,
        "package_run_id": controller.state.package_run_id,
        "selected_run_id": str(target.run_id),
        "package_dir": str(PACKAGE_E),
        "n_options": len(options),
        "currently_eligible": bool(getattr(target, "currently_eligible", False)),
    }


def main() -> int:
    app = QApplication.instance() or QApplication([])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "_ops_evidence" / f"sprint_5c_workspace_layout__{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = out_dir / "screenshots"
    shots.mkdir(exist_ok=True)

    controller = BehavioralReviewController()
    open_info = _open_session_e(controller)
    used_fixture = False
    if not open_info.get("opened"):
        # Fall back to mini fixture so geometry still records.
        from tests.ui.test_behavioral_review_gui import _controller_with_package

        controller, built = _controller_with_package(out_dir / "fixture_session")
        open_info = {
            "opened": True,
            "fixture": True,
            "package_run_id": controller.state.package_run_id,
            "reason": open_info.get("reason"),
        }
        used_fixture = True

    page = BehavioralReviewPage(controller=controller)
    window = QMainWindow()
    window.setCentralWidget(page)
    report: dict = {
        "baseline": "36e7397756d3fbb4e47a76df83b193c3dc445b0e",
        "qt_platform": os.environ.get("QT_QPA_PLATFORM"),
        "session_e_package": str(PACKAGE_E),
        "open": open_info,
        "used_fixture": used_fixture,
        "note": (
            "Offscreen screenshots are geometry evidence only and must not be "
            "equated with human usability acceptance."
        ),
        "windows": [],
    }

    modes = (
        ("timeline", VIEW_MODE_TIMELINE, page.timeline_mode_radio),
        ("gallery", VIEW_MODE_GALLERY, page.gallery_mode_radio),
        ("bulk", VIEW_MODE_BULK, page.bulk_mode_radio),
        ("publish_export", VIEW_MODE_PUBLISH_EXPORT, page.publish_mode_radio),
    )

    for width, height in ((1366, 768), (1920, 1080)):
        window.setFixedSize(width, height)
        window.show()
        page.refresh_from_state()
        # Collapse discovery so timeline body matches laptop review conditions.
        page.discovery_toggle.setChecked(False)
        app.processEvents()
        win_entry: dict = {"window": {"width": width, "height": height}, "modes": {}}
        for name, mode, _radio in modes:
            controller.set_view_mode(mode)
            page.refresh_from_state()
            app.processEvents()
            app.processEvents()
            geom = _measure(page, mode)
            win_entry["modes"][name] = geom
            pix = window.grab()
            shot_path = shots / f"{width}x{height}_{name}.png"
            pix.save(str(shot_path))
            geom["screenshot"] = str(shot_path.relative_to(ROOT))
        report["windows"].append(win_entry)
        window.setMinimumSize(0, 0)
        window.setMaximumSize(16777215, 16777215)

        # Dominant-share checks for gallery/bulk at this size.
        g = win_entry["modes"]["gallery"]
        b = win_entry["modes"]["bulk"]
        page_w = max(1, g["page"]["width"])
        page_h = max(1, g["page"]["height"])
        win_entry["dominant_share"] = {
            "gallery_width_frac": g["gallery_view"]["width"] / page_w,
            "gallery_height_frac": g["gallery_view"]["height"] / page_h,
            "bulk_width_frac": b["bulk_gallery_view"]["width"] / page_w,
            "bulk_height_frac": b["bulk_gallery_view"]["height"] / page_h,
            "gallery_viewer_hidden": not g["viewer_group"]["visible"],
            "bulk_viewer_hidden": not b["viewer_group"]["visible"],
            "gallery_rail_hidden": not g["timeline_rail"]["visible"],
            "bulk_rail_hidden": not b["timeline_rail"]["visible"],
        }
        t = win_entry["modes"]["timeline"]
        win_entry["timeline_accessibility"] = {
            "page_min_hint": t.get("page_minimum_size_hint"),
            "viewer_h": t["viewer_group"]["height"],
            "bouts_h": t.get("bouts_group", {}).get("height"),
            "bout_table_h": t.get("bout_table", {}).get("height"),
            "rail_w": t["timeline_rail"]["width"],
            "v_splitter": t.get("timeline_v_splitter_sizes"),
            "h_splitter": t.get("body_splitter_sizes"),
            "rail_scroll_max": t.get("timeline_rail_scroll_max"),
        }

    out_json = out_dir / "geometry_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# S10 Detailed Timeline accessibility — geometry evidence",
        "",
        f"Baseline commit: `{report['baseline']}`",
        f"Qt platform: `{report['qt_platform']}` (geometry evidence only; not human usability acceptance)",
        "",
        "## Before (accepted 5C layout, pre-timeline splitter correction)",
        "",
        "- Desktop observation: lower Timeline panes and right-side edit controls clipped.",
        "- Live GUI reported window minimum around **1812×1126**, preventing true 1366×768 fit.",
        "- Video/`PoseVideoView` floor was 480×360; shared chrome was a single wide HBox (~1900px).",
        "- No user-adjustable allocation between video, ethogram, and Bouts.",
        "",
        "## After (timeline splitter + scrollable rail)",
        "",
        "| Window | page minHint | viewer H | bouts H | bout table H | rail W | v-splitter | h-splitter |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for win in report["windows"]:
        w = win["window"]["width"]
        h = win["window"]["height"]
        ta = win["timeline_accessibility"]
        md_lines.append(
            "| {}×{} | {}×{} | {} | {} | {} | {} | {} | {} |".format(
                w,
                h,
                ta["page_min_hint"]["width"],
                ta["page_min_hint"]["height"],
                ta["viewer_h"],
                ta["bouts_h"],
                ta["bout_table_h"],
                ta["rail_w"],
                ta["v_splitter"],
                ta["h_splitter"],
            )
        )
    md_lines.extend(
        [
            "",
            "## Gallery / Bulk dominant share (unchanged intent)",
            "",
        ]
    )
    for win in report["windows"]:
        w = win["window"]["width"]
        h = win["window"]["height"]
        d = win["dominant_share"]
        md_lines.append(f"### {w}×{h}")
        md_lines.append("")
        md_lines.append(
            f"- Gallery width frac ≈ {d['gallery_width_frac']:.2f}; height frac ≈ {d['gallery_height_frac']:.2f}"
        )
        md_lines.append(
            f"- Bulk width frac ≈ {d['bulk_width_frac']:.2f}; height frac ≈ {d['bulk_height_frac']:.2f}"
        )
        md_lines.append("")
    md_lines.append(f"Screenshots: `{shots.relative_to(ROOT)}/*_{{timeline,gallery,bulk,publish_export}}.png`")
    (out_dir / "before_after_geometry.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    print(json.dumps({"out_dir": str(out_dir), "report": str(out_json), "open": open_info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
