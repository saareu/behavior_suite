"""Measure Sprint 3 mark/unmark persistence vs presentation rebuild (local storage).

Synthetic inventories at ~20 / 100 / 500 / 1000 tasks where practical.
Does not claim NAS performance. Distinguishes decision-store persistence time
from presentation-state rebuild time (no Qt widget construction).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from tests.behavioral_review._fixtures import (  # noqa: E402
    build_mini_review_package,
    patch_s9_currently_eligible,
)
from tests.behavioral_review.test_bulk_review_1a import _bout_row  # noqa: E402

from behavioral_review.bulk_decisions import BulkDecisionStore  # noqa: E402
from behavioral_review.bulk_interactive import (  # noqa: E402
    build_bulk_label_presentation_state,
)
from behavioral_review.bulk_tasks import build_bulk_task_inventory  # noqa: E402
from behavioral_review.contracts import CHANNEL_EXCLUSIVE  # noqa: E402
from behavioral_review.editing import open_editing_session  # noqa: E402


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def _inventory_frame(package_run_id: str, n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        focal = i % 2
        partner = 1 - focal
        start = i * 3
        rows.append(
            _bout_row(
                package_run_id=package_run_id,
                bout_key=f"approach_{i}",
                behavior_name="approach",
                channel=CHANNEL_EXCLUSIVE,
                focal_id=focal,
                partner_id=partner,
                start=start,
                end=start + 2,
            )
        )
    return pd.DataFrame(rows)


def measure_for_n(n: int) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bulk_s3_perf_{n}_") as tmp:
        tmp_path = Path(tmp)
        built = build_mini_review_package(tmp_path)
        with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
            session = open_editing_session(built["package_dir"], require_video=False)
            session.enter_editing_mode("perf_reviewer")
            draft = session.create_draft(review_root=tmp_path / "drafts")
            package_run_id = session.package_run_id
            frame = _inventory_frame(package_run_id, n)
            inventory = build_bulk_task_inventory(
                frame,
                package_run_id=package_run_id,
                package_dir=str(built["package_dir"]),
            )
            store = BulkDecisionStore.open_for_draft(draft, inventory, writable=True)
            task_ids = [t.task_id.encode() for t in inventory.by_label("approach")]
            assert len(task_ids) == n

            mid = task_ids[n // 2]
            t0 = time.perf_counter()
            store.mark_rejected(mid)
            mark_persist_ms = _ms(t0)
            t0 = time.perf_counter()
            store.restore(mid)
            restore_persist_ms = _ms(t0)

            store.mark_rejected(mid)
            t0 = time.perf_counter()
            presentation = build_bulk_label_presentation_state(
                inventory=inventory,
                behavior_name="approach",
                store=store,
                review_state=None,
                editing_available=True,
            )
            presentation_ms = _ms(t0)
            assert presentation.aggregates.pending_rejected_count == 1

            session.close_draft(release_lock=True)
            return {
                "n_tasks": n,
                "mark_persist_ms": mark_persist_ms,
                "restore_persist_ms": restore_persist_ms,
                "presentation_rebuild_ms": presentation_ms,
                "storage": "local_temp",
                "nas_measured": False,
            }


def main() -> int:
    sizes = [20, 100, 500, 1000]
    rows = []
    for n in sizes:
        rows.append(measure_for_n(n))
        print(rows[-1])
    out = ROOT / "docs" / "roadmap" / "_bulk_review_sprint3_mark_perf.json"
    payload = {
        "note": (
            "Local-temp decision-store persistence + presentation rebuild only. "
            "No Qt widget construction. NAS not measured. Synthetic eligibility "
            "patch disclosed for disposable mini fixtures."
        ),
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
