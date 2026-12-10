"""Probe whether GalleryPreviewScheduler advances prepared indices over ticks."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from behavioral_review.bulk_gallery import build_bulk_gallery_presentation
from behavioral_review.bulk_tasks import build_bulk_task_inventory
from behavioral_review.gallery import infer_prepared_timing
from behavioral_review.gallery_preview import GalleryPreviewScheduler
from behavioral_review.session import open_inspection_session
from tests.behavioral_review._fixtures import (
    build_mini_review_package,
    patch_s9_currently_eligible,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        built = build_mini_review_package(Path(tmp), n_prepared=20)
        with patch_s9_currently_eligible(source_s8_run_id=built["s8_run_id"]):
            session = open_inspection_session(
                built["package_dir"],
                require_video=True,
                require_s8_states=True,
                decode_initial_frame=False,
            )
        assert session.video is not None
        fps, n = infer_prepared_timing(session.sync)
        inv = build_bulk_task_inventory(
            session.source.behavior_bouts,
            package_run_id=built["package_run_id"],
        )
        pres = build_bulk_gallery_presentation(
            inv,
            session.sync,
            behavior_name=inv.available_labels[0],
            source_fps=fps,
            source_n_frames=n,
            pre_context_sec=0.0,
            post_context_sec=0.0,
        )
        assert pres.gallery_index is not None
        card = pres.gallery_index.cards[0]
        print(
            "plan",
            card.preview_plan.first_visible_prepared_frame_idx,
            card.preview_plan.last_visible_prepared_frame_idx,
        )
        sch = GalleryPreviewScheduler(session.video.video_path, source_token="t")
        try:
            sch.register_cards([card])
            sch.set_visible_card_ids([card.card_id])
            idxs: list[int] = []
            for i in range(30):
                frames = sch.tick()
                for f in frames:
                    print(
                        i,
                        "tick",
                        "prep",
                        f.request.prepared_frame_idx,
                        "ok",
                        f.ok,
                        "skip",
                        f.skipped_plateau,
                        "inflight",
                        sch.stats()["n_in_flight"],
                    )
                    if f.ok and not f.skipped_plateau:
                        idxs.append(int(f.request.prepared_frame_idx))
                time.sleep(0.05)
                frames = sch.drain_completed()
                for f in frames:
                    print(
                        i,
                        "drain",
                        "prep",
                        f.request.prepared_frame_idx,
                        "ok",
                        f.ok,
                        "skip",
                        f.skipped_plateau,
                        "inflight",
                        sch.stats()["n_in_flight"],
                    )
                    if f.ok and not f.skipped_plateau:
                        idxs.append(int(f.request.prepared_frame_idx))
            print("distinct_ok_indices", idxs)
            print("unique", sorted(set(idxs)))
        finally:
            sch.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
