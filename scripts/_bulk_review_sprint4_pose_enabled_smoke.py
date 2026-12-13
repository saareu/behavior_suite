"""Positive pose-enabled Sprint 4 smoke (disposable synthetic lineage).

Evidence class: programmatic / offscreen. Not laboratory acceptance.
Synthetic S6→S4→accepted-S3 lineage is attached for resolver exercises.
Composition uses production ``resolve_bulk_pose_source_from_package`` /
``open_bulk_focal_display_session`` (no direct pose-session assignment bypass
for the lineage claim).

Under the conservative complete padded-interval dual-localization + supported
A–P body-extent crop policy, focused-crop modes use a fully supported clip
(nose/spine_base/tail_base in-bounds for both identities). Missing-pose,
sparse-extent, and crop-fallback paths are exercised on disposable lineage
fixtures (disclosed).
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from behavioral_review.bulk_focal_display import (  # noqa: E402
    BulkDisplayPolicy,
    open_bulk_focal_display_session,
    resolve_bulk_pose_source_from_package,
)
from behavioral_review.contracts import (  # noqa: E402
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
)
from project.file_digest import sha256_file  # noqa: E402
from tracking_correction.contracts import (  # noqa: E402
    ACCEPTANCE_ACCEPTED,
    FINAL_TRACKED_POSE_FILENAME,
    RUN_META_FILENAME,
)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def _pose_table(
    n: int = 12,
    *,
    missing_focal_frames: set[int] | None = None,
    missing_partner_frames: set[int] | None = None,
) -> pd.DataFrame:
    missing_focal_frames = missing_focal_frames or set()
    missing_partner_frames = missing_partner_frames or set()
    rows: list[dict[str, object]] = []
    for prep in range(n):
        for track, (bx, by) in ((0, (18.0, 20.0)), (1, (70.0, 28.0))):
            if track == 0 and prep in missing_focal_frames:
                continue
            if track == 1 and prep in missing_partner_frames:
                continue
            # Synthetic fixture discloses adequate supported crop body extent:
            # anterior nose, central spine_base, posterior tail_base (+ neck).
            for i, node in enumerate(("nose", "neck", "spine_base", "tail_base")):
                rows.append(
                    {
                        "frame_idx": prep,
                        "prepared_frame_idx": prep,
                        "track": track,
                        "node": node,
                        "x": float(bx + prep * 0.5 + i * 2.0),
                        "y": float(by + i * 1.5),
                        "score": 0.9,
                    }
                )
    return pd.DataFrame(rows)


def _build_lineage_package(
    tmp: Path, pose: pd.DataFrame, *, name: str = "s4_pose_smoke"
) -> dict[str, object]:
    session = tmp / f"session_{name}"
    pkg = session / "results_exports" / f"results_package__{name}"
    pkg.mkdir(parents=True, exist_ok=True)
    s6 = session / "combined_features" / "s6__lineage"
    s4 = session / "pose_finalization" / "s4__lineage"
    s3 = session / "tracking_correction" / "s3__lineage"
    for d in (s6, s4, s3):
        d.mkdir(parents=True, exist_ok=True)
    preprocess = session / "preprocess"
    preprocess.mkdir(parents=True, exist_ok=True)
    (preprocess / "prepared_sync.npz").write_bytes(b"synthetic-prepared-sync")
    # Competing newer unrelated accepted S3 — must not win.
    newer = session / "tracking_correction" / "s3__zzzz_newer_unrelated"
    newer.mkdir(parents=True, exist_ok=True)

    pose_path = s3 / FINAL_TRACKED_POSE_FILENAME
    pose.to_parquet(pose_path, index=False)
    pose_sha = sha256_file(pose_path)
    newer_pose = pose.copy()
    newer_pose["x"] = newer_pose["x"] + 40.0
    newer_pose.to_parquet(newer / FINAL_TRACKED_POSE_FILENAME, index=False)
    newer_sha = sha256_file(newer / FINAL_TRACKED_POSE_FILENAME)
    for run_dir, run_id, sha in (
        (s3, "s3__lineage", pose_sha),
        (newer, "s3__zzzz_newer_unrelated", newer_sha),
    ):
        (run_dir / RUN_META_FILENAME).write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": "correction_complete",
                    "acceptance_state": ACCEPTANCE_ACCEPTED,
                    "acceptance": {
                        "accepted_at": "2026-01-01T00:05:00",
                        "tracked_pose_sha256": sha,
                    },
                    "input": {
                        "session_root": str(session),
                        "prepared_sync": str(preprocess / "prepared_sync.npz"),
                    },
                }
            ),
            encoding="utf-8",
        )
    (s4 / RUN_META_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "s4__lineage",
                "source_s3": {
                    "run_id": "s3__lineage",
                    "run_dir": str(s3),
                    "tracked_pose": str(pose_path),
                    "tracked_pose_sha256": pose_sha,
                    "session_root": str(session),
                },
            }
        ),
        encoding="utf-8",
    )
    (s6 / "run_meta.json").write_text(
        json.dumps(
            {
                "run_id": "s6__lineage",
                "source_s4": {
                    "run_id": "s4__lineage",
                    "run_dir": str(s4),
                    "session_root": str(session),
                },
            }
        ),
        encoding="utf-8",
    )
    (pkg / "package_manifest.json").write_text(
        json.dumps(
            {
                "source_references": {
                    "source_s6": {"run_id": "s6__lineage", "run_dir": str(s6)}
                }
            }
        ),
        encoding="utf-8",
    )
    (pkg / "run_meta.json").write_text(
        json.dumps({"source_s6": {"run_id": "s6__lineage", "run_dir": str(s6)}}),
        encoding="utf-8",
    )
    return {
        "package_dir": pkg,
        "pose_sha": pose_sha,
        "lineage_run_id": "s3__lineage",
    }


def main() -> int:
    evidence: dict = {
        "evidence_class": "programmatic_pose_enabled_smoke",
        "visible_desktop_observation": False,
        "laboratory_acceptance": False,
        "synthetic_lineage_fixture": True,
        "disclosure": (
            "Disposable deterministic S9→S6→S4→accepted-S3 lineage with competing "
            "newer unrelated S3 run. Exercises production resolver + composition. "
            "Focused-crop modes use a fully dual-localized padded clip with "
            "supported A–P body extent (nose/spine_base/tail_base) under "
            "BULK_FOCAL_CROP_MIN_COVERAGE_FRAC=1.0. Additional disposable lineage "
            "fixtures exercise missing-pose and sparse-extent full-arena crop "
            "fallback with independent focal markers. Synthetic fixture only — "
            "not genuine laboratory acceptance."
        ),
        "synthetic_fixture_nodes": [
            "nose",
            "neck",
            "spine_base",
            "tail_base",
        ],
        "steps": [],
        "performance": {},
        "screenshots": "unavailable_offscreen_coordinate_evidence_only",
    }
    out_path = (
        ROOT / "docs" / "roadmap" / "_bulk_review_sprint4_pose_enabled_smoke_evidence.json"
    )
    with tempfile.TemporaryDirectory(prefix="bulk_s4_pose_smoke_") as tmp:
        root = Path(tmp)
        built = _build_lineage_package(root, _pose_table(), name="complete")
        t0 = time.perf_counter()
        pin = resolve_bulk_pose_source_from_package(built["package_dir"])
        evidence["performance"]["resolve_pose_source_ms"] = _ms(t0)
        evidence["steps"].append(
            {
                "step": "resolve_lineage_pose",
                "available": pin.available,
                "run_id": pin.run_id,
                "kind": pin.kind,
                "pose_sha256_prefix": pin.pose_sha256[:16],
                "matches_lineage": pin.run_id == built["lineage_run_id"],
                "rejected_newer_unrelated": "zzzz_newer" not in pin.run_id,
            }
        )
        assert pin.available and pin.run_id == "s3__lineage"

        t1 = time.perf_counter()
        session = open_bulk_focal_display_session(
            built["package_dir"], frame_width=120, frame_height=90
        )
        evidence["performance"]["open_session_ms"] = _ms(t1)
        assert session.pose_available

        # Cold crop computation (stricter complete-coverage eligibility).
        t_cold = time.perf_counter()
        cold_crop = session.fixed_crop_for_task(
            task_id_encoded="dir_0_1",
            focal_id=0,
            partner_id=1,
            prepared_lo=0,
            prepared_hi=11,
        )
        evidence["performance"]["cold_crop_compute_ms"] = _ms(t_cold)
        assert not cold_crop.used_full_arena

        raw_by_frame = {
            i: np.full((90, 120, 3), (20 + i * 15) % 256, dtype=np.uint8)
            for i in range(12)
        }
        modes = [
            (BULK_VIEW_MODE_FULL_ARENA, False, "full_arena_no_overlay"),
            (BULK_VIEW_MODE_FULL_ARENA, True, "full_arena_with_focal"),
            (BULK_VIEW_MODE_FOCUSED_CROP, False, "crop_no_overlay"),
            (BULK_VIEW_MODE_FOCUSED_CROP, True, "crop_with_focal"),
        ]
        for view_mode, show_focal, name in modes:
            pol = BulkDisplayPolicy(view_mode, show_focal)
            t2 = time.perf_counter()
            outs = []
            for prep in (2, 5, 8):
                outs.append(
                    session.compose(
                        raw_by_frame[prep],
                        prepared_frame_idx=prep,
                        focal_id=0,
                        partner_id=1,
                        task_id_encoded="dir_0_1",
                        prepared_lo=0,
                        prepared_hi=11,
                        policy=pol,
                    )
                )
            opposite = session.compose(
                raw_by_frame[2],
                prepared_frame_idx=2,
                focal_id=1,
                partner_id=0,
                task_id_encoded="dir_1_0",
                prepared_lo=0,
                prepared_hi=11,
                policy=pol,
            )
            evidence["performance"][f"{name}_compose_ms"] = _ms(t2)
            mid = outs[0]
            want_crop = view_mode == BULK_VIEW_MODE_FOCUSED_CROP
            if want_crop:
                assert not mid.crop.used_full_arena
                # Fixed crop across changing prepared indices.
                assert outs[0].crop.x0 == outs[1].crop.x0 == outs[2].crop.x0
                assert outs[0].crop.y0 == outs[1].crop.y0 == outs[2].crop.y0
                assert outs[0].crop.x1 == outs[1].crop.x1 == outs[2].crop.x1
                assert outs[0].crop.y1 == outs[1].crop.y1 == outs[2].crop.y1
            evidence["steps"].append(
                {
                    "step": name,
                    "crop_fallback": mid.crop.used_full_arena,
                    "crop_rect": [mid.crop.x0, mid.crop.y0, mid.crop.x1, mid.crop.y1],
                    "marker_available_frame2": bool(
                        mid.marker and mid.marker.available
                    ),
                    "marker_xy_frame2": (
                        [mid.marker.cx, mid.marker.cy]
                        if mid.marker and mid.marker.available
                        else None
                    ),
                    "fixed_crop_across_indices": (
                        want_crop
                        and outs[0].crop.x0 == outs[2].crop.x0
                        and outs[0].crop.y0 == outs[2].crop.y0
                    ),
                    "opposite_focal_token_differs": mid.composition_token
                    != opposite.composition_token,
                    "opposite_marker_xy": (
                        [opposite.marker.cx, opposite.marker.cy]
                        if opposite.marker and opposite.marker.available
                        else None
                    ),
                }
            )

        # Cached crop reuse cost.
        t3 = time.perf_counter()
        for _ in range(50):
            session.fixed_crop_for_task(
                task_id_encoded="dir_0_1",
                focal_id=0,
                partner_id=1,
                prepared_lo=0,
                prepared_hi=11,
            )
        evidence["performance"]["cached_crop_lookup_50_ms"] = _ms(t3)

        # Gap fixture: partner missing half → crop fallback; focal still marked.
        # Focal missing on frame 5 → marker suppressed (no stale carry-forward).
        gap_built = _build_lineage_package(
            root,
            _pose_table(
                missing_focal_frames={5},
                missing_partner_frames=set(range(0, 6)),
            ),
            name="gap_policy",
        )
        gap_session = open_bulk_focal_display_session(
            gap_built["package_dir"], frame_width=120, frame_height=90
        )
        gap_pol = BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True)
        gap_fallback = gap_session.compose(
            raw_by_frame[2],
            prepared_frame_idx=2,
            focal_id=0,
            partner_id=1,
            task_id_encoded="gap_dir_0_1",
            prepared_lo=0,
            prepared_hi=11,
            policy=gap_pol,
        )
        gap_missing = gap_session.compose(
            raw_by_frame[5],
            prepared_frame_idx=5,
            focal_id=0,
            partner_id=1,
            task_id_encoded="gap_dir_0_1",
            prepared_lo=0,
            prepared_hi=11,
            policy=gap_pol,
        )
        assert gap_fallback.crop.used_full_arena
        assert gap_fallback.marker is not None and gap_fallback.marker.available
        assert gap_missing.marker is None or not gap_missing.marker.available
        evidence["steps"].append(
            {
                "step": "missing_pose_crop_fallback_with_independent_focal",
                "crop_fallback": gap_fallback.crop.used_full_arena,
                "fallback_reason": gap_fallback.crop.fallback_reason,
                "focal_marker_during_fallback_frame2": bool(
                    gap_fallback.marker and gap_fallback.marker.available
                ),
                "marker_xy_frame2": (
                    [gap_fallback.marker.cx, gap_fallback.marker.cy]
                    if gap_fallback.marker and gap_fallback.marker.available
                    else None
                ),
                "missing_pose_frame5_suppressed": bool(
                    gap_missing.marker is None
                    or not gap_missing.marker.available
                    or gap_missing.marker.cx is None
                ),
            }
        )

        # Sparse-extent fixture: single nose node throughout → crop fallback;
        # single-point focal indicator remains independently available.
        sparse_rows: list[dict[str, object]] = []
        for prep in range(12):
            for track, (bx, by) in ((0, (18.0, 20.0)), (1, (70.0, 28.0))):
                sparse_rows.append(
                    {
                        "frame_idx": prep,
                        "prepared_frame_idx": prep,
                        "track": track,
                        "node": "nose",
                        "x": float(bx + prep * 0.5),
                        "y": float(by),
                        "score": 0.9,
                    }
                )
        sparse_built = _build_lineage_package(
            root, pd.DataFrame(sparse_rows), name="sparse_extent"
        )
        sparse_session = open_bulk_focal_display_session(
            sparse_built["package_dir"], frame_width=120, frame_height=90
        )
        sparse_out = sparse_session.compose(
            raw_by_frame[2],
            prepared_frame_idx=2,
            focal_id=0,
            partner_id=1,
            task_id_encoded="sparse_dir_0_1",
            prepared_lo=0,
            prepared_hi=11,
            policy=BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
        )
        assert sparse_out.crop.used_full_arena
        assert sparse_out.marker is not None and sparse_out.marker.available
        evidence["steps"].append(
            {
                "step": "sparse_extent_full_arena_with_independent_focal",
                "crop_fallback": sparse_out.crop.used_full_arena,
                "fallback_reason": sparse_out.crop.fallback_reason,
                "focal_marker_available": bool(
                    sparse_out.marker and sparse_out.marker.available
                ),
                "marker_node_count": (
                    int(sparse_out.marker.node_count)
                    if sparse_out.marker is not None
                    else None
                ),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
