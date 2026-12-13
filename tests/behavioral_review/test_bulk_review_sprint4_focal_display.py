"""Sprint 4 focal identity + fixed focused crop (presentation-only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavioral_review.bulk_focal_display import (
    FALLBACK_IDENTITY_MISSING,
    FALLBACK_INSUFFICIENT_EVIDENCE,
    FALLBACK_LITTLE_BENEFIT,
    FALLBACK_NO_POSE_SOURCE,
    POSE_KIND_S3_ACCEPTED,
    POSE_KIND_UNAVAILABLE,
    BulkDisplayPolicy,
    BulkFocalDisplaySession,
    BulkPoseSourcePin,
    BulkPoseWindow,
    compose_raw_or_passthrough,
    compute_fixed_focused_crop,
    normalize_bulk_viewing_mode,
    resolve_bulk_pose_source_from_package,
)
from behavioral_review.contracts import (
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
    InspectionError,
)
from project.file_digest import sha256_file
from tracking_correction.contracts import (
    ACCEPTANCE_ACCEPTED,
    FINAL_TRACKED_POSE_FILENAME,
    RUN_META_FILENAME,
)


def _tracked_pose_table(
    *,
    n_prepared: int = 10,
    tracks: tuple[int, ...] = (0, 1),
    nodes: tuple[str, ...] = ("nose", "neck", "spine_base", "tail_base"),
    base_x: dict[int, float] | None = None,
    base_y: dict[int, float] | None = None,
    missing_frames: dict[int, set[int]] | None = None,
) -> pd.DataFrame:
    base_x = base_x or {0: 20.0, 1: 80.0}
    base_y = base_y or {0: 30.0, 1: 40.0}
    missing_frames = missing_frames or {}
    rows: list[dict[str, object]] = []
    for prep in range(n_prepared):
        for track in tracks:
            if prep in missing_frames.get(track, set()):
                continue
            for node_i, node in enumerate(nodes):
                rows.append(
                    {
                        "frame_idx": prep,
                        "prepared_frame_idx": prep,
                        "track": track,
                        "node": node,
                        "x": float(base_x[track] + prep * 0.4 + node_i * 2.0),
                        "y": float(base_y[track] + node_i * 1.5),
                        "score": 0.9,
                    }
                )
    return pd.DataFrame(rows)


def _write_accepted_s3(
    session: Path,
    *,
    pose: pd.DataFrame,
    video_sha: str | None = None,
) -> Path:
    preprocess = session / "preprocess"
    preprocess.mkdir(parents=True, exist_ok=True)
    sync_path = preprocess / "prepared_sync.npz"
    if not sync_path.is_file():
        sync_path.write_bytes(b"synthetic-prepared-sync")
    s3_dir = session / "tracking_correction" / "s3__lineage"
    s3_dir.mkdir(parents=True, exist_ok=True)
    pose_path = s3_dir / FINAL_TRACKED_POSE_FILENAME
    pose.to_parquet(pose_path, index=False)
    pose_sha = sha256_file(pose_path)
    meta: dict[str, object] = {
        "run_id": "s3__lineage",
        "status": "correction_complete",
        "acceptance_state": ACCEPTANCE_ACCEPTED,
        "acceptance": {
            "accepted_at": "2026-01-01T00:05:00",
            "tracked_pose_sha256": pose_sha,
        },
        "input": {
            "session_root": str(session),
            "prepared_sync": str(sync_path),
        },
    }
    if video_sha:
        meta["prepared_video_sha256"] = video_sha
    (s3_dir / RUN_META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
    return s3_dir


def _write_lineage_package(
    tmp_path: Path,
    *,
    pose: pd.DataFrame | None = None,
    include_s3: bool = True,
) -> dict[str, Path | str]:
    session = tmp_path / "session"
    pkg = session / "results_exports" / "results_package__bulk_s4"
    pkg.mkdir(parents=True, exist_ok=True)
    s6 = session / "combined_features" / "s6__lineage"
    s6.mkdir(parents=True, exist_ok=True)
    s4 = session / "pose_finalization" / "s4__lineage"
    s4.mkdir(parents=True, exist_ok=True)

    table = pose if pose is not None else _tracked_pose_table()
    s3_dir: Path | None = None
    if include_s3:
        s3_dir = _write_accepted_s3(session, pose=table)
        s4_meta = {
            "run_id": "s4__lineage",
            "source_s3": {
                "run_id": "s3__lineage",
                "run_dir": str(s3_dir),
                "tracked_pose": str(s3_dir / FINAL_TRACKED_POSE_FILENAME),
                "tracked_pose_sha256": sha256_file(s3_dir / FINAL_TRACKED_POSE_FILENAME),
                "session_root": str(session),
            },
        }
    else:
        s4_meta = {"run_id": "s4__lineage", "source_s3": {}}
    (s4 / RUN_META_FILENAME).write_text(json.dumps(s4_meta), encoding="utf-8")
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
    return {"package_dir": pkg, "session": session, "s3_dir": s3_dir or Path()}


def test_normalize_viewing_mode_rejects_unknown() -> None:
    assert normalize_bulk_viewing_mode(None) == BULK_VIEW_MODE_FULL_ARENA
    assert normalize_bulk_viewing_mode("focused_crop") == BULK_VIEW_MODE_FOCUSED_CROP
    with pytest.raises(InspectionError):
        normalize_bulk_viewing_mode("moving_camera")


def test_lineage_compatible_s3_resolution(tmp_path: Path) -> None:
    built = _write_lineage_package(tmp_path)
    pin = resolve_bulk_pose_source_from_package(built["package_dir"])
    assert pin.available
    assert pin.kind == POSE_KIND_S3_ACCEPTED
    assert pin.run_id == "s3__lineage"


def test_missing_lineage_returns_unavailable(tmp_path: Path) -> None:
    pkg = tmp_path / "orphan_pkg"
    pkg.mkdir(parents=True)
    (pkg / "package_manifest.json").write_text("{}", encoding="utf-8")
    (pkg / "run_meta.json").write_text("{}", encoding="utf-8")
    pin = resolve_bulk_pose_source_from_package(pkg)
    assert not pin.available
    assert pin.kind == POSE_KIND_UNAVAILABLE
    assert FALLBACK_NO_POSE_SOURCE in pin.reason


def test_arbitrary_track_identity_names_not_required() -> None:
    # Tracks 7 and 9 (not M1/M2) bind to focal/partner integers directly.
    table = _tracked_pose_table(
        tracks=(7, 9),
        base_x={7: 15.0, 9: 90.0},
        base_y={7: 20.0, 9: 50.0},
    )
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, prepared_frame_lo=0, prepared_frame_hi=9, frame=table)
    assert window.available
    assert 7 in window.tracks_present() and 9 in window.tracks_present()
    marker = window.focal_marker(3, 7)
    assert marker.available
    assert marker.label == "focal 7"
    partner_missing = window.focal_marker(3, 1)
    assert not partner_missing.available
    assert partner_missing.reason == FALLBACK_IDENTITY_MISSING


def test_opposite_direction_markers_differ_on_same_frame() -> None:
    table = _tracked_pose_table()
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    a = window.focal_marker(2, 0)
    b = window.focal_marker(2, 1)
    assert a.available and b.available
    assert a.cx != b.cx
    assert a.focal_id == 0 and b.focal_id == 1


def test_missing_focal_pose_suppresses_marker() -> None:
    table = _tracked_pose_table(missing_frames={0: {2, 3}})
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    assert window.focal_marker(1, 0).available
    missing = window.focal_marker(2, 0)
    assert not missing.available
    assert missing.cx is None


def test_fixed_crop_includes_both_mice_and_stays_fixed() -> None:
    table = _tracked_pose_table(
        base_x={0: 30.0, 1: 70.0},
        base_y={0: 35.0, 1: 38.0},
    )
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=120,
        frame_height=90,
    )
    assert not crop.used_full_arena
    # Both animals' extents across the clip must lie inside the crop.
    for prep in range(10):
        for track in (0, 1):
            ext = window.track_extent(prep, track)
            assert ext is not None
            assert crop.x0 <= ext[0] and ext[2] <= crop.x1
            assert crop.y0 <= ext[1] and ext[3] <= crop.y1
    # Same rectangle for any subset query over the same interval cache key inputs.
    crop2 = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=120,
        frame_height=90,
    )
    assert (crop.x0, crop.y0, crop.x1, crop.y1) == (
        crop2.x0,
        crop2.y0,
        crop2.x1,
        crop2.y1,
    )


def test_crop_falls_back_when_animals_span_most_of_arena() -> None:
    table = _tracked_pose_table(
        base_x={0: 2.0, 1: 110.0},
        base_y={0: 2.0, 1: 80.0},
        nodes=("nose", "neck", "spine_base", "tail_base"),
    )
    # Stretch extents so body spans nearly full frame.
    table.loc[table["track"] == 0, "x"] = 1.0
    table.loc[table["track"] == 0, "y"] = 1.0
    table.loc[table["track"] == 1, "x"] = 118.0
    table.loc[table["track"] == 1, "y"] = 88.0
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=120,
        frame_height=90,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_LITTLE_BENEFIT


def test_crop_falls_back_when_partner_missing() -> None:
    table = _tracked_pose_table(tracks=(0,))
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=120,
        frame_height=90,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_IDENTITY_MISSING


def test_composition_four_modes_and_opposite_focals_differ() -> None:
    table = _tracked_pose_table()
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="deadbeefcafe",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    session = BulkFocalDisplaySession(
        pin, frame_width=120, frame_height=90, pose_frame=table
    )
    raw = np.zeros((90, 120, 3), dtype=np.uint8)
    raw[:, :] = (40, 40, 40)

    modes = [
        BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, False),
        BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
        BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, False),
        BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    ]
    composed_shapes = []
    for pol in modes:
        out = session.compose(
            raw,
            prepared_frame_idx=4,
            focal_id=0,
            partner_id=1,
            task_id_encoded="taskA",
            prepared_lo=0,
            prepared_hi=9,
            policy=pol,
        )
        composed_shapes.append(out.image_bgr.shape)
        assert out.composition_token.startswith(pol.composition_token())
        if pol.show_focal_indicator:
            assert out.marker is not None
            assert out.marker.available
        else:
            assert out.marker is None

    # Focused crop should be smaller than full arena when geometry is valid.
    full_h, full_w = composed_shapes[0][:2]
    crop_h, crop_w = composed_shapes[2][:2]
    assert crop_w * crop_h <= full_w * full_h

    a = session.compose(
        raw,
        prepared_frame_idx=4,
        focal_id=0,
        partner_id=1,
        task_id_encoded="dir_0_1",
        prepared_lo=0,
        prepared_hi=9,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    b = session.compose(
        raw,
        prepared_frame_idx=4,
        focal_id=1,
        partner_id=0,
        task_id_encoded="dir_1_0",
        prepared_lo=0,
        prepared_hi=9,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    assert a.composition_token != b.composition_token
    assert a.marker is not None and b.marker is not None
    assert a.marker.cx != b.marker.cx


def test_passthrough_without_pose_session_keeps_task_reviewable() -> None:
    raw = np.zeros((64, 96, 3), dtype=np.uint8)
    out = compose_raw_or_passthrough(
        raw,
        session=None,
        prepared_frame_idx=0,
        focal_id=0,
        partner_id=1,
        task_id_encoded="t",
        prepared_lo=0,
        prepared_hi=3,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    )
    assert out.crop.used_full_arena
    assert FALLBACK_NO_POSE_SOURCE in out.notes
    assert out.image_bgr.shape == raw.shape


def test_crop_coordinate_transform_after_crop() -> None:
    from behavioral_review.bulk_focal_display import FixedCropRect

    crop = FixedCropRect(
        x0=10,
        y0=5,
        x1=60,
        y1=45,
        frame_width=100,
        frame_height=80,
        used_full_arena=False,
        fallback_reason=None,
    )
    mapped = crop.map_prepared_to_crop(20.0, 15.0)
    assert mapped == (10.0, 10.0)
    assert crop.map_prepared_to_crop(2.0, 15.0) is None


def test_insufficient_coverage_falls_back() -> None:
    # Only one of ten frames has both animals → below complete-coverage policy.
    table = _tracked_pose_table(
        missing_frames={0: set(range(1, 10)), 1: set(range(1, 10))}
    )
    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic",
        available=True,
    )
    window = BulkPoseWindow(pin, frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=120,
        frame_height=90,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE
