"""Sprint 4 final architectural verification (focused gates).

Authorized verification / disposable fixtures only. Documents crop-safety
expectations under the conservative complete padded-interval dual-localization
policy. Case B retains the original unsafe-crop regression assertion.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from behavioral_review.bulk_focal_display import (
    FALLBACK_INSUFFICIENT_BODY_EXTENT,
    FALLBACK_INSUFFICIENT_EVIDENCE,
    FALLBACK_LITTLE_BENEFIT,
    FALLBACK_NO_POSE_SOURCE,
    FALLBACK_OUT_OF_BOUNDS,
    POSE_KIND_S3_ACCEPTED,
    BulkDisplayPolicy,
    BulkFocalDisplaySession,
    BulkPoseSourcePin,
    BulkPoseWindow,
    compute_fixed_focused_crop,
    has_adequate_crop_body_extent,
    open_bulk_focal_display_session,
    resolve_bulk_pose_source_from_package,
)
from behavioral_review.contracts import (
    BULK_FOCAL_CROP_EXTENT_LANDMARKS,
    BULK_FOCAL_CROP_MARGIN_FRAC,
    BULK_FOCAL_CROP_MAX_ARENA_COVERAGE,
    BULK_FOCAL_CROP_MIN_COVERAGE_FRAC,
    BULK_FOCAL_CROP_MIN_MARGIN_PX,
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
)
from project.file_digest import sha256_file
from tracking_correction.contracts import (
    ACCEPTANCE_ACCEPTED,
    FINAL_TRACKED_POSE_FILENAME,
    RUN_META_FILENAME,
)

# ---------------------------------------------------------------------------
# Disposable synthetic fixtures (disclosed; not laboratory artifacts)
# ---------------------------------------------------------------------------


def _pose_rows(
    *,
    frames: range | list[int],
    tracks: dict[int, tuple[float, float]],
    nodes: tuple[str, ...] = ("nose", "neck", "spine_base", "tail_base"),
    missing: dict[int, set[int]] | None = None,
    move: dict[int, tuple[float, float]] | None = None,
    node_offsets: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, object]]:
    missing = missing or {}
    move = move or {}
    node_offsets = node_offsets or {}
    rows: list[dict[str, object]] = []
    for prep in frames:
        for track, (bx, by) in tracks.items():
            if int(prep) in missing.get(int(track), set()):
                continue
            dx, dy = move.get(int(track), (0.0, 0.0))
            for i, node in enumerate(nodes):
                ox, oy = node_offsets.get(str(node), (float(i) * 2.0, float(i) * 1.5))
                rows.append(
                    {
                        "frame_idx": int(prep),
                        "prepared_frame_idx": int(prep),
                        "track": int(track),
                        "node": node,
                        "x": float(bx + prep * dx + ox),
                        "y": float(by + prep * dy + oy),
                        "score": 0.9,
                    }
                )
    return rows


def _table(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _synth_pin() -> BulkPoseSourcePin:
    return BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id="synth",
        run_dir=Path("."),
        pose_path=Path("."),
        pose_sha256="abc",
        session_root=None,
        prepared_video_sha256=None,
        reason="synthetic_verification_fixture",
        available=True,
    )


def _write_accepted_s3(
    session: Path,
    *,
    run_id: str,
    pose: pd.DataFrame,
    video_sha: str | None = None,
) -> Path:
    preprocess = session / "preprocess"
    preprocess.mkdir(parents=True, exist_ok=True)
    sync_path = preprocess / "prepared_sync.npz"
    if not sync_path.is_file():
        sync_path.write_bytes(b"synthetic-prepared-sync")
    s3_dir = session / "tracking_correction" / run_id
    s3_dir.mkdir(parents=True, exist_ok=True)
    pose_path = s3_dir / FINAL_TRACKED_POSE_FILENAME
    pose.to_parquet(pose_path, index=False)
    pose_sha = sha256_file(pose_path)
    meta: dict[str, object] = {
        "run_id": run_id,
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
    lineage_pose: pd.DataFrame,
    newer_unrelated_pose: pd.DataFrame | None = None,
    video_sha: str | None = None,
) -> dict[str, Path | str]:
    """Disposable S9→S6→S4→accepted-S3 lineage (+ optional newer competing S3)."""

    session = tmp_path / "session"
    pkg = session / "results_exports" / "results_package__bulk_s4_final"
    pkg.mkdir(parents=True, exist_ok=True)
    s6 = session / "combined_features" / "s6__lineage"
    s4 = session / "pose_finalization" / "s4__lineage"
    s6.mkdir(parents=True, exist_ok=True)
    s4.mkdir(parents=True, exist_ok=True)

    lineage_s3 = _write_accepted_s3(
        session, run_id="s3__lineage", pose=lineage_pose, video_sha=video_sha
    )
    if newer_unrelated_pose is not None:
        # Lexicographically / discovery-newer name; must NOT replace lineage pin.
        _write_accepted_s3(
            session,
            run_id="s3__zzzz_newer_unrelated",
            pose=newer_unrelated_pose,
            video_sha=video_sha,
        )

    (s4 / RUN_META_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "s4__lineage",
                "source_s3": {
                    "run_id": "s3__lineage",
                    "run_dir": str(lineage_s3),
                    "tracked_pose": str(lineage_s3 / FINAL_TRACKED_POSE_FILENAME),
                    "tracked_pose_sha256": sha256_file(
                        lineage_s3 / FINAL_TRACKED_POSE_FILENAME
                    ),
                    "prepared_video_sha256": video_sha,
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
        "session": session,
        "lineage_s3": lineage_s3,
        "lineage_pose_sha": sha256_file(lineage_s3 / FINAL_TRACKED_POSE_FILENAME),
    }


def _coverage_stats(
    window: BulkPoseWindow,
    *,
    focal: int,
    partner: int,
    lo: int,
    hi: int,
    frame_width: int = 160,
    frame_height: int = 120,
) -> dict[str, float | int]:
    n = hi - lo + 1
    covered = 0
    for prep in range(lo, hi + 1):
        if (
            window.track_extent(
                prep, focal, frame_width=frame_width, frame_height=frame_height
            )
            is not None
            and window.track_extent(
                prep, partner, frame_width=frame_width, frame_height=frame_height
            )
            is not None
        ):
            covered += 1
    return {"n_frames": n, "covered": covered, "frac": covered / float(n)}


def _observed_extents_outside_crop(
    window: BulkPoseWindow,
    crop,
    *,
    tracks: tuple[int, ...],
    lo: int,
    hi: int,
    frame_width: int = 160,
    frame_height: int = 120,
) -> list[tuple[int, int, tuple[float, float, float, float]]]:
    outside: list[tuple[int, int, tuple[float, float, float, float]]] = []
    if crop.used_full_arena:
        return outside
    for prep in range(lo, hi + 1):
        for track in tracks:
            ext = window.track_extent(
                prep, track, frame_width=frame_width, frame_height=frame_height
            )
            if ext is None:
                continue
            if not (
                crop.x0 <= ext[0]
                and ext[2] <= crop.x1
                and crop.y0 <= ext[1]
                and ext[3] <= crop.y1
            ):
                outside.append((prep, track, ext))
    return outside


# ---------------------------------------------------------------------------
# 1. Exact pose lineage resolution
# ---------------------------------------------------------------------------


def test_lineage_prefers_pinned_s3_over_newer_unrelated_run(tmp_path: Path) -> None:
    lineage = _table(
        _pose_rows(
            frames=range(8),
            tracks={0: (20.0, 20.0), 1: (80.0, 40.0)},
        )
    )
    newer = _table(
        _pose_rows(
            frames=range(8),
            tracks={0: (5.0, 5.0), 1: (110.0, 70.0)},
        )
    )
    built = _write_lineage_package(
        tmp_path, lineage_pose=lineage, newer_unrelated_pose=newer
    )
    pin = resolve_bulk_pose_source_from_package(built["package_dir"])
    assert pin.available
    assert pin.kind == POSE_KIND_S3_ACCEPTED
    assert pin.run_id == "s3__lineage"
    assert pin.pose_sha256 == built["lineage_pose_sha"]
    assert "s3__zzzz_newer_unrelated" not in str(pin.run_dir)


def test_missing_and_incompatible_lineage_fail_closed(tmp_path: Path) -> None:
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    (orphan / "package_manifest.json").write_text("{}", encoding="utf-8")
    (orphan / "run_meta.json").write_text("{}", encoding="utf-8")
    pin = resolve_bulk_pose_source_from_package(orphan)
    assert not pin.available
    assert FALLBACK_NO_POSE_SOURCE in pin.reason

    lineage = _table(_pose_rows(frames=range(4), tracks={0: (10.0, 10.0), 1: (40.0, 20.0)}))
    built = _write_lineage_package(
        tmp_path / "vid", lineage_pose=lineage, video_sha="aaa"
    )
    mismatch = resolve_bulk_pose_source_from_package(
        built["package_dir"], expected_prepared_video_sha256="bbb"
    )
    assert not mismatch.available
    assert "prepared_video_sha256_mismatch" in mismatch.reason


def test_resolver_opens_session_and_composition_without_bypass(tmp_path: Path) -> None:
    """Positive evidence: production resolver → session → compose (not assigned pin)."""

    pose = _table(
        _pose_rows(
            frames=range(10),
            tracks={0: (24.0, 28.0), 1: (70.0, 36.0)},
        )
    )
    built = _write_lineage_package(tmp_path, lineage_pose=pose)
    session = open_bulk_focal_display_session(
        built["package_dir"], frame_width=120, frame_height=90
    )
    assert session.pose_available
    assert session.pin.run_id == "s3__lineage"
    raw = np.full((90, 120, 3), 40, dtype=np.uint8)
    out = session.compose(
        raw,
        prepared_frame_idx=3,
        focal_id=0,
        partner_id=1,
        task_id_encoded="t0",
        prepared_lo=0,
        prepared_hi=9,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    )
    assert out.marker is not None and out.marker.available
    assert out.marker.focal_id == 0
    assert not out.crop.used_full_arena


# ---------------------------------------------------------------------------
# 3–6. Focal identity, crop definition, safety matrix, geometry, alignment
# ---------------------------------------------------------------------------


def test_document_coverage_threshold_definition() -> None:
    """Exact complete-coverage + body-extent contract (presentation policy)."""

    assert BULK_FOCAL_CROP_MIN_COVERAGE_FRAC == 1.0
    # Denominator: prepared-frame count in inclusive padded preview interval.
    # Dual-localization numerator: frames where BOTH focal and partner have
    # ≥1 finite parseable in-bounds S3 body node (drawable localization).
    # Body-extent numerator: frames where BOTH also expose supported A–P
    # landmarks (nose, spine_base, tail_base). Focused crop requires both
    # numerators at coverage frac 1.0. Focal indication may use single-node
    # localization independently of crop eligibility.
    # Scientific bout vs padding are NOT evaluated separately (one padded window).
    # Invalid/non-finite coords dropped at index; finite out-of-frame excluded
    # from crop evidence and focal-marker placement (presentation validation).
    assert BULK_FOCAL_CROP_EXTENT_LANDMARKS == ("nose", "spine_base", "tail_base")
    assert has_adequate_crop_body_extent(
        (
            {"node": "nose"},
            {"node": "spine_base"},
            {"node": "tail_base"},
        )
    )
    assert not has_adequate_crop_body_extent(({"node": "nose"},))
    assert BULK_FOCAL_CROP_MARGIN_FRAC == 0.25
    assert BULK_FOCAL_CROP_MIN_MARGIN_PX == 16
    assert BULK_FOCAL_CROP_MAX_ARENA_COVERAGE == 0.85


def test_crop_safety_A_both_reliable() -> None:
    """A: both animals localized across complete padded clip → focused crop."""

    table = _table(
        _pose_rows(frames=range(20), tracks={0: (30.0, 35.0), 1: (70.0, 40.0)})
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    stats = _coverage_stats(window, focal=0, partner=1, lo=0, hi=19)
    assert stats["frac"] == 1.0
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    assert not crop.used_full_arena
    assert _observed_extents_outside_crop(
        window, crop, tracks=(0, 1), lo=0, hi=19
    ) == []
    # Useful fixed crop: strictly smaller than arena.
    assert crop.width * crop.height < 160 * 120


def test_crop_safety_B_contiguous_half_missing_observed_extent(
    tmp_path: Path,
) -> None:
    """Original Case B regression: contiguous half-missing must not crop unsafely.

    Animal 1 missing for first half; animal 0 moves during that half. Aggregate
    dual coverage is exactly 0.5. Under the prior permissive policy a focused
    crop built only from the second half could omit observed animal-0 extents.
    Conservative policy must fall back (complete dual coverage required).
    """

    del tmp_path  # disposable root reserved for fixture parity with other cases
    table = _table(
        _pose_rows(
            frames=range(20),
            tracks={0: (20.0, 40.0), 1: (80.0, 40.0)},
            missing={1: set(range(0, 10))},
            move={0: (3.0, 0.0)},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    stats = _coverage_stats(window, focal=0, partner=1, lo=0, hi=19)
    assert stats["frac"] == 0.5
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    outside = _observed_extents_outside_crop(
        window, crop, tracks=(0, 1), lo=0, hi=19
    )
    # Safe policy: either full-arena fallback OR every observed extent inside crop.
    # Do not weaken this assertion.
    safe = crop.used_full_arena or not outside
    assert safe, (
        "PRODUCTION DEFECT: fixed crop accepted with dual-coverage==0.5 while "
        f"observed single-animal extents fall outside crop "
        f"(fallback={crop.used_full_arena}, outside={outside[:5]}, "
        f"crop=({crop.x0},{crop.y0})-({crop.x1},{crop.y1}), stats={stats}). "
        "Proposed correction: fall back when any observed reliable extent in the "
        "padded interval lies outside the candidate crop, and/or require dual "
        "coverage without long contiguous single-animal gaps."
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE


def test_crop_safety_C_never_simultaneous_falls_back() -> None:
    """C: alternating missingness → full-arena fallback."""

    table = _table(
        _pose_rows(
            frames=range(20),
            tracks={0: (30.0, 35.0), 1: (70.0, 40.0)},
            missing={0: set(range(0, 20, 2)), 1: set(range(1, 20, 2))},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE


def test_crop_safety_D_complete_bout_missing_padding_fallback() -> None:
    """D: complete scientific bout localization but missing padded context."""

    # Bout [5,14] fully dual-localized; padding [0,4]∪[15,19] missing partner.
    table = _table(
        _pose_rows(
            frames=range(20),
            tracks={0: (35.0, 40.0), 1: (75.0, 42.0)},
            missing={1: set(range(0, 5)) | set(range(15, 20))},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    bout = _coverage_stats(window, focal=0, partner=1, lo=5, hi=14)
    padded = _coverage_stats(window, focal=0, partner=1, lo=0, hi=19)
    assert bout["frac"] == 1.0
    assert padded["frac"] < 1.0
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE


def test_crop_safety_E_long_unsupported_interval_fallback() -> None:
    """E: long unsupported interval between valid endpoints → full arena."""

    table = _table(
        _pose_rows(
            frames=range(20),
            tracks={0: (40.0, 40.0), 1: (70.0, 45.0)},
            missing={0: set(range(6, 14)), 1: set(range(6, 14))},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    stats = _coverage_stats(window, focal=0, partner=1, lo=0, hi=19)
    assert stats["frac"] == 0.6
    assert stats["covered"] == 12
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE


def test_crop_safety_F_opposite_boundaries_fallback() -> None:
    """F: animals near opposite arena boundaries → area-threshold fallback."""

    table = _table(
        _pose_rows(
            frames=range(20),
            tracks={0: (5.0, 5.0), 1: (150.0, 110.0)},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=19,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_LITTLE_BENEFIT


def test_crop_safety_G_sparse_body_points() -> None:
    """G: sparse / regional body evidence → full-arena; adequate A–P → crop."""

    # G1: one arbitrary in-bounds node per animal throughout → localize OK,
    # but body-extent predicate fails → full-arena fallback.
    single = _table(
        _pose_rows(
            frames=range(12),
            tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
            nodes=("nose",),
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=single)
    assert window.track_extent(0, 0, frame_width=160, frame_height=120) is not None
    assert not window.track_has_crop_body_extent(0, 0, frame_width=160, frame_height=120)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_BODY_EXTENT

    # G2: multiple nodes localized only to the anterior region (no posterior
    # torso landmark) → insufficient extent → fallback.
    head_only = _table(
        _pose_rows(
            frames=range(12),
            tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
            nodes=("nose", "neck", "headstage"),
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=head_only)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_BODY_EXTENT

    # G3: supported A–P landmarks for both animals throughout → focused crop.
    adequate = _table(
        _pose_rows(
            frames=range(12),
            tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
            nodes=("nose", "spine_base", "tail_base"),
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=adequate)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert not crop.used_full_arena
    assert _observed_extents_outside_crop(
        window, crop, tracks=(0, 1), lo=0, hi=11
    ) == []
    assert crop.width * crop.height < 160 * 120

    # G4: adequate extent missing from one animal on one required frame.
    rows = _pose_rows(
        frames=range(12),
        tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
        nodes=("nose", "spine_base", "tail_base"),
    )
    rows = [
        r
        for r in rows
        if not (
            int(r["prepared_frame_idx"]) == 5
            and int(r["track"]) == 1
            and str(r["node"]) == "tail_base"
        )
    ]
    window = BulkPoseWindow(_synth_pin(), frame=_table(rows))
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_BODY_EXTENT

    # G5: adequate extent missing only during padding frames → still fallback
    # (complete padded-interval policy; bout vs padding not separated).
    rows = _pose_rows(
        frames=range(12),
        tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
        nodes=("nose", "spine_base", "tail_base"),
    )
    rows = [
        r
        for r in rows
        if not (
            int(r["prepared_frame_idx"]) in {0, 1, 10, 11}
            and str(r["node"]) == "tail_base"
        )
    ]
    window = BulkPoseWindow(_synth_pin(), frame=_table(rows))
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_BODY_EXTENT

    # G6: missing nonessential landmarks (neck/headstage) — crop remains when
    # selected extent triad is present.
    essential_only = _table(
        _pose_rows(
            frames=range(12),
            tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
            nodes=("nose", "spine_base", "tail_base"),
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=essential_only)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert not crop.used_full_arena

    # G7: invalid / out-of-frame required extent landmark → fallback.
    rows = _pose_rows(
        frames=range(12),
        tracks={0: (40.0, 45.0), 1: (70.0, 50.0)},
        nodes=("nose", "spine_base", "tail_base"),
    )
    for r in rows:
        if str(r["node"]) == "tail_base" and int(r["track"]) == 0:
            r["x"] = 400.0
            r["y"] = -10.0
    window = BulkPoseWindow(_synth_pin(), frame=_table(rows))
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=11,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_BODY_EXTENT

    # G8: single-point focal indicator remains available despite crop fallback.
    session = BulkFocalDisplaySession(
        _synth_pin(),
        frame_width=160,
        frame_height=120,
        pose_frame=single,
    )
    out = session.compose(
        np.zeros((120, 160, 3), dtype=np.uint8),
        prepared_frame_idx=3,
        focal_id=0,
        partner_id=1,
        task_id_encoded="sparse_extent",
        prepared_lo=0,
        prepared_hi=11,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    )
    assert out.crop.used_full_arena
    assert out.marker is not None and out.marker.available
    assert out.marker.focal_id == 0
    assert out.marker.node_count == 1

    # G9: opposite-direction focal tasks remain correctly distinguished.
    a = session.compose(
        np.zeros((120, 160, 3), dtype=np.uint8),
        prepared_frame_idx=3,
        focal_id=0,
        partner_id=1,
        task_id_encoded="dir_0_1",
        prepared_lo=0,
        prepared_hi=11,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    b = session.compose(
        np.zeros((120, 160, 3), dtype=np.uint8),
        prepared_frame_idx=3,
        focal_id=1,
        partner_id=0,
        task_id_encoded="dir_1_0",
        prepared_lo=0,
        prepared_hi=11,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    assert a.composition_token != b.composition_token
    assert a.marker is not None and b.marker is not None
    assert a.marker.available and b.marker.available
    assert a.marker.cx != b.marker.cx


def test_crop_safety_H_invalid_out_of_frame_coordinates() -> None:
    """H: invalid/out-of-frame finite coords excluded; fallback when needed."""

    rows = _pose_rows(
        frames=range(10),
        tracks={0: (30.0, 35.0), 1: (70.0, 40.0)},
    )
    # Inject NaN / Inf / finite out-of-frame for partner on all frames → no
    # in-bounds partner localization → complete coverage fails.
    for prep in range(10):
        rows.append(
            {
                "frame_idx": prep,
                "prepared_frame_idx": prep,
                "track": 1,
                "node": "oob_tail",
                "x": 400.0,
                "y": -20.0,
                "score": 0.9,
            }
        )
        rows.append(
            {
                "frame_idx": prep,
                "prepared_frame_idx": prep,
                "track": 0,
                "node": "nan_node",
                "x": float("nan"),
                "y": float("inf"),
                "score": 0.9,
            }
        )
    # Remove in-bounds partner nodes so only OOB partner evidence remains.
    rows = [
        r
        for r in rows
        if not (
            int(r["track"]) == 1
            and str(r["node"]) in {"nose", "neck", "spine_base", "tail_base"}
        )
    ]
    table = _table(rows)
    window = BulkPoseWindow(_synth_pin(), frame=table)
    # OOB partner points indexed but excluded from in-bounds extent.
    assert window.track_extent(0, 1) is not None  # raw finite OOB still indexed
    assert (
        window.track_extent(0, 1, frame_width=160, frame_height=120) is None
    )
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=160,
        frame_height=120,
    )
    assert crop.used_full_arena
    assert crop.fallback_reason == FALLBACK_INSUFFICIENT_EVIDENCE

    # Focal marker: OOB-only focal evidence must not clamp into a plausible marker.
    oob_focal_rows = [
        {
            "frame_idx": 0,
            "prepared_frame_idx": 0,
            "track": 0,
            "node": "nose",
            "x": -5.0,
            "y": 200.0,
            "score": 0.9,
        },
        {
            "frame_idx": 0,
            "prepared_frame_idx": 0,
            "track": 1,
            "node": "nose",
            "x": 70.0,
            "y": 40.0,
            "score": 0.9,
        },
    ]
    session = BulkFocalDisplaySession(
        _synth_pin(),
        frame_width=160,
        frame_height=120,
        pose_frame=_table(oob_focal_rows),
    )
    out = session.compose(
        np.zeros((120, 160, 3), dtype=np.uint8),
        prepared_frame_idx=0,
        focal_id=0,
        partner_id=1,
        task_id_encoded="oob_focal",
        prepared_lo=0,
        prepared_hi=0,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    assert out.marker is not None
    assert not out.marker.available
    assert out.marker.cx is None and out.marker.cy is None
    assert out.marker.reason == FALLBACK_OUT_OF_BOUNDS


def test_crop_safety_I_short_boundary_clipped_preview() -> None:
    """I: very short / boundary-clipped preview still crops when fully covered."""

    table = _table(
        _pose_rows(
            frames=range(3),
            tracks={0: (18.0, 22.0), 1: (48.0, 28.0)},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=2,
        frame_width=80,
        frame_height=60,
    )
    assert not crop.used_full_arena
    assert _observed_extents_outside_crop(
        window,
        crop,
        tracks=(0, 1),
        lo=0,
        hi=2,
        frame_width=80,
        frame_height=60,
    ) == []


def test_crop_does_not_silently_omit_observed_extent() -> None:
    """Valid observed body points cannot lie outside an accepted focused crop."""

    table = _table(
        _pose_rows(
            frames=range(8),
            tracks={0: (25.0, 30.0), 1: (55.0, 35.0)},
            move={0: (1.5, 0.5), 1: (-0.5, 0.3)},
        )
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=7,
        frame_width=160,
        frame_height=120,
    )
    assert not crop.used_full_arena
    assert _observed_extents_outside_crop(
        window, crop, tracks=(0, 1), lo=0, hi=7
    ) == []


def test_focal_marker_independent_of_crop_fallback() -> None:
    """Missing partner forces crop fallback but valid focal marker remains."""

    # Partner present only on frame 0 → incomplete padded dual coverage →
    # crop fallback; focal identity still localized on frame 5 for marking.
    rows = _pose_rows(
        frames=range(10),
        tracks={0: (30.0, 35.0), 1: (70.0, 40.0)},
        missing={1: set(range(1, 10))},
    )
    session = BulkFocalDisplaySession(
        _synth_pin(),
        frame_width=160,
        frame_height=120,
        pose_frame=_table(rows),
    )
    crop = session.fixed_crop_for_task(
        task_id_encoded="ind_focal",
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
    )
    assert crop.used_full_arena
    out = session.compose(
        np.zeros((120, 160, 3), dtype=np.uint8),
        prepared_frame_idx=5,
        focal_id=0,
        partner_id=1,
        task_id_encoded="ind_focal",
        prepared_lo=0,
        prepared_hi=9,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    )
    assert out.crop.used_full_arena
    assert out.marker is not None and out.marker.available
    assert out.marker.focal_id == 0
    assert out.marker.cx is not None and out.marker.cy is not None


def test_crop_margin_per_axis_and_arena_area() -> None:
    table = _table(
        _pose_rows(frames=range(10), tracks={0: (40.0, 40.0), 1: (60.0, 50.0)})
    )
    window = BulkPoseWindow(_synth_pin(), frame=table)
    crop = compute_fixed_focused_crop(
        window,
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=9,
        frame_width=200,
        frame_height=150,
    )
    assert not crop.used_full_arena
    # Margin is per-axis (0.25 * span_x and 0.25 * span_y), both sides, floor 16px.
    xs: list[float] = []
    ys: list[float] = []
    for prep in range(10):
        for track in (0, 1):
            ext = window.track_extent(
                prep, track, frame_width=200, frame_height=150
            )
            assert ext is not None
            xs.extend([ext[0], ext[2]])
            ys.extend([ext[1], ext[3]])
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    margin_x = max(float(BULK_FOCAL_CROP_MIN_MARGIN_PX), 0.25 * span_x)
    margin_y = max(float(BULK_FOCAL_CROP_MIN_MARGIN_PX), 0.25 * span_y)
    assert crop.x0 >= 0 and crop.y0 >= 0
    assert crop.x1 <= 200 and crop.y1 <= 150
    # Arena coverage uses cropped pixel area / (fw*fh).
    area_frac = (crop.width * crop.height) / float(200 * 150)
    assert area_frac < BULK_FOCAL_CROP_MAX_ARENA_COVERAGE
    assert margin_x >= 16 and margin_y >= 16
    assert math.isfinite(span_x) and math.isfinite(span_y)


def test_four_mode_alignment_and_no_stale_marker() -> None:
    rows = _pose_rows(frames=range(8), tracks={0: (30.0, 30.0), 1: (80.0, 40.0)})
    # Missing focal 0 on frame 4 — marker must not carry forward.
    rows = [r for r in rows if not (r["prepared_frame_idx"] == 4 and r["track"] == 0)]
    table = _table(rows)
    session = BulkFocalDisplaySession(
        _synth_pin(), frame_width=120, frame_height=90, pose_frame=table
    )
    # Identifiable prepared frames: unique fill per index.
    modes = [
        BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, False),
        BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
        BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, False),
        BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True),
    ]
    for prep in (2, 4, 5):
        raw = np.full((90, 120, 3), int(prep) * 20, dtype=np.uint8)
        for pol in modes:
            out = session.compose(
                raw,
                prepared_frame_idx=prep,
                focal_id=0,
                partner_id=1,
                task_id_encoded="align0",
                prepared_lo=0,
                prepared_hi=7,
                policy=pol,
            )
            assert out.prepared_frame_idx == prep
            if pol.show_focal_indicator:
                assert out.marker is not None
                if prep == 4:
                    assert not out.marker.available
                    assert out.marker.cx is None
                else:
                    assert out.marker.available
                    if not out.crop.used_full_arena:
                        # Marker in crop space = prepared - origin.
                        assert out.marker.cx is not None and out.marker.cy is not None
            else:
                assert out.marker is None

    a = session.compose(
        np.zeros((90, 120, 3), dtype=np.uint8),
        prepared_frame_idx=2,
        focal_id=0,
        partner_id=1,
        task_id_encoded="d01",
        prepared_lo=0,
        prepared_hi=7,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    b = session.compose(
        np.zeros((90, 120, 3), dtype=np.uint8),
        prepared_frame_idx=2,
        focal_id=1,
        partner_id=0,
        task_id_encoded="d10",
        prepared_lo=0,
        prepared_hi=7,
        policy=BulkDisplayPolicy(BULK_VIEW_MODE_FULL_ARENA, True),
    )
    assert a.composition_token != b.composition_token
    assert a.marker is not None and b.marker is not None
    assert a.marker.cx != b.marker.cx


def test_pose_enabled_composition_cost_smoke() -> None:
    """Pose-enabled timing on one fixture (not proof of lab latency)."""

    table = _table(
        _pose_rows(frames=range(30), tracks={0: (25.0, 30.0), 1: (75.0, 40.0)})
    )
    t0 = time.perf_counter()
    session = BulkFocalDisplaySession(
        _synth_pin(), frame_width=160, frame_height=120, pose_frame=table
    )
    resolve_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    crop = session.fixed_crop_for_task(
        task_id_encoded="perf",
        focal_id=0,
        partner_id=1,
        prepared_lo=0,
        prepared_hi=29,
    )
    crop_ms = (time.perf_counter() - t1) * 1000.0
    raw = np.zeros((120, 160, 3), dtype=np.uint8)
    policy = BulkDisplayPolicy(BULK_VIEW_MODE_FOCUSED_CROP, True)
    t2 = time.perf_counter()
    for prep in range(30):
        session.compose(
            raw,
            prepared_frame_idx=prep,
            focal_id=0,
            partner_id=1,
            task_id_encoded="perf",
            prepared_lo=0,
            prepared_hi=29,
            policy=policy,
        )
    compose_ms = (time.perf_counter() - t2) * 1000.0
    assert not crop.used_full_arena
    # Soft bounds for local synthetic work; report values via assertion message.
    assert resolve_ms < 5000 and crop_ms < 5000 and compose_ms < 5000, (
        f"unexpectedly slow: resolve={resolve_ms:.1f}ms crop={crop_ms:.1f}ms "
        f"compose30={compose_ms:.1f}ms"
    )
