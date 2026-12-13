"""Sprint 4 presentation-only focal identity indication and fixed focused crop.

Presentation geometry only. Never mutates science, journals, decision stores,
or pose/video artifacts. Pose access is lineage-compatible with the pinned S9
package (S6→S4→accepted-S3 preferred; never newest-run auto-selection).
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from behavioral_review.contracts import (
    BULK_FOCAL_CROP_EXTENT_LANDMARKS,
    BULK_FOCAL_CROP_MARGIN_FRAC,
    BULK_FOCAL_CROP_MAX_ARENA_COVERAGE,
    BULK_FOCAL_CROP_MIN_COVERAGE_FRAC,
    BULK_FOCAL_CROP_MIN_MARGIN_PX,
    BULK_VIEW_MODE_FOCUSED_CROP,
    BULK_VIEW_MODE_FULL_ARENA,
    BULK_VIEW_MODES,
    InspectionError,
)
from tracking_correction.contracts import (
    ACCEPTANCE_ACCEPTED,
    FINAL_TRACKED_POSE_FILENAME,
    RUN_META_FILENAME,
)
from tracking_correction.review import TRACK_COLORS_BGR

_TRACK_LABEL = re.compile(r"^(?:track_)?(\d+)$", re.IGNORECASE)

_OUTLINE_BGR = (20, 20, 20)
_HALO_BGR = (245, 245, 245)
_FALLBACK_BADGE_BGR = (180, 180, 180)

POSE_KIND_S3_ACCEPTED = "s3_accepted_tracked"
POSE_KIND_UNAVAILABLE = "unavailable"

FALLBACK_NO_POSE_SOURCE = "no_compatible_pose_source"
FALLBACK_IDENTITY_MISSING = "identity_absent_in_pose"
FALLBACK_INSUFFICIENT_EVIDENCE = "insufficient_reliable_evidence"
FALLBACK_INSUFFICIENT_BODY_EXTENT = "insufficient_body_extent"
FALLBACK_INVALID_CROP = "invalid_crop_geometry"
FALLBACK_LITTLE_BENEFIT = "crop_covers_most_of_arena"
FALLBACK_OUT_OF_BOUNDS = "pose_outside_prepared_bounds"
FALLBACK_FRAME_UNMAPPED = "frame_unmapped_to_pose"


@dataclass(frozen=True, slots=True)
class BulkDisplayPolicy:
    """Independent viewing-mode and focal-indicator presentation switches."""

    viewing_mode: str = BULK_VIEW_MODE_FULL_ARENA
    show_focal_indicator: bool = True

    def normalized(self) -> BulkDisplayPolicy:
        mode = str(self.viewing_mode).strip().lower() or BULK_VIEW_MODE_FULL_ARENA
        if mode not in BULK_VIEW_MODES:
            raise InspectionError(
                f"Unsupported bulk viewing mode={self.viewing_mode!r}. "
                f"Supported: {sorted(BULK_VIEW_MODES)}."
            )
        return BulkDisplayPolicy(
            viewing_mode=mode,
            show_focal_indicator=bool(self.show_focal_indicator),
        )

    def composition_token(self) -> str:
        pol = self.normalized()
        ind = "focal_on" if pol.show_focal_indicator else "focal_off"
        return f"{pol.viewing_mode}:{ind}"


@dataclass(frozen=True, slots=True)
class BulkPoseSourcePin:
    """Lineage-compatible pose pin for presentation (not scientific authority)."""

    kind: str
    run_id: str
    run_dir: Path
    pose_path: Path
    pose_sha256: str
    session_root: Path | None
    prepared_video_sha256: str | None
    reason: str
    available: bool = True


@dataclass(frozen=True, slots=True)
class FocalMarkerGeometry:
    """Prepared-video-pixel focal marker for one displayed frame."""

    available: bool
    focal_id: int
    cx: float | None
    cy: float | None
    radius: float | None
    label: str
    reason: str | None = None
    node_count: int = 0


@dataclass(frozen=True, slots=True)
class FixedCropRect:
    """Axis-aligned crop in prepared-video pixel space (inclusive-exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int
    frame_width: int
    frame_height: int
    used_full_arena: bool
    fallback_reason: str | None = None

    @property
    def width(self) -> int:
        return max(0, int(self.x1) - int(self.x0))

    @property
    def height(self) -> int:
        return max(0, int(self.y1) - int(self.y0))

    def contains_point(self, x: float, y: float) -> bool:
        return (
            float(self.x0) <= float(x) < float(self.x1)
            and float(self.y0) <= float(y) < float(self.y1)
        )

    def map_prepared_to_crop(
        self, x: float, y: float
    ) -> tuple[float, float] | None:
        if self.used_full_arena:
            return float(x), float(y)
        if not self.contains_point(x, y):
            return None
        return float(x) - float(self.x0), float(y) - float(self.y0)


@dataclass(frozen=True, slots=True)
class ComposedBulkPreview:
    """Task-specific composed preview frame plus presentation notes."""

    image_bgr: np.ndarray
    prepared_frame_idx: int
    focal_id: int
    partner_id: int
    policy: BulkDisplayPolicy
    crop: FixedCropRect
    marker: FocalMarkerGeometry | None
    notes: tuple[str, ...] = ()
    composition_token: str = ""


def normalize_bulk_viewing_mode(mode: str | None) -> str:
    value = str(mode or BULK_VIEW_MODE_FULL_ARENA).strip().lower()
    if value not in BULK_VIEW_MODES:
        raise InspectionError(
            f"Unsupported bulk viewing mode={mode!r}. "
            f"Supported: {sorted(BULK_VIEW_MODES)}."
        )
    return value


def resolve_bulk_pose_source_from_package(
    package_dir: Path | str,
    *,
    expected_prepared_video_sha256: str | None = None,
) -> BulkPoseSourcePin:
    """Resolve lineage-compatible accepted S3 tracked pose for an S9 package.

    Walks S6→S4→source_s3 pins recorded on the package lineage. Never selects
    the newest S3/S4 run from the session directory. Returns an unavailable pin
    (``available=False``) when lineage/identity cannot be established — callers
    must fall back to full arena without inventing a marker.
    """

    pkg = Path(package_dir).expanduser().resolve()
    lineage = _lineage_s3_from_s9_package(pkg)
    if lineage is None:
        return BulkPoseSourcePin(
            kind=POSE_KIND_UNAVAILABLE,
            run_id="",
            run_dir=pkg,
            pose_path=pkg,
            pose_sha256="",
            session_root=None,
            prepared_video_sha256=expected_prepared_video_sha256,
            reason=FALLBACK_NO_POSE_SOURCE,
            available=False,
        )

    run_dir = Path(lineage["run_dir"]).expanduser().resolve()
    try:
        validated = _validate_accepted_tracked_pose(run_dir)
    except InspectionError as exc:
        return BulkPoseSourcePin(
            kind=POSE_KIND_UNAVAILABLE,
            run_id=str(lineage.get("run_id") or run_dir.name),
            run_dir=run_dir,
            pose_path=run_dir / FINAL_TRACKED_POSE_FILENAME,
            pose_sha256="",
            session_root=lineage.get("session_root"),
            prepared_video_sha256=expected_prepared_video_sha256,
            reason=f"{FALLBACK_NO_POSE_SOURCE}:{exc}",
            available=False,
        )

    pin = BulkPoseSourcePin(
        kind=POSE_KIND_S3_ACCEPTED,
        run_id=validated["run_id"],
        run_dir=run_dir,
        pose_path=validated["pose_path"],
        pose_sha256=validated["pose_sha256"],
        session_root=lineage.get("session_root"),
        prepared_video_sha256=expected_prepared_video_sha256,
        reason=(
            "Using S6→S4 lineage-pinned accepted S3 tracked_pose "
            f"(run_id={validated['run_id']})."
        ),
        available=True,
    )
    if (
        expected_prepared_video_sha256
        and lineage.get("prepared_video_sha256")
        and str(lineage["prepared_video_sha256"]) != str(expected_prepared_video_sha256)
    ):
        return BulkPoseSourcePin(
            kind=POSE_KIND_UNAVAILABLE,
            run_id=pin.run_id,
            run_dir=pin.run_dir,
            pose_path=pin.pose_path,
            pose_sha256=pin.pose_sha256,
            session_root=pin.session_root,
            prepared_video_sha256=expected_prepared_video_sha256,
            reason=(
                f"{FALLBACK_NO_POSE_SOURCE}:prepared_video_sha256_mismatch"
            ),
            available=False,
        )
    return pin


class BulkPoseWindow:
    """Bounded prepared-frame window over accepted S3 tracked pose.

    Coordinates are prepared-video pixels. Track integers bind directly to
    ``BulkTask.focal_id`` / ``partner_id`` (same identity grain as exclusive
    S8/S9 rows). No confidence thresholding; finite xy + parseable track are
    the reliability gate (matches overlay S3 drawable policy).
    """

    def __init__(
        self,
        pin: BulkPoseSourcePin,
        *,
        prepared_frame_lo: int | None = None,
        prepared_frame_hi: int | None = None,
        frame: pd.DataFrame | None = None,
    ) -> None:
        self._pin = pin
        self._lock = threading.RLock()
        self._by_prepared: dict[int, dict[int, list[dict[str, Any]]]] = {}
        self._load_error: str | None = None
        self._prepared_lo = (
            None if prepared_frame_lo is None else int(prepared_frame_lo)
        )
        self._prepared_hi = (
            None if prepared_frame_hi is None else int(prepared_frame_hi)
        )
        if not pin.available:
            self._load_error = pin.reason or FALLBACK_NO_POSE_SOURCE
            return
        try:
            table = frame if frame is not None else pd.read_parquet(pin.pose_path)
            self._index_table(table)
        except Exception as exc:  # noqa: BLE001 - presentation fallback
            self._load_error = f"Failed to load tracked pose: {exc}"
            self._by_prepared = {}

    @property
    def pin(self) -> BulkPoseSourcePin:
        return self._pin

    @property
    def available(self) -> bool:
        return self._load_error is None and bool(self._by_prepared)

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def tracks_present(self) -> frozenset[int]:
        with self._lock:
            tracks: set[int] = set()
            for frame_map in self._by_prepared.values():
                tracks.update(frame_map.keys())
            return frozenset(tracks)

    def points_for_track(
        self, prepared_frame_idx: int, track_id: int
    ) -> tuple[dict[str, Any], ...]:
        with self._lock:
            frame_map = self._by_prepared.get(int(prepared_frame_idx))
            if not frame_map:
                return ()
            return tuple(frame_map.get(int(track_id), ()))

    def focal_marker(
        self,
        prepared_frame_idx: int,
        focal_id: int,
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> FocalMarkerGeometry:
        """Centroid + radius of reliable body nodes for the task focal identity.

        When prepared-frame dimensions are provided, finite coordinates outside
        ``[0, width) × [0, height)`` are excluded. Out-of-frame evidence must not
        become a marker via clamping.
        """

        label = f"focal {int(focal_id)}"
        if not self.available:
            return FocalMarkerGeometry(
                available=False,
                focal_id=int(focal_id),
                cx=None,
                cy=None,
                radius=None,
                label=label,
                reason=self._load_error or FALLBACK_NO_POSE_SOURCE,
            )
        points = self.points_for_track(prepared_frame_idx, focal_id)
        if frame_width is not None and frame_height is not None:
            fw, fh = int(frame_width), int(frame_height)
            points = tuple(
                p
                for p in points
                if _in_prepared_bounds(float(p["x"]), float(p["y"]), fw, fh)
            )
        if not points:
            # Distinguish unmapped frame vs identity absent across window.
            with self._lock:
                any_frame = any(
                    int(focal_id) in frame_map
                    for frame_map in self._by_prepared.values()
                )
            reason = (
                FALLBACK_FRAME_UNMAPPED if any_frame else FALLBACK_IDENTITY_MISSING
            )
            if frame_width is not None and frame_height is not None and any_frame:
                # Present rows existed but none survived in-bounds validation.
                raw_points = self.points_for_track(prepared_frame_idx, focal_id)
                if raw_points:
                    reason = FALLBACK_OUT_OF_BOUNDS
            return FocalMarkerGeometry(
                available=False,
                focal_id=int(focal_id),
                cx=None,
                cy=None,
                radius=None,
                label=label,
                reason=reason,
            )
        xs = [float(p["x"]) for p in points]
        ys = [float(p["y"]) for p in points]
        cx = float(sum(xs) / len(xs))
        cy = float(sum(ys) / len(ys))
        # Prefer nose/neck for a stable badge anchor when present.
        preferred = None
        for name in ("nose", "neck", "spine_base"):
            for p in points:
                if str(p.get("node")) == name:
                    preferred = p
                    break
            if preferred is not None:
                break
        if preferred is not None:
            cx = float(preferred["x"])
            cy = float(preferred["y"])
        # Radius from body extent (not nose-only).
        span = max(max(xs) - min(xs), max(ys) - min(ys), 8.0)
        radius = max(10.0, 0.55 * float(span) + 6.0)
        return FocalMarkerGeometry(
            available=True,
            focal_id=int(focal_id),
            cx=cx,
            cy=cy,
            radius=radius,
            label=label,
            node_count=len(points),
        )

    def track_points_in_bounds(
        self,
        prepared_frame_idx: int,
        track_id: int,
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Finite reliable nodes for one identity/frame, optionally in-bounds."""

        points = self.points_for_track(prepared_frame_idx, track_id)
        if frame_width is not None and frame_height is not None:
            fw, fh = int(frame_width), int(frame_height)
            points = tuple(
                p
                for p in points
                if _in_prepared_bounds(float(p["x"]), float(p["y"]), fw, fh)
            )
        return points

    def track_extent(
        self,
        prepared_frame_idx: int,
        track_id: int,
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> tuple[float, float, float, float] | None:
        """Axis-aligned extent of reliable body nodes for one identity/frame.

        Sufficient **localization** evidence (existing S3 drawable contract, plus
        presentation bounds when dimensions are provided):

        - parseable track identity;
        - finite ``x,y`` (NaN/Inf excluded at index time);
        - when ``frame_width``/``frame_height`` are set, coordinates must lie in
          prepared-video half-open bounds ``[0, width) × [0, height)``.

        No confidence threshold, interpolation, or S4 reconstruction. A single
        surviving node yields a degenerate (point) extent and remains valid for
        **focal-indicator** placement. Focused **crop** eligibility additionally
        requires :func:`has_adequate_crop_body_extent` for both identities on
        every padded-interval frame (see ``compute_fixed_focused_crop``).
        """

        points = self.track_points_in_bounds(
            prepared_frame_idx,
            track_id,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if not points:
            return None
        xs = [float(p["x"]) for p in points]
        ys = [float(p["y"]) for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    def track_has_crop_body_extent(
        self,
        prepared_frame_idx: int,
        track_id: int,
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> bool:
        """True when supported anterior/central/posterior landmarks are in-bounds."""

        return has_adequate_crop_body_extent(
            self.track_points_in_bounds(
                prepared_frame_idx,
                track_id,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        )

    def _index_table(self, table: pd.DataFrame) -> None:
        required = {"node", "x", "y"}
        if not required.issubset(set(table.columns)):
            raise InspectionError(
                f"Tracked pose missing columns {sorted(required - set(table.columns))}."
            )
        if "track" not in table.columns:
            raise InspectionError("Tracked pose missing required track column.")
        if "prepared_frame_idx" in table.columns:
            keys = pd.to_numeric(table["prepared_frame_idx"], errors="coerce")
        else:
            keys = pd.to_numeric(table["frame_idx"], errors="coerce")
        work = table.assign(_prepared_key=keys).dropna(subset=["_prepared_key"])
        work["_prepared_key"] = work["_prepared_key"].astype(np.int64)
        if self._prepared_lo is not None and self._prepared_hi is not None:
            lo, hi = int(self._prepared_lo), int(self._prepared_hi)
            work = work.loc[
                (work["_prepared_key"] >= lo) & (work["_prepared_key"] <= hi)
            ].copy()
        by_prepared: dict[int, dict[int, list[dict[str, Any]]]] = {}
        # Avoid itertuples: underscore helper columns are omitted from namedtuples.
        records = work.loc[:, ["_prepared_key", "track", "node", "x", "y"]].to_numpy(
            dtype=object, copy=False
        )
        for prep_raw, track_raw, node_raw, x_raw, y_raw in records:
            xy = _finite_xy(x_raw, y_raw)
            if xy is None:
                continue
            track = _parse_track_index(track_raw)
            if track is None:
                continue
            try:
                prep = int(prep_raw)
            except (TypeError, ValueError):
                continue
            by_prepared.setdefault(prep, {}).setdefault(int(track), []).append(
                {
                    "track": int(track),
                    "node": str(node_raw),
                    "x": xy[0],
                    "y": xy[1],
                }
            )
        self._by_prepared = by_prepared
        if not by_prepared:
            self._load_error = FALLBACK_INSUFFICIENT_EVIDENCE


class BulkFocalDisplaySession:
    """Source-scoped presentation session with bounded crop geometry cache."""

    def __init__(
        self,
        pin: BulkPoseSourcePin,
        *,
        frame_width: int,
        frame_height: int,
        pose_frame: pd.DataFrame | None = None,
    ) -> None:
        self._pin = pin
        self._frame_width = int(frame_width)
        self._frame_height = int(frame_height)
        self._pose_frame = pose_frame
        self._lock = threading.RLock()
        self._windows: dict[tuple[int, int], BulkPoseWindow] = {}
        self._crops: dict[tuple[str, int, int, int, int], FixedCropRect] = {}

    @property
    def pin(self) -> BulkPoseSourcePin:
        return self._pin

    @property
    def pose_available(self) -> bool:
        return bool(self._pin.available)

    def window_for(
        self, prepared_lo: int, prepared_hi: int
    ) -> BulkPoseWindow:
        key = (int(prepared_lo), int(prepared_hi))
        with self._lock:
            existing = self._windows.get(key)
            if existing is not None:
                return existing
            window = BulkPoseWindow(
                self._pin,
                prepared_frame_lo=prepared_lo,
                prepared_frame_hi=prepared_hi,
                frame=self._pose_frame,
            )
            self._windows[key] = window
            # Bound source-scoped window cache (presentation only).
            while len(self._windows) > 64:
                self._windows.pop(next(iter(self._windows)))
            return window

    def fixed_crop_for_task(
        self,
        *,
        task_id_encoded: str,
        focal_id: int,
        partner_id: int,
        prepared_lo: int,
        prepared_hi: int,
    ) -> FixedCropRect:
        cache_key = (
            str(task_id_encoded),
            int(focal_id),
            int(partner_id),
            int(prepared_lo),
            int(prepared_hi),
        )
        with self._lock:
            cached = self._crops.get(cache_key)
            if cached is not None:
                return cached
        window = self.window_for(prepared_lo, prepared_hi)
        crop = compute_fixed_focused_crop(
            window,
            focal_id=int(focal_id),
            partner_id=int(partner_id),
            prepared_lo=int(prepared_lo),
            prepared_hi=int(prepared_hi),
            frame_width=self._frame_width,
            frame_height=self._frame_height,
        )
        with self._lock:
            self._crops[cache_key] = crop
            while len(self._crops) > 256:
                self._crops.pop(next(iter(self._crops)))
        return crop

    def compose(
        self,
        raw_bgr: np.ndarray,
        *,
        prepared_frame_idx: int,
        focal_id: int,
        partner_id: int,
        task_id_encoded: str,
        prepared_lo: int,
        prepared_hi: int,
        policy: BulkDisplayPolicy,
    ) -> ComposedBulkPreview:
        pol = policy.normalized()
        crop = self.fixed_crop_for_task(
            task_id_encoded=task_id_encoded,
            focal_id=focal_id,
            partner_id=partner_id,
            prepared_lo=prepared_lo,
            prepared_hi=prepared_hi,
        )
        if pol.viewing_mode != BULK_VIEW_MODE_FOCUSED_CROP:
            crop = full_arena_crop(
                self._frame_width,
                self._frame_height,
                fallback_reason=None,
            )
        elif crop.used_full_arena:
            # Focused mode requested but geometry fell back.
            pass

        window = self.window_for(prepared_lo, prepared_hi)
        marker = window.focal_marker(
            prepared_frame_idx,
            focal_id,
            frame_width=self._frame_width,
            frame_height=self._frame_height,
        )
        notes: list[str] = []
        if not self._pin.available:
            notes.append(self._pin.reason or FALLBACK_NO_POSE_SOURCE)
        if crop.used_full_arena and crop.fallback_reason:
            notes.append(str(crop.fallback_reason))
        if pol.show_focal_indicator and not marker.available and marker.reason:
            notes.append(str(marker.reason))

        canvas = np.ascontiguousarray(raw_bgr)
        if (
            pol.viewing_mode == BULK_VIEW_MODE_FOCUSED_CROP
            and not crop.used_full_arena
        ):
            canvas = canvas[crop.y0 : crop.y1, crop.x0 : crop.x1].copy()
        else:
            canvas = canvas.copy()

        drawn_marker: FocalMarkerGeometry | None = None
        if pol.show_focal_indicator:
            if marker.available and marker.cx is not None and marker.cy is not None:
                mapped = crop.map_prepared_to_crop(marker.cx, marker.cy)
                if mapped is None:
                    notes.append(FALLBACK_OUT_OF_BOUNDS)
                    _draw_fallback_badge(canvas, "focal pose unavailable")
                else:
                    mx, my = mapped
                    radius = float(marker.radius or 12.0)
                    if not crop.used_full_arena:
                        # Keep halo readable after crop without inventing science.
                        radius = max(8.0, radius)
                    _draw_focal_halo(
                        canvas,
                        cx=mx,
                        cy=my,
                        radius=radius,
                        track=int(focal_id),
                        label=marker.label,
                    )
                    drawn_marker = FocalMarkerGeometry(
                        available=True,
                        focal_id=int(focal_id),
                        cx=mx,
                        cy=my,
                        radius=radius,
                        label=marker.label,
                        node_count=marker.node_count,
                    )
            else:
                _draw_fallback_badge(
                    canvas,
                    "focal pose unavailable"
                    if marker.reason
                    else "focal indicator unavailable",
                )
                drawn_marker = marker

        return ComposedBulkPreview(
            image_bgr=canvas,
            prepared_frame_idx=int(prepared_frame_idx),
            focal_id=int(focal_id),
            partner_id=int(partner_id),
            policy=pol,
            crop=crop,
            marker=drawn_marker,
            notes=tuple(notes),
            composition_token=(
                f"{pol.composition_token()}|"
                f"focal={int(focal_id)}|partner={int(partner_id)}|"
                f"pose={self._pin.kind}:{self._pin.pose_sha256[:12] if self._pin.pose_sha256 else 'none'}"
            ),
        )


def full_arena_crop(
    frame_width: int,
    frame_height: int,
    *,
    fallback_reason: str | None,
) -> FixedCropRect:
    return FixedCropRect(
        x0=0,
        y0=0,
        x1=int(frame_width),
        y1=int(frame_height),
        frame_width=int(frame_width),
        frame_height=int(frame_height),
        used_full_arena=True,
        fallback_reason=fallback_reason,
    )


def has_adequate_crop_body_extent(
    points: tuple[Mapping[str, Any], ...] | list[dict[str, Any]],
    *,
    landmarks: tuple[str, ...] = BULK_FOCAL_CROP_EXTENT_LANDMARKS,
) -> bool:
    """Presentation crop body-extent predicate (not scientific pose validity).

    Requires each named landmark from the supported S3 current_lab body axis
    (default: anterior ``nose``, central ``spine_base``, posterior ``tail_base``)
    to appear among the supplied in-bounds finite nodes. Does not invent
    missing coordinates, require ``headstage``/ears/tail-tip, or change the
    single-node drawable policy used for focal indication.
    """

    if not landmarks:
        return False
    present = {str(p.get("node")) for p in points}
    return all(name in present for name in landmarks)


def compute_fixed_focused_crop(
    window: BulkPoseWindow,
    *,
    focal_id: int,
    partner_id: int,
    prepared_lo: int,
    prepared_hi: int,
    frame_width: int,
    frame_height: int,
    margin_frac: float = BULK_FOCAL_CROP_MARGIN_FRAC,
    min_margin_px: int = BULK_FOCAL_CROP_MIN_MARGIN_PX,
    max_arena_coverage: float = BULK_FOCAL_CROP_MAX_ARENA_COVERAGE,
    min_coverage_frac: float = BULK_FOCAL_CROP_MIN_COVERAGE_FRAC,
) -> FixedCropRect:
    """Fixed rectangle over the padded preview interval for both identities.

    Conservative MVP eligibility (presentation-only):

    - Denominator: every prepared frame in inclusive ``[prepared_lo, prepared_hi]``.
    - Dual-localization numerator: frames where **both** focal and partner have
      ≥1 valid in-bounds drawable node (existing S3 finite/parseable contract).
    - Body-extent numerator: frames where **both** identities additionally
      satisfy :func:`has_adequate_crop_body_extent` (supported A–P landmarks).
    - Require both numerators ``/ n_frames >= min_coverage_frac``
      (default ``1.0`` — complete padded-interval dual localization **and**
      dual body-extent). Single-node localization alone is not enough to crop.
    - Candidate rectangle is the AABB of **all** in-bounds reliable nodes from
      both identities across frames that pass both predicates, plus the accepted
      per-axis margin policy, then floor/ceil + clamp.
    - After clamping, every valid observed extent used for the crop must still
      lie inside the rectangle; otherwise full-arena fallback.
    - No interpolation, neighboring-frame inference, or S4 gap fill.
    - Complete localization + extent coverage is necessary but not sufficient
      (geometry / arena-area checks still apply).
    """

    fw, fh = int(frame_width), int(frame_height)
    if fw <= 1 or fh <= 1:
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_INVALID_CROP)
    if not window.available:
        return full_arena_crop(
            fw,
            fh,
            fallback_reason=window.load_error or FALLBACK_NO_POSE_SOURCE,
        )
    if int(focal_id) == int(partner_id):
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_IDENTITY_MISSING)

    tracks = window.tracks_present()
    if int(focal_id) not in tracks or int(partner_id) not in tracks:
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_IDENTITY_MISSING)

    lo, hi = int(prepared_lo), int(prepared_hi)
    if hi < lo:
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_INVALID_CROP)

    n_frames = hi - lo + 1
    xs: list[float] = []
    ys: list[float] = []
    localized_covered = 0
    extent_covered = 0
    observed_extents: list[tuple[float, float, float, float]] = []
    for prep in range(lo, hi + 1):
        pts_f = window.track_points_in_bounds(
            prep, int(focal_id), frame_width=fw, frame_height=fh
        )
        pts_p = window.track_points_in_bounds(
            prep, int(partner_id), frame_width=fw, frame_height=fh
        )
        if not pts_f or not pts_p:
            # Missing localization on any required padded frame → incomplete
            # dual coverage. Do not accumulate partial evidence for a crop.
            continue
        localized_covered += 1
        if not has_adequate_crop_body_extent(
            pts_f
        ) or not has_adequate_crop_body_extent(pts_p):
            # Localized but lacking supported A–P body landmarks — do not use
            # sparse/regional points to authorize a focused crop.
            continue
        extent_covered += 1
        for pts in (pts_f, pts_p):
            xs_i = [float(p["x"]) for p in pts]
            ys_i = [float(p["y"]) for p in pts]
            ext = (min(xs_i), min(ys_i), max(xs_i), max(ys_i))
            observed_extents.append(ext)
            xs.extend([ext[0], ext[2]])
            ys.extend([ext[1], ext[3]])

    if localized_covered <= 0 or (localized_covered / float(n_frames)) < float(
        min_coverage_frac
    ):
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_INSUFFICIENT_EVIDENCE)
    if extent_covered <= 0 or not xs or (
        extent_covered / float(n_frames)
    ) < float(min_coverage_frac):
        return full_arena_crop(
            fw, fh, fallback_reason=FALLBACK_INSUFFICIENT_BODY_EXTENT
        )

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if not all(math.isfinite(v) for v in (min_x, max_x, min_y, max_y)):
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_OUT_OF_BOUNDS)

    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    margin_x = max(float(min_margin_px), float(margin_frac) * span_x)
    margin_y = max(float(min_margin_px), float(margin_frac) * span_y)

    x0 = int(math.floor(min_x - margin_x))
    y0 = int(math.floor(min_y - margin_y))
    x1 = int(math.ceil(max_x + margin_x))
    y1 = int(math.ceil(max_y + margin_y))

    x0 = max(0, min(x0, fw - 1))
    y0 = max(0, min(y0, fh - 1))
    x1 = max(x0 + 1, min(x1, fw))
    y1 = max(y0 + 1, min(y1, fh))

    # Safety: clamping must not silently omit any valid observed extent used
    # to authorize the focused crop.
    for ext in observed_extents:
        if not (
            x0 <= ext[0] and ext[2] <= x1 and y0 <= ext[1] and ext[3] <= y1
        ):
            return full_arena_crop(fw, fh, fallback_reason=FALLBACK_INVALID_CROP)

    area = float((x1 - x0) * (y1 - y0))
    arena = float(fw * fh)
    if arena > 0 and (area / arena) >= float(max_arena_coverage):
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_LITTLE_BENEFIT)
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return full_arena_crop(fw, fh, fallback_reason=FALLBACK_INVALID_CROP)

    return FixedCropRect(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        frame_width=fw,
        frame_height=fh,
        used_full_arena=False,
        fallback_reason=None,
    )


def compose_raw_or_passthrough(
    raw_bgr: np.ndarray,
    *,
    session: BulkFocalDisplaySession | None,
    prepared_frame_idx: int,
    focal_id: int,
    partner_id: int,
    task_id_encoded: str,
    prepared_lo: int,
    prepared_hi: int,
    policy: BulkDisplayPolicy,
) -> ComposedBulkPreview:
    """Compose when a pose session exists; otherwise passthrough full arena."""

    pol = policy.normalized()
    if session is None:
        h, w = int(raw_bgr.shape[0]), int(raw_bgr.shape[1])
        crop = full_arena_crop(w, h, fallback_reason=FALLBACK_NO_POSE_SOURCE)
        canvas = np.ascontiguousarray(raw_bgr.copy())
        notes = [FALLBACK_NO_POSE_SOURCE]
        marker = None
        if pol.show_focal_indicator:
            _draw_fallback_badge(canvas, "focal pose unavailable")
            marker = FocalMarkerGeometry(
                available=False,
                focal_id=int(focal_id),
                cx=None,
                cy=None,
                radius=None,
                label=f"focal {int(focal_id)}",
                reason=FALLBACK_NO_POSE_SOURCE,
            )
        return ComposedBulkPreview(
            image_bgr=canvas,
            prepared_frame_idx=int(prepared_frame_idx),
            focal_id=int(focal_id),
            partner_id=int(partner_id),
            policy=pol,
            crop=crop,
            marker=marker,
            notes=tuple(notes),
            composition_token=f"{pol.composition_token()}|pose=unavailable",
        )
    return session.compose(
        raw_bgr,
        prepared_frame_idx=prepared_frame_idx,
        focal_id=focal_id,
        partner_id=partner_id,
        task_id_encoded=task_id_encoded,
        prepared_lo=prepared_lo,
        prepared_hi=prepared_hi,
        policy=pol,
    )


def _draw_focal_halo(
    canvas: np.ndarray,
    *,
    cx: float,
    cy: float,
    radius: float,
    track: int,
    label: str,
) -> None:
    color = TRACK_COLORS_BGR.get(int(track), (200, 200, 200))
    center = (int(round(cx)), int(round(cy)))
    rad = max(6, int(round(radius)))
    cv2.circle(canvas, center, rad + 2, _OUTLINE_BGR, 2, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, rad, color, 2, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, rad + 1, _HALO_BGR, 1, lineType=cv2.LINE_AA)
    tx = center[0] + rad + 4
    ty = max(12, center[1] - rad)
    cv2.putText(
        canvas,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _OUTLINE_BGR,
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        lineType=cv2.LINE_AA,
    )


def _draw_fallback_badge(canvas: np.ndarray, text: str) -> None:
    cv2.putText(
        canvas,
        text,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _OUTLINE_BGR,
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        text,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _FALLBACK_BADGE_BGR,
        1,
        lineType=cv2.LINE_AA,
    )


def _finite_xy(x: object, y: object) -> tuple[float, float] | None:
    try:
        xf = float(x)  # type: ignore[arg-type]
        yf = float(y)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(xf) and np.isfinite(yf)):
        return None
    return xf, yf


def _in_prepared_bounds(
    x: float, y: float, frame_width: int, frame_height: int
) -> bool:
    """Half-open prepared-video pixel bounds (presentation validation only)."""

    return (
        0.0 <= float(x) < float(frame_width)
        and 0.0 <= float(y) < float(frame_height)
    )


def _parse_track_index(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            unpacked = item()
        except (TypeError, ValueError):
            unpacked = value
        if unpacked is not value:
            return _parse_track_index(unpacked)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return None
    match = _TRACK_LABEL.fullmatch(text)
    if match is None:
        return None
    return int(match.group(1))


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _lineage_s3_from_s9_package(package_dir: Path) -> dict[str, Any] | None:
    """S6→S4→source_s3 pin from S9 package manifest / run_meta (no auto-newest)."""

    manifest = _read_json_object(package_dir / "package_manifest.json")
    run_meta = _read_json_object(package_dir / "run_meta.json")
    s6_dir_text: str | None = None
    source_refs = manifest.get("source_references") or {}
    if isinstance(source_refs, Mapping):
        s6 = source_refs.get("source_s6") or {}
        if isinstance(s6, Mapping) and s6.get("run_dir") is not None:
            s6_dir_text = str(s6.get("run_dir"))
    if not s6_dir_text:
        s6_meta = run_meta.get("source_s6") or {}
        if isinstance(s6_meta, Mapping) and s6_meta.get("run_dir") is not None:
            s6_dir_text = str(s6_meta.get("run_dir"))
    if not s6_dir_text:
        return None
    s6_dir = Path(str(s6_dir_text)).expanduser().resolve()
    s6_meta = _read_json_object(s6_dir / "run_meta.json")
    source_s4 = s6_meta.get("source_s4") or {}
    if not isinstance(source_s4, Mapping) or not source_s4.get("run_dir"):
        return None
    s4_dir = Path(str(source_s4["run_dir"])).expanduser().resolve()
    s4_meta = _read_json_object(s4_dir / RUN_META_FILENAME)
    source_s3 = s4_meta.get("source_s3") or {}
    if not isinstance(source_s3, Mapping) or not source_s3.get("run_dir"):
        return None
    run_dir = Path(str(source_s3["run_dir"])).expanduser().resolve()
    tracked = source_s3.get("tracked_pose_parquet") or source_s3.get("tracked_pose")
    session_root = source_s3.get("session_root") or source_s4.get("session_root")
    return {
        "run_dir": run_dir,
        "run_id": str(source_s3.get("run_id") or run_dir.name),
        "tracked_pose": (
            Path(str(tracked)).expanduser().resolve() if tracked else None
        ),
        "tracked_pose_sha256": (
            str(source_s3["tracked_pose_sha256"])
            if source_s3.get("tracked_pose_sha256")
            else None
        ),
        "prepared_video_sha256": (
            str(source_s3["prepared_video_sha256"])
            if source_s3.get("prepared_video_sha256")
            else None
        ),
        "session_root": (
            Path(str(session_root)).expanduser().resolve() if session_root else None
        ),
        "s4_run_dir": s4_dir,
        "s4_run_id": str(source_s4.get("run_id") or s4_dir.name),
        "s6_run_dir": s6_dir,
    }


def _validate_accepted_tracked_pose(run_dir: Path) -> dict[str, Any]:
    """Validate accepted tracked_pose without selecting alternate runs."""

    from pose_finalization.accepted_s3 import validate_accepted_s3_run

    try:
        accepted = validate_accepted_s3_run(run_dir)
    except Exception as exc:  # noqa: BLE001
        raise InspectionError(f"S3 run is not an accepted tracked-pose source: {exc}") from exc
    if str(accepted.acceptance_state) != ACCEPTANCE_ACCEPTED:
        raise InspectionError(
            f"S3 run acceptance_state={accepted.acceptance_state!r} is not accepted."
        )
    return {
        "run_id": str(accepted.run_id),
        "pose_path": Path(accepted.tracked_pose_path).expanduser().resolve(),
        "pose_sha256": str(accepted.tracked_pose_sha256),
    }


def open_bulk_focal_display_session(
    package_dir: Path | str,
    *,
    frame_width: int,
    frame_height: int,
    expected_prepared_video_sha256: str | None = None,
) -> BulkFocalDisplaySession:
    """Open a presentation session for one pinned S9 package identity."""

    pin = resolve_bulk_pose_source_from_package(
        package_dir,
        expected_prepared_video_sha256=expected_prepared_video_sha256,
    )
    return BulkFocalDisplaySession(
        pin,
        frame_width=frame_width,
        frame_height=frame_height,
    )


def bulk_display_policy_from_state(
    *,
    viewing_mode: str | None,
    show_focal_indicator: bool,
) -> BulkDisplayPolicy:
    return BulkDisplayPolicy(
        viewing_mode=normalize_bulk_viewing_mode(viewing_mode),
        show_focal_indicator=bool(show_focal_indicator),
    ).normalized()


__all__ = [
    "BULK_VIEW_MODE_FOCUSED_CROP",
    "BULK_VIEW_MODE_FULL_ARENA",
    "BulkDisplayPolicy",
    "BulkFocalDisplaySession",
    "BulkPoseSourcePin",
    "BulkPoseWindow",
    "ComposedBulkPreview",
    "FALLBACK_FRAME_UNMAPPED",
    "FALLBACK_IDENTITY_MISSING",
    "FALLBACK_INSUFFICIENT_BODY_EXTENT",
    "FALLBACK_INSUFFICIENT_EVIDENCE",
    "FALLBACK_INVALID_CROP",
    "FALLBACK_LITTLE_BENEFIT",
    "FALLBACK_NO_POSE_SOURCE",
    "FALLBACK_OUT_OF_BOUNDS",
    "FixedCropRect",
    "FocalMarkerGeometry",
    "POSE_KIND_S3_ACCEPTED",
    "POSE_KIND_UNAVAILABLE",
    "bulk_display_policy_from_state",
    "compose_raw_or_passthrough",
    "compute_fixed_focused_crop",
    "full_arena_crop",
    "has_adequate_crop_body_extent",
    "normalize_bulk_viewing_mode",
    "open_bulk_focal_display_session",
    "resolve_bulk_pose_source_from_package",
]
