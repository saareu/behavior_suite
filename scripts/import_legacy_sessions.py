"""Import legacy mouseSocial sessions into the Behavior Suite session layout.

Reuses legacy prepared video, pose, approved tracking and blob features, builds
S1-S5 artifacts with the app's own writers, then runs the app's S4 and S6-S9
runners and the legacy framewise CSV export. See
``docs/general/development/legacy_import/BRIEF.md``.

Legacy sources are read-only. Every disagreement between sources raises
``LegacyImportError`` for that session; nothing is guessed or resampled.
``--dry-run`` evaluates all gates that do not need a full video decode and
writes nothing.

``--geometry legacy`` keeps the legacy prepared video and blob features.
``--geometry app`` rebuilds S1 from the raw video with the app's geometry for the
same cage corners, maps legacy pose and tracking through raw coordinates into it,
and recomputes S5 with the app.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
import yaml

from behavioral_inference.run_discovery import find_latest_eligible_s6_for_s7
from blob_features import runner as s5
from blob_features.config import load_blob_features_config
from blob_features.contracts import (
    OCCLUSION_STATIC_FEATURE_COLS,
    OCCLUSION_TEMPORAL_FEATURE_COLS,
    STATUS_COMPLETED,
    STATUS_COMPLETED_WITH_WARNINGS,
)
from blob_features.export import build_blob_features_table, write_blob_features_parquet
from blob_features.features import (
    SOURCE_FEATURE_COLS,
    apply_source_temporal_pipeline,
    build_source_feature_table,
    map_source_features_to_target,
)
from blob_features.qc import assert_structural_qc, evaluate_blob_features_qc
from blob_features.run_discovery import find_latest_eligible_s5_run
from blob_features.s1_eligibility import validate_s1_for_blob_features
from blob_features.timing import build_nearest_neighbor_timing_map_from_prepared_sync
from combined_features.runner import (
    CombinedFeaturesRequest,
    run_combined_feature_extraction,
)
from pose_finalization.accepted_s3 import (
    find_latest_accepted_s3_run,
    validate_accepted_s3_run,
)
from pose_finalization.run_discovery import find_latest_eligible_s4_run
from pose_finalization.runner import PoseFinalizationRequest, run_pose_finalization
from pose_inference import runner as s2
from pose_inference.overlay import generate_overlay_video
from pose_inference.parquet_export import export_pose_parquet
from pose_inference.pose_qc import compute_pose_qc_from_parquet
from pose_inference.run_discovery import (
    COMPLETE_REVIEWABLE,
    summarize_pose_inference_project,
)
from preprocess import service as s1
from preprocess.background import (
    BackgroundEstimateResult,
    estimate_prepared_background,
    write_background_png,
)
from preprocess.cage_detection import _build_rectification_geometry
from preprocess.config import PreCropConfig, PreprocessConfig, TrimConfig
from preprocess.crop_plan import (
    CanonicalGeometry,
    CropMode,
    CropPlan,
    build_canonical_transform,
)
from preprocess.logging_utils import create_processing_logger
from preprocess.mat_sync_reader import (
    convert_timing_vector_to_seconds,
    get_numeric_vector,
    load_mat_workspace,
    validate_external_timing_vector,
)
from preprocess.metadata import (
    build_prepare_metadata,
    write_prepare_meta_json,
    write_settings_used_yaml,
)
from preprocess.models import PreprocessOutputs, PreprocessRequest
from preprocess.pre_crop import build_pre_crop_translation_homography, resolve_pre_crop
from preprocess.raw_probe_cache import get_raw_probe_cache_path
from preprocess.sync_writer import write_prepared_sync_npz
from preprocess.validation import validate_prepared_video
from preprocess.video_probe import probe_video
from project.models import Project
from project.paths import get_preprocess_dir
from project.service import ProjectService
from tracking_correction import legacy_backend
from tracking_correction import runner as s3
from tracking_correction.contracts import (
    BACKEND_STATUS_COMPLETED,
    STATUS_CORRECTION_COMPLETE,
    BackendResult,
)
from tracking_correction.review import accept_tracking_result, load_review_session

REPO_ROOT = Path(__file__).resolve().parents[1]
IMPORT_DOCS = REPO_ROOT / "docs" / "general" / "development" / "legacy_import"
DEFAULT_SESSIONS_CSV = IMPORT_DOCS / "legacy_sessions.csv"
DEFAULT_CONFIG = IMPORT_DOCS / "import_config.yaml"
# Real lab paths; git-ignored, see import_paths.example.yaml.
DEFAULT_PATHS = IMPORT_DOCS / "import_paths.local.yaml"

IMPORT_MARKER = "imported_legacy"
IMPORT_DIRNAME = "legacy_import"
RUN_PURPOSE = "legacy_import"
FINAL_CSV_FORMAT = "legacy_framewise_v2.csv"
GEOMETRY_LEGACY = "legacy"
GEOMETRY_APP = "app"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

LEGACY_POSE_COLUMNS = ("frame", "track", "node", "x", "y", "score", "instance_score")
LEGACY_TRACK_COLUMNS = (
    "frame",
    "track",
    "node",
    "x",
    "y",
    "point_score",
    "instance_score",
    "x_raw",
    "y_raw",
    "point_score_raw",
    "instance_score_raw",
    "was_track_swapped",
    "was_node_blanked",
)
# Pose is a float32 round trip; background allows decoder rounding.
POSE_ATOL_PX = 1e-3
BACKGROUND_MEAN_ABS_TOLERANCE = 1.0
GEOMETRY_ATOL_PX = 0.5
CROP_SHIFT_MAX_RESIDUAL_PX = 0.5


class LegacyImportError(RuntimeError):
    """A legacy session failed a hard gate or an app acceptance check."""


@dataclass(frozen=True)
class ImportConfig:
    """Settings from ``import_config.yaml`` and lab paths from the local paths file."""

    legacy_repo: Path
    legacy_iteration: str
    default_output_root: Path
    csv_dirname: str
    csv_names: Mapping[str, str]
    nidaq_variable: str
    nidaq_units: str
    approver: str
    approval_date: str
    git_history_commit: str
    existing_mice: tuple[str, ...]
    crop_shift_files: Mapping[str, Path]


@dataclass(frozen=True)
class SessionRow:
    """One row of the legacy session list."""

    old_session: str
    mouse: str
    raw_frames: int
    raw_size_bytes: int
    trim_start: int
    trim_end: int | None
    meta_source: str
    sync_source: str
    raw_video: Path
    nidaq_mat: Path
    action: str


@dataclass(frozen=True)
class LegacySources:
    """Gate-checked legacy inputs for one session."""

    row: SessionRow
    prepared_video: Path
    prepare_meta: Mapping[str, Any]
    background_png: bytes
    pose_dir: Path
    tracking_dir: Path
    blob_parquet: Path
    timing_vector: np.ndarray
    prepared_frames: int
    checks: Mapping[str, Any] = field(default_factory=dict)
    crop_shift: Mapping[str, Any] | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LegacyImportError(message)


def load_local_paths(path: Path) -> Mapping[str, Any]:
    """Load the git-ignored file that holds the real lab paths."""

    if not path.is_file():
        raise LegacyImportError(
            f"Local paths file not found: {path}. Copy import_paths.example.yaml to it "
            "and fill in the lab paths."
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise LegacyImportError(f"Local paths file must be a mapping: {path}")
    return payload


def _local_path(values: Any, key: str, source: Path) -> Path:
    value = values.get(key) if isinstance(values, Mapping) else None
    _require(bool(value), f"Local paths file has no {key}: {source}")
    result = Path(str(value))
    _require(result.is_absolute(), f"{key} must be an absolute path in {source}: {value}")
    return result


def load_import_config(path: Path, paths_file: Path = DEFAULT_PATHS) -> ImportConfig:
    """Load and type the import configuration, with lab paths from ``paths_file``."""

    local = load_local_paths(paths_file)

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise LegacyImportError(f"Import config must be a mapping: {path}")
    try:
        return ImportConfig(
            legacy_repo=_local_path(local, "legacy_repo", paths_file),
            legacy_iteration=str(payload["legacy_iteration"]),
            default_output_root=_local_path(local, "default_output_root", paths_file),
            csv_dirname=str(payload["csv_dirname"]),
            csv_names={str(k): str(v) for k, v in payload["csv_names"].items()},
            nidaq_variable=str(payload["nidaq_variable"]),
            nidaq_units=str(payload["nidaq_units"]),
            approver=str(payload["approver"]),
            approval_date=str(payload["approval_date"]),
            git_history_commit=str(payload["git_history_commit"]),
            existing_mice=tuple(str(item) for item in payload["existing_mice"]),
            crop_shift_files={
                str(name): path.parent / str(file)
                for name, file in payload["crop_shift_files"].items()
            },
        )
    except KeyError as exc:
        raise LegacyImportError(f"Import config is missing {exc}: {path}") from exc


def load_session_rows(path: Path, paths_file: Path = DEFAULT_PATHS) -> list[SessionRow]:
    """Read the session list CSV; raw video and NIDAQ paths come from ``paths_file``."""

    sessions = load_local_paths(paths_file).get("sessions")
    _require(isinstance(sessions, Mapping), f"Local paths file has no sessions: {paths_file}")

    def session_path(name: str, key: str) -> Path:
        _require(name in sessions, f"Local paths file has no session {name}: {paths_file}")
        return _local_path(sessions[name], key, paths_file)

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            SessionRow(
                old_session=item["old_session"],
                mouse=item["mouse"],
                raw_frames=int(item["raw_frames"]),
                raw_size_bytes=int(item["raw_size_bytes"]),
                trim_start=int(item["trim_start"]),
                trim_end=int(item["trim_end"]) if item["trim_end"].strip() else None,
                meta_source=item["meta_source"],
                sync_source=item["sync_source"],
                raw_video=session_path(item["old_session"], "raw_video"),
                nidaq_mat=session_path(item["old_session"], "nidaq_mat"),
                action=item["action"],
            )
            for item in csv.DictReader(stream)
        ]
    names = [row.old_session for row in rows]
    _require(len(set(names)) == len(names), f"Session list has duplicate sessions: {path}")
    return rows


# --------------------------------------------------------------------------
# Read-only access to the legacy repository
# --------------------------------------------------------------------------


def parse_lfs_pointer(data: bytes) -> tuple[str, int] | None:
    """Return ``(sha256, size)`` when bytes are a Git LFS pointer, else None."""

    if not data.startswith(LFS_POINTER_PREFIX):
        return None
    fields = dict(line.split(" ", 1) for line in data.decode("ascii").splitlines() if " " in line)
    try:
        method, oid = fields["oid"].split(":", 1)
        size = int(fields["size"])
    except (KeyError, ValueError) as exc:
        raise LegacyImportError("Malformed Git LFS pointer.") from exc
    _require(method == "sha256", f"Unsupported Git LFS digest: {method}")
    return oid, size


def resolve_lfs_bytes(data: bytes, legacy_repo: Path) -> bytes:
    """Return real content for bytes that may be a Git LFS pointer."""

    pointer = parse_lfs_pointer(data)
    if pointer is None:
        return data
    oid, size = pointer
    stored = legacy_repo / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    _require(stored.is_file(), f"Git LFS object is not available locally: {oid}")
    content = stored.read_bytes()
    _require(
        len(content) == size and hashlib.sha256(content).hexdigest() == oid,
        f"Git LFS object fails its own digest: {oid}",
    )
    return content


def read_git_blob(legacy_repo: Path, commit: str, relative: str) -> bytes:
    """Read one historical file without touching the worktree or the index."""

    command = ["git", "-c", "safe.directory=*", "-C", str(legacy_repo)]
    completed = subprocess.run(
        [*command, "cat-file", "blob", f"{commit}:{relative}"],
        capture_output=True,
        check=False,
    )
    detail = completed.stderr.decode(errors="replace").strip()
    _require(completed.returncode == 0, f"Cannot read {commit}:{relative}: {detail}")
    return completed.stdout


def _prepare_relative(row: SessionRow, config: ImportConfig, name: str) -> str:
    return f"data/prepare/{row.old_session}/{config.legacy_iteration}/{name}"


def _read_prepare_file(row: SessionRow, config: ImportConfig, name: str, source: str) -> bytes:
    relative = _prepare_relative(row, config, name)
    if source.startswith("git_history"):
        data = read_git_blob(config.legacy_repo, config.git_history_commit, relative)
    else:
        path = config.legacy_repo / relative
        _require(path.is_file(), f"Legacy file is missing: {path}")
        data = path.read_bytes()
    return resolve_lfs_bytes(data, config.legacy_repo)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def check_frame_domains(
    *,
    raw_frames: int,
    trim_start: int,
    trim_end: int | None,
    video_frames: int,
    sync: Mapping[str, np.ndarray],
    pose_frames: np.ndarray,
    track_frames: np.ndarray,
    blob_frames: np.ndarray | None,
) -> dict[str, Any]:
    """Gate 3: all legacy sources describe one prepared-frame domain ``0..N-1``.

    The prepared video holds N frames. Legacy preprocessing deliberately left
    the last container frame out of its sync only, so that sync must have
    exactly N-1 entries. App S1 counts every readable frame, so N is imported.
    ``blob_frames`` is None when legacy blobs are not used.
    """

    end = raw_frames if trim_end is None else trim_end
    expected = end - trim_start
    _require(
        video_frames == expected,
        f"Prepared video has {video_frames} frames; trim {trim_start}:{end} needs {expected}.",
    )
    sync_index = np.asarray(sync["prepared_frame_idx"])
    raw_index = np.asarray(sync["raw_frame_idx"])
    _require(
        len(sync_index) == expected - 1,
        f"Legacy sync has {len(sync_index)} frames; expected {expected - 1} "
        "(prepared video without its final container frame).",
    )
    _require(
        np.array_equal(sync_index, np.arange(expected - 1))
        and np.array_equal(raw_index, trim_start + np.arange(expected - 1)),
        "Legacy sync is not the one-to-one map raw = trim_start + prepared.",
    )
    for label, frames in (("pose", pose_frames), ("tracking", track_frames)):
        _require(len(frames) > 0, f"Legacy {label} has no frames.")
        low, high = int(frames.min()), int(frames.max())
        _require(
            low >= 0 and high < expected,
            f"Legacy {label} frames {low}..{high} leave the domain 0..{expected - 1}.",
        )
    untracked = np.setdiff1d(track_frames, pose_frames)
    _require(len(untracked) == 0, f"Legacy tracking has {len(untracked)} frames without pose.")
    if blob_frames is not None:
        missing = np.setdiff1d(np.arange(expected), blob_frames)
        extra = np.setdiff1d(blob_frames, np.arange(expected))
        _require(
            len(missing) == 0 and len(extra) == 0,
            f"Legacy blobs do not cover 0..{expected - 1}: {len(missing)} missing "
            f"(first {missing[:5].tolist()}), {len(extra)} out of range.",
        )
    return {
        "prepared_frames": expected,
        "legacy_sync_frames": len(sync_index),
        "pose_frames": len(np.unique(pose_frames)),
        "pose_last_frame": int(pose_frames.max()),
        "tracking_frames": len(np.unique(track_frames)),
        "tracking_last_frame": int(track_frames.max()),
        "blob_source_frames": None if blob_frames is None else len(np.unique(blob_frames)),
    }


def _reported_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    try:
        _require(capture.isOpened(), f"OpenCV cannot open video: {path}")
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def _load_npz(data: bytes) -> dict[str, np.ndarray]:
    # Legacy sync stores end_frame=None as an object scalar (trusted lab file).
    with np.load(io.BytesIO(data), allow_pickle=True) as archive:
        return {name: archive[name] for name in archive.files}


def _check_history_describes_disk_video(
    row: SessionRow, config: ImportConfig, prepared_video: Path
) -> None:
    """Historical metadata is usable only for the exact video it was written for."""

    relative = _prepare_relative(row, config, "prepared_video.mp4")
    pointer = parse_lfs_pointer(
        read_git_blob(config.legacy_repo, config.git_history_commit, relative)
    )
    if pointer is None:
        raise LegacyImportError("Historical prepared video is not a Git LFS pointer.")
    oid, size = pointer
    disk_size = prepared_video.stat().st_size
    _require(
        disk_size == size and _sha256(prepared_video) == oid,
        f"The prepared video on disk ({disk_size} bytes) is not the one described by commit "
        f"{config.git_history_commit} ({size} bytes), so the historical geometry and "
        "background are not proven to belong to it.",
    )


def load_crop_shift(path: Path, prepared_video: Path) -> dict[str, Any]:
    """Load a measured shift between historical metadata and the video on disk."""

    shift = json.loads(path.read_text(encoding="utf-8"))
    _require(
        _sha256(prepared_video) == shift["prepared_video_sha256"],
        "The measured crop shift belongs to a different prepared video.",
    )
    for name in ("held_out_median_residual_px", "max_regional_bias_px", "max_frame_corner_px"):
        _require(
            0 <= float(shift[name]) < CROP_SHIFT_MAX_RESIDUAL_PX,
            f"Crop shift {name} is {shift[name]} px; the limit is {CROP_SHIFT_MAX_RESIDUAL_PX}.",
        )
    return dict(shift)


def collect_sources(row: SessionRow, config: ImportConfig, geometry: str) -> LegacySources:
    """Evaluate every gate that does not need a full decode (read-only)."""

    def data_dir(name: str) -> Path:
        return config.legacy_repo / "data" / name / row.old_session / config.legacy_iteration

    _require(row.raw_video.is_file(), f"Raw video is missing: {row.raw_video}")
    size = row.raw_video.stat().st_size
    _require(
        size == row.raw_size_bytes,
        f"Raw video size {size} differs from the session list ({row.raw_size_bytes}).",
    )
    workspace = load_mat_workspace(row.nidaq_mat)
    vector = np.squeeze(get_numeric_vector(workspace, config.nidaq_variable))
    _require(
        vector.ndim == 1 and len(vector) == row.raw_frames,
        f"{config.nidaq_variable} shape {vector.shape} differs from raw_frames {row.raw_frames}.",
    )

    prepared_video = data_dir("prepare") / "prepared_video.mp4"
    _require(prepared_video.is_file(), f"Legacy prepared video is missing: {prepared_video}")
    with prepared_video.open("rb") as stream:
        _require(
            not stream.read(64).startswith(LFS_POINTER_PREFIX),
            "Legacy prepared video is a Git LFS pointer.",
        )
    crop_shift = None
    if geometry == GEOMETRY_APP and row.old_session in config.crop_shift_files:
        crop_shift = load_crop_shift(config.crop_shift_files[row.old_session], prepared_video)
    elif row.meta_source.startswith("git_history"):
        _check_history_describes_disk_video(row, config, prepared_video)

    meta = json.loads(
        _read_prepare_file(row, config, "prepared_video.mp4.meta.json", row.meta_source)
    )
    background = _read_prepare_file(row, config, "background.png", row.meta_source)
    sync_name = f"{row.old_session}_{config.legacy_iteration}_prepared_sync.npz"
    sync = _load_npz(_read_prepare_file(row, config, sync_name, row.sync_source))
    trim = meta["prepare"]["trim"]
    _require(
        trim["start_frame"] == row.trim_start
        and trim["end_frame"] == row.trim_end
        and int(sync["start_frame"]) == row.trim_start,
        f"Trim differs: list {row.trim_start}:{row.trim_end}, legacy {trim}.",
    )
    _require(
        int(meta["raw_video"]["stat"]["size_bytes"]) == row.raw_size_bytes
        and int(meta["raw_video"]["nb_frames"]) == row.raw_frames,
        "Legacy prepare metadata describes a different raw video.",
    )

    blob_parquet = data_dir("blob_features") / "blob_features.parquet"
    pose = pd.read_parquet(data_dir("pose") / "pose.parquet", columns=["frame"])
    tracks = pd.read_parquet(data_dir("tracking") / "tracks.parquet", columns=["frame"])
    blob_frames = None
    if geometry == GEOMETRY_LEGACY:
        blobs = pd.read_parquet(blob_parquet, columns=["orig_frame_idx"])
        blob_frames = blobs["orig_frame_idx"].unique()
    checks = check_frame_domains(
        raw_frames=row.raw_frames,
        trim_start=row.trim_start,
        trim_end=row.trim_end,
        video_frames=_reported_frame_count(prepared_video),
        sync=sync,
        pose_frames=pose["frame"].unique(),
        track_frames=tracks["frame"].unique(),
        blob_frames=blob_frames,
    )
    _require(
        int(meta["prepared_video"]["nb_frames_cv"]) == checks["prepared_frames"],
        "Legacy metadata frame count differs from the prepared video.",
    )
    legacy_plan, pre_crop = build_legacy_crop_plan(meta)  # Geometry gate.
    if geometry == GEOMETRY_APP:
        build_app_crop_plan(legacy_plan, PreprocessConfig(pre_crop=pre_crop))
    checks["nidaq_samples"] = len(vector)
    checks["nidaq_fps"] = 1.0 / float(np.median(np.diff(vector)))
    checks["legacy_fps_header"] = float(sync["fps_out"])
    return LegacySources(
        row=row,
        prepared_video=prepared_video,
        prepare_meta=meta,
        background_png=background,
        pose_dir=data_dir("pose"),
        tracking_dir=data_dir("tracking"),
        blob_parquet=blob_parquet,
        timing_vector=vector,
        prepared_frames=checks["prepared_frames"],
        checks=checks,
        crop_shift=crop_shift,
    )


# --------------------------------------------------------------------------
# S1
# --------------------------------------------------------------------------


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to ``(n, 2)`` points."""

    values = np.column_stack([points, np.ones(len(points))]) @ np.asarray(homography).T
    return np.asarray(values[:, :2] / values[:, 2:3])


def build_legacy_crop_plan(meta: Mapping[str, Any]) -> tuple[CropPlan, PreCropConfig]:
    """Express legacy geometry as a CropPlan, checking its internal consistency."""

    prepare = meta["prepare"]
    geometry = prepare["geometry"]
    canonical = prepare["canonical_resolution"]
    filters = prepare["filters"]
    _require(
        not filters.get("transpose") and not filters.get("hflip"),
        "Legacy transpose/hflip geometry is not supported.",
    )
    _require(bool(canonical["enabled"]), "Legacy canonical resolution is disabled.")
    raw_wh = (int(meta["raw_video"]["width"]), int(meta["raw_video"]["height"]))
    width, height = (int(value) for value in geometry["out_size_wh"])

    # Legacy ROI corners are inclusive; even_crop then drops an odd last pixel.
    x0, y0, x1, y1 = (int(value) for value in filters["roi"])
    native = ((x1 - x0 + 1) // 2 * 2, (y1 - y0 + 1) // 2 * 2)
    scale = float(canonical["uniform_scale"])
    scaled = (int(canonical["scaled_wh"][0]), int(canonical["scaled_wh"][1]))
    pad_left, pad_top = int(canonical["pad_left"]), int(canonical["pad_top"])
    _require(
        abs(native[0] * scale - scaled[0]) <= 1.0 and abs(native[1] * scale - scaled[1]) <= 1.0,
        f"Legacy canonical scaling is inconsistent: native {native}, scale {scale}, "
        f"scaled {scaled}.",
    )
    quad = np.asarray(geometry["quad_raw_tl_tr_br_bl"], dtype=np.float64)
    forward = np.asarray(geometry["H_raw_to_prepared_3x3"], dtype=np.float64)
    # The quad maps to pixel centers, so its far corner is (native - 1) * scale.
    right, bottom = pad_left + (native[0] - 1) * scale, pad_top + (native[1] - 1) * scale
    target = np.array(
        [[pad_left, pad_top], [right, pad_top], [right, bottom], [pad_left, bottom]], dtype=float
    )
    worst = float(np.abs(project_points(forward, quad) - target).max())
    _require(
        worst <= GEOMETRY_ATOL_PX,
        f"Legacy homography misses the padded output rectangle by {worst:.2f} px.",
    )

    left_crop = prepare.get("initial_left_crop") or {}
    pre_crop = PreCropConfig()
    if left_crop.get("enabled"):
        # keep_left_of_x is inclusive; source_size_wh is the size after this crop.
        boundary = int(left_crop["source_size_wh"][0])
        _require(
            boundary == int(left_crop["keep_left_of_x"]) + 1,
            f"Legacy left crop is inconsistent: {left_crop}.",
        )
        pre_crop = PreCropConfig(enabled=True, mode="vertical_keep_left", boundary_px=boundary)
    plan = CropPlan(
        mode=CropMode.AUTOMATIC,
        pre_crop_roi=resolve_pre_crop(pre_crop, raw_wh).roi,
        quad_raw_tl_tr_br_bl=quad,
        H_raw_to_prepared_3x3=forward,
        H_prepared_to_raw_3x3=np.asarray(geometry["H_prepared_to_raw_3x3"], dtype=np.float64),
        prepared_size_wh=(width, height),
        native_size_wh=native,
        canonical_geometry=CanonicalGeometry(
            native_size_wh=native,
            uniform_scale=scale,
            scaled_size_wh=scaled,
            padding_left=pad_left,
            padding_right=width - scaled[0] - pad_left,
            padding_top=pad_top,
            padding_bottom=height - scaled[1] - pad_top,
            canonical_size_wh=(width, height),
        ),
        rotated_90=False,
        accepted_by_user=True,
    )
    return plan, pre_crop


def build_app_crop_plan(legacy: CropPlan, settings: PreprocessConfig) -> CropPlan:
    """Give the legacy cage corners the geometry app cage detection would give them."""

    roi = legacy.pre_crop_roi
    quad = legacy.quad_raw_tl_tr_br_bl - np.array([roi.x, roi.y], dtype=np.float64)
    rectify, rotate, native, rotated = _build_rectification_geometry(
        quad, settings.cage_detect.pad_px
    )
    canonical = settings.prepare.canonical_resolution
    scale, canonical_geometry, output = build_canonical_transform(
        native, (canonical.width, canonical.height) if canonical.enabled else None
    )
    forward = scale @ rotate @ rectify @ build_pre_crop_translation_homography(roi)
    return CropPlan(
        mode=CropMode.AUTOMATIC,
        pre_crop_roi=roi,
        quad_raw_tl_tr_br_bl=legacy.quad_raw_tl_tr_br_bl,
        H_raw_to_prepared_3x3=forward,
        H_prepared_to_raw_3x3=np.linalg.inv(forward),
        prepared_size_wh=output,
        native_size_wh=native,
        canonical_geometry=canonical_geometry,
        rotated_90=rotated,
        accepted_by_user=True,
    )


def _gray(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return np.asarray(gray, dtype=np.float64)


def _legacy_background(
    sources: LegacySources, prepared_video: Path, settings: PreprocessConfig
) -> tuple[BackgroundEstimateResult, float]:
    """Keep the legacy background and prove how it was sampled.

    Legacy files do not record the sampled frames. Recomputing with the app
    settings must reproduce the legacy image before those frames are recorded.
    """

    legacy = cv2.imdecode(np.frombuffer(sources.background_png, np.uint8), cv2.IMREAD_UNCHANGED)
    if legacy is None:
        raise LegacyImportError("Legacy background is unreadable.")
    computed = estimate_prepared_background(
        prepared_video,
        sample_every_n=settings.background.sample_every_n,
        max_samples=settings.background.max_samples,
        method=settings.background.method,
        expected_frame_count=sources.prepared_frames,
    )
    _require(legacy.shape[:2] == computed.background.shape[:2], "Legacy background size is wrong.")
    difference = float(np.abs(_gray(legacy) - _gray(computed.background)).mean())
    _require(
        difference <= BACKGROUND_MEAN_ABS_TOLERANCE,
        "Legacy background is not reproduced by the app sampling settings "
        f"(mean absolute difference {difference:.2f}).",
    )
    return computed.model_copy(update={"background": legacy}), difference


def import_s1(
    sources: LegacySources, project: Project, config: ImportConfig, marker: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the six official S1 artifacts around the legacy prepared video."""

    row = sources.row
    outputs = PreprocessOutputs.from_preprocess_dir(get_preprocess_dir(project))
    crop_plan, pre_crop = build_legacy_crop_plan(sources.prepare_meta)
    settings = PreprocessConfig(
        trim=TrimConfig(start_frame=row.trim_start, end_frame=row.trim_end), pre_crop=pre_crop
    )
    logger = create_processing_logger(outputs.processing_log_path)
    try:
        logger.info("legacy import started session=%s", row.old_session)
        logger.info("prepared_video.mp4 is a verified copy of the legacy file; not re-encoded")
        raw_probe = probe_video(
            row.raw_video,
            require_sequential_count=True,
            cache_path=get_raw_probe_cache_path(outputs.preprocess_dir),
        )
        _require(raw_probe.ffprobe_succeeded, f"ffprobe failed: {raw_probe.ffprobe_error}")
        raw_count = raw_probe.frame_count_opencv_readable
        logger.info("raw decoded frames=%s", raw_count)
        _require(
            raw_count == row.raw_frames,
            f"Raw video decodes to {raw_count} frames; expected {row.raw_frames}.",
        )
        trim = s1.resolve_trim_range(
            request_start_frame=row.trim_start,
            request_end_frame_exclusive=row.trim_end,
            config=settings,
            raw_readable_frame_count=raw_count,
        )
        selection = validate_external_timing_vector(
            sources.timing_vector,
            row.raw_frames,
            config.nidaq_units,
            source_path=row.nidaq_mat,
            selected_variable=config.nidaq_variable,
        )
        seconds = convert_timing_vector_to_seconds(sources.timing_vector, config.nidaq_units)
        timing = s1._resolve_external_timing(selection, seconds, raw_probe)
        fps = s1.select_output_fps(raw_probe, external_fps_effective=timing.external_fps_effective)

        shutil.copyfile(sources.prepared_video, outputs.prepared_video_path)
        source_sha = _sha256(sources.prepared_video)
        _require(
            _sha256(outputs.prepared_video_path) == source_sha,
            "Copied prepared video differs from its source.",
        )
        validation = validate_prepared_video(
            outputs.prepared_video_path,
            expected_frame_count=sources.prepared_frames,
            expected_size_wh=crop_plan.prepared_size_wh,
        )
        logger.info("prepared decoded frames=%s", validation.opencv_readable_frame_count)
        sync = s1._build_sync(
            validation=validation, trim=trim, fps=fps, raw_probe=raw_probe, timing=timing
        )
        write_prepared_sync_npz(outputs.prepared_sync_path, sync)
        background, difference = _legacy_background(sources, outputs.prepared_video_path, settings)
        write_background_png(background.background, outputs.cropped_background_path)

        metadata = build_prepare_metadata(
            project=project,
            raw_probe=raw_probe,
            prepared_validation=validation,
            crop_plan=crop_plan,
            preprocess_config=settings,
            external_time_selection=selection,
            sync_path=outputs.prepared_sync_path,
            background_result=background,
            outputs=outputs,
            start_frame=trim.start_frame,
            end_frame_exclusive=trim.end_frame_exclusive,
            software_environment=s1._software_environment(ffmpeg_executable=None, config=settings),
            detector_diagnostics={
                "source": IMPORT_MARKER,
                "note": "Legacy detector diagnostics were not recorded.",
            },
            fps_header=fps.fps_header,
            fps_header_source=fps.fps_header_source,
            raw_fps_effective=fps.raw_fps_effective,
            raw_fps_effective_method=fps.raw_fps_effective_method,
            external_fps_effective=fps.external_fps_effective,
            external_fps_effective_method=fps.external_fps_effective_method,
            external_time_status=timing.status,
        )
        details: dict[str, Any] = {
            "prepared_video_sha256": source_sha,
            "raw_decoded_frames": raw_count,
            "prepared_decoded_frames": validation.opencv_readable_frame_count,
            "fps_header": fps.fps_header,
            "prepared_video_container_fps": validation.opencv_reported_fps,
            "background_mean_abs_difference_from_recomputed": difference,
            "note": (
                "The video container keeps its legacy frame rate; fps_header and all timing "
                "come from NIDAQ. The encoding section lists the app profile, not a re-encode."
            ),
        }
        metadata[IMPORT_MARKER] = {**marker, **details}
        write_settings_used_yaml(outputs.settings_used_path, settings)
        write_prepare_meta_json(outputs.prepare_meta_path, metadata)
        logger.info("legacy import finished")
    finally:
        s1._close_logger(logger)

    s2._validate_prepared_video_against_sync(s2.validate_s1_handoff(project.root_dir))
    eligible = validate_s1_for_blob_features(project.root_dir)
    _require(eligible.frame_count == sources.prepared_frames, "S1 eligibility count differs.")
    return details


def import_s1_app(
    sources: LegacySources, project: Project, config: ImportConfig, marker: Mapping[str, Any]
) -> tuple[dict[str, Any], np.ndarray]:
    """Run app S1 from raw and return the legacy-to-app prepared-pixel homography."""

    row = sources.row
    legacy_plan, pre_crop = build_legacy_crop_plan(sources.prepare_meta)
    settings = PreprocessConfig(
        trim=TrimConfig(start_frame=row.trim_start, end_frame=row.trim_end), pre_crop=pre_crop
    )
    plan = build_app_crop_plan(legacy_plan, settings)
    selection = validate_external_timing_vector(
        sources.timing_vector,
        row.raw_frames,
        config.nidaq_units,
        source_path=row.nidaq_mat,
        selected_variable=config.nidaq_variable,
    )
    result = s1.PreprocessService().run(
        PreprocessRequest(
            project_dir=project.root_dir,
            raw_video_path=row.raw_video,
            config=settings,
            start_frame=row.trim_start,
            end_frame_exclusive=row.trim_end,
            external_time_selection=selection,
            external_time_vector_seconds=convert_timing_vector_to_seconds(
                sources.timing_vector, config.nidaq_units
            ),
            crop_plan=plan,
            crop_accepted_by_user=True,
            detector_diagnostics={
                "source": IMPORT_MARKER,
                "note": "Cage corners come from legacy metadata; detection was not rerun.",
            },
        )
    )
    if not result.success or result.outputs is None or result.raw_probe is None:
        raise LegacyImportError(f"App S1 failed: {result.message}")
    raw_count = result.raw_probe.frame_count_opencv_readable
    _require(
        raw_count == row.raw_frames,
        f"Raw video decodes to {raw_count} frames; expected {row.raw_frames}.",
    )
    legacy_to_raw = legacy_plan.H_prepared_to_raw_3x3
    if sources.crop_shift is not None:
        shift = np.asarray(sources.crop_shift["historical_to_disk_prepared_3x3"], dtype=float)
        legacy_to_raw = legacy_to_raw @ np.linalg.inv(shift)
    mapping = plan.H_raw_to_prepared_3x3 @ legacy_to_raw
    mapping = np.asarray(mapping / mapping[2, 2])
    details: dict[str, Any] = {
        "raw_decoded_frames": raw_count,
        "fps_header": result.fps_header,
        "legacy_prepared_to_app_prepared_3x3": mapping.tolist(),
        "measured_crop_shift": sources.crop_shift,
        "note": "Encoded by app S1 from the raw video with the legacy cage corners.",
    }
    metadata = json.loads(result.outputs.prepare_meta_path.read_text(encoding="utf-8"))
    metadata[IMPORT_MARKER] = {**marker, **details}
    write_prepare_meta_json(result.outputs.prepare_meta_path, metadata)

    s2._validate_prepared_video_against_sync(s2.validate_s1_handoff(project.root_dir))
    eligible = validate_s1_for_blob_features(project.root_dir)
    _require(eligible.frame_count == sources.prepared_frames, "S1 eligibility count differs.")
    return details, mapping


def map_xy_columns(
    table: pd.DataFrame, mapping: np.ndarray, pairs: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Return a copy with the given x/y column pairs moved through a homography."""

    out = table.copy()
    for x, y in pairs:
        moved = project_points(mapping, table[[x, y]].to_numpy(dtype=np.float64))
        out[x], out[y] = moved[:, 0], moved[:, 1]
    return out


def map_slp_points(path: Path, mapping: np.ndarray) -> None:
    """Move the predicted points of a copied SLP file; everything else is kept."""

    with h5py.File(path, "r+") as archive:
        _require(archive["points"].shape[0] == 0, "Legacy pose.slp holds user-labelled points.")
        points = archive["pred_points"][:]
        moved = project_points(mapping, np.column_stack([points["x"], points["y"]]))
        points["x"], points["y"] = moved[:, 0], moved[:, 1]
        archive["pred_points"][:] = points


# --------------------------------------------------------------------------
# S2
# --------------------------------------------------------------------------


def _keyed_finite_points(table: pd.DataFrame, frame_column: str) -> pd.DataFrame:
    tracks = [legacy_backend._normalize_track_label(value) for value in table["track"].tolist()]
    points = pd.DataFrame(
        {
            "frame": table[frame_column].to_numpy(dtype=np.int64),
            "track": tracks,
            "node": table["node"].astype(str).to_numpy(),
            "x": table["x"].to_numpy(dtype=float),
            "y": table["y"].to_numpy(dtype=float),
        }
    ).set_index(["frame", "track", "node"])
    _require(points.index.is_unique, "Pose contains duplicate point keys.")
    return points.dropna().sort_index()


def check_pose_export(exported: pd.DataFrame, legacy: pd.DataFrame) -> dict[str, Any]:
    """Require the exported parquet and the legacy parquet to hold the same pose."""

    missing = set(LEGACY_POSE_COLUMNS) - set(legacy.columns)
    _require(not missing, f"Legacy pose.parquet lacks columns: {sorted(missing)}")
    left = _keyed_finite_points(exported, "frame_idx")
    right = _keyed_finite_points(legacy, "frame")
    _require(
        left.index.equals(right.index),
        "pose.slp and legacy pose.parquet hold different points "
        f"({len(left)} versus {len(right)}).",
    )
    worst = float(np.abs(left.to_numpy() - right.to_numpy()).max())
    _require(worst <= POSE_ATOL_PX, f"pose.slp and legacy pose.parquet differ by {worst} px.")
    return {"finite_points": len(left), "max_abs_difference_px": worst}


def import_s2(
    sources: LegacySources,
    session_root: Path,
    timestamp: str,
    marker: Mapping[str, Any],
    mapping: np.ndarray | None = None,
) -> Path:
    """Publish legacy pose as a completed S2 run, moved through ``mapping`` if given."""

    handoff = s2.validate_s1_handoff(session_root)
    legacy_meta = json.loads((sources.pose_dir / "pose_meta.json").read_text(encoding="utf-8"))
    parameters = legacy_meta["processing_stages"]["sleap_tracking"]["parameters"]
    legacy_sleap = legacy_meta["configuration"]["pose"]["sleap"]
    model_path = str(parameters["model_paths"])
    model_id = model_path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    run_id, paths = s2._resolve_run_paths(
        session_root=session_root, model_id=model_id, timestamp=timestamp, output_root=None
    )
    paths.run_dir.mkdir(parents=True, exist_ok=False)
    created_at = _iso_now()
    shutil.copyfile(sources.pose_dir / "pose.slp", paths.pose_slp)
    legacy_pose = pd.read_parquet(sources.pose_dir / "pose.parquet")
    if mapping is not None:
        map_slp_points(paths.pose_slp, mapping)
        legacy_pose = map_xy_columns(legacy_pose, mapping, [("x", "y")])
    provenance = s2.read_sleap_provenance(paths.pose_slp)
    parquet = export_pose_parquet(
        pose_slp_path=paths.pose_slp,
        preprocess_dir=handoff.preprocess_dir,
        output_path=paths.pose_parquet,
    )
    comparison = check_pose_export(pd.read_parquet(paths.pose_parquet), legacy_pose)
    qc = compute_pose_qc_from_parquet(pose_parquet_path=paths.pose_parquet)
    qc_meta = qc.to_metadata()
    _require(
        qc_meta.get("outcome") != "failed", f"S2 pose QC failed: {qc_meta.get('failure_reasons')}"
    )
    # S2 discovery classifies a run as complete only when overlay.mp4 exists.
    overlay = generate_overlay_video(
        prepared_video_path=handoff.prepared_video,
        pose_parquet_path=paths.pose_parquet,
        output_path=paths.overlay_mp4,
    )
    completed_at = _iso_now()

    tracking_enabled = bool(legacy_sleap.get("tracking"))
    model = {"inference_mode": "bottomup", "model_id": model_id, "model_path": model_path}
    runtime = {"executable_path": None, "version": provenance.sleap_nn_version}
    imported = {
        **marker,
        "legacy_pose_dir": str(sources.pose_dir),
        "legacy_run_timestamp": legacy_meta.get("run_timestamp"),
        "sleap_was_run_by_this_import": False,
        "points_mapped_by_3x3": None if mapping is None else mapping.tolist(),
        "pose_export_check": comparison,
    }
    common: dict[str, Any] = {
        "run_id": run_id,
        "run_purpose": RUN_PURPOSE,
        "created_at": created_at,
        "status": "success",
        "dry_run": False,
        "inference_mode": "bottomup",
        "sleap_runtime": runtime,
        "model": model,
        "command": [],
        "returncode": None,
        "artifact_status": {
            "pose_slp": IMPORT_MARKER,
            "pose_parquet": parquet.status,
            "overlay_mp4": overlay.status,
        },
        IMPORT_MARKER: imported,
    }
    inputs: dict[str, Any] = {
        "session_root": str(handoff.session_root),
        "preprocess_dir": str(handoff.preprocess_dir),
        "prepared_video": str(handoff.prepared_video),
        "prepare_meta": str(handoff.prepare_meta),
        "prepared_sync": str(handoff.prepared_sync),
    }
    output_paths = s2._output_paths_payload(paths)
    provenance_meta = provenance.to_metadata()
    parquet_meta = parquet.to_metadata()
    settings_payload = {
        "schema_version": s2.SETTINGS_SCHEMA_VERSION,
        "inference_mode": "bottomup",
        "model": model,
        "sleap_runtime": runtime,
        "profile": {"profile_path": None, "profile_id": IMPORT_MARKER},
        "inference": legacy_sleap,
        "tracking_enabled": tracking_enabled,
        "command": [],
        IMPORT_MARKER: imported,
    }
    pose_meta = {
        "schema_version": s2.POSE_META_SCHEMA_VERSION,
        **common,
        "input": inputs,
        "outputs": {key: output_paths[key] for key in ("pose_slp", "pose_parquet", "overlay_mp4")},
        "settings": {
            "tracking_enabled": tracking_enabled,
            "profile_path": None,
            "profile_id": IMPORT_MARKER,
        },
        "pose_qc": qc_meta,
        "overlay": overlay.to_metadata(),
        "parquet": parquet_meta,
        "sleap_provenance": provenance_meta,
    }
    manifest = {
        "schema_version": s2.JOB_MANIFEST_SCHEMA_VERSION,
        **common,
        "completed_at": completed_at,
        "input": {**inputs, "prepare_meta": s2._prepare_meta_fingerprint(handoff.prepare_meta)},
        "outputs": output_paths,
        "profile_path": None,
        "qc_status": qc.status,
        "qc_outcome": qc_meta.get("outcome"),
        "qc_review_recommendation_reasons": qc_meta.get("review_recommendation_reasons", []),
        "qc_review_warning_count": qc_meta.get("review_warning_count", 0),
        "overlay_status": overlay.status,
        "sleap_provenance_status": provenance.status,
        "effective_sleap_inference_config": provenance_meta.get("inference_config"),
        "effective_sleap_tracking_config": provenance_meta.get("tracking_config"),
        "effective_sleap_provenance_source": s2.SLEAP_PROVENANCE_SOURCE,
        "parquet_timing": parquet_meta.get("timing"),
    }
    # _jsonable also breaks shared references, which YAML would write as aliases.
    s2._write_yaml(paths.settings_used, s2._jsonable(settings_payload))
    s2._write_json(paths.pose_meta, s2._jsonable(pose_meta))
    s2._write_yaml(paths.job_manifest, s2._jsonable(manifest))
    _write_log(
        paths.processing_log,
        start_time=created_at,
        completed_time=completed_at,
        status="success",
        dry_run=False,
        source=f"{IMPORT_MARKER} (SLEAP was not run)",
        legacy_pose_dir=sources.pose_dir,
        parquet_status=parquet.status,
        pose_qc=qc.status,
        pose_qc_outcome=qc_meta.get("outcome"),
        overlay=overlay.status,
        sleap_provenance_status=provenance.status,
    )

    runs = summarize_pose_inference_project(session_root).runs
    _require(
        len(runs) == 1 and runs[0].classification == COMPLETE_REVIEWABLE,
        f"S2 discovery rejects the imported run: {[run.classification for run in runs]}",
    )
    s3.validate_s2_handoff(paths.run_dir)
    return paths.run_dir


# --------------------------------------------------------------------------
# S3
# --------------------------------------------------------------------------


def build_working_tracks(legacy: pd.DataFrame, pose: pd.DataFrame) -> pd.DataFrame:
    """Add app identity and timing columns to legacy tracks without changing them."""

    _require(
        set(legacy.columns) == set(LEGACY_TRACK_COLUMNS),
        f"Unexpected legacy tracks columns: {sorted(legacy.columns)}",
    )
    _require(
        not legacy.duplicated(["frame", "track", "node"]).any(),
        "Legacy tracks contain duplicate (frame, track, node) rows.",
    )
    _require(set(legacy["track"].unique()) == {0, 1}, "Legacy tracks are not exactly {0, 1}.")
    timing = legacy_backend._timing_lookup(legacy_backend.adapt_s2_pose_to_legacy_input(pose))
    working = legacy_backend._attach_s3_identity_and_timing(legacy, timing)
    _require(
        len(working) == len(legacy)
        and "time_sec" in working.columns
        and bool(working["time_sec"].notna().all()),
        "Legacy tracks could not be aligned with S2 timing.",
    )
    return working


def import_s3(
    sources: LegacySources,
    session_root: Path,
    s2_run_dir: Path,
    timestamp: str,
    config: ImportConfig,
    marker: Mapping[str, Any],
    mapping: np.ndarray | None = None,
) -> tuple[Path, int]:
    """Publish approved legacy tracking as an accepted S3 run."""

    handoff = s3._validate_handoff(s2_run_dir)
    run_id = f"{IMPORT_MARKER}_{config.legacy_iteration}__{timestamp}"
    paths = s3._resolve_run_paths(session_root=session_root, run_id=run_id, output_root=None)
    paths.run_dir.mkdir(parents=True, exist_ok=False)
    created_at = _iso_now()

    tracks_source = sources.tracking_dir / "tracks.parquet"
    corrections_source = sources.tracking_dir / "corrections.json"
    legacy = pd.read_parquet(tracks_source)
    if mapping is not None:
        legacy = map_xy_columns(legacy, mapping, [("x", "y"), ("x_raw", "y_raw")])
    pose = pd.read_parquet(handoff.pose_parquet)
    working = build_working_tracks(legacy, pose)
    working.to_parquet(paths.working_tracked_pose, index=False)
    corrections = json.loads(corrections_source.read_text(encoding="utf-8"))
    _require(isinstance(corrections, list), "Legacy corrections.json is not a list.")
    shutil.copyfile(corrections_source, paths.machine_corrections)

    result = BackendResult(
        backend_id=IMPORT_MARKER,
        profile_id=s3.selected_profile_id(),
        working_tracked_pose_path=paths.working_tracked_pose,
        machine_corrections_path=paths.machine_corrections,
        correction_summary=legacy_backend._correction_summary(corrections),
        blanked_node_count=int(legacy["was_node_blanked"].sum()),
        swapped_frame_count=int(legacy.loc[legacy["was_track_swapped"] > 0, "frame"].nunique()),
        input_row_count=len(pose),
        output_row_count=len(working),
    )
    approval = {"approver": config.approver, "approval_date": config.approval_date}
    imported = {
        **marker,
        **approval,
        "legacy_tracking_dir": str(sources.tracking_dir),
        "legacy_tracks_sha256": _sha256(tracks_source),
        "corrector_was_run_by_this_import": False,
        "points_mapped_by_3x3": None if mapping is None else mapping.tolist(),
    }
    completed_at = _iso_now()
    meta = s3._run_meta_payload(
        run_id=run_id,
        run_purpose=RUN_PURPOSE,
        created_at=created_at,
        completed_at=completed_at,
        status=STATUS_CORRECTION_COMPLETE,
        dry_run=False,
        handoff=handoff,
        paths=paths,
        backend_status=BACKEND_STATUS_COMPLETED,
        backend_result=result,
        error_message=None,
    )
    settings = s3._settings_payload(
        handoff=handoff,
        dry_run=False,
        corrector_invoked=False,
        backend_status=BACKEND_STATUS_COMPLETED,
        profile_config=None,
    )
    for payload in (meta, settings):
        payload["backend_id"] = IMPORT_MARKER
        payload[IMPORT_MARKER] = dict(imported)
    s3._write_json(paths.run_meta, meta)
    s3._write_yaml(paths.settings_used, settings)
    _write_log(
        paths.processing_log,
        start_time=created_at,
        completed_time=completed_at,
        status=STATUS_CORRECTION_COMPLETE,
        corrector_invoked=False,
        source=IMPORT_MARKER,
        legacy_tracking_dir=sources.tracking_dir,
        output_row_count=len(working),
        **approval,
    )

    # The app's own acceptance records digests and enforces headstage identity.
    accepted = accept_tracking_result(load_review_session(paths.run_dir))
    accepted_meta = json.loads(paths.run_meta.read_text(encoding="utf-8"))
    accepted_meta["acceptance"].update({"source": IMPORT_MARKER, **approval})
    s3._write_json(paths.run_meta, accepted_meta)

    validate_accepted_s3_run(paths.run_dir)
    latest = find_latest_accepted_s3_run(session_root)
    _require(
        latest is not None and latest.run_dir == paths.run_dir.resolve(),
        "S4 does not accept the imported S3 run.",
    )
    return paths.run_dir, accepted.non_implanted_headstage_blanked


# --------------------------------------------------------------------------
# S5
# --------------------------------------------------------------------------


def collapse_legacy_blobs(table: pd.DataFrame, frame_count: int) -> pd.DataFrame:
    """Recover one row of base features per prepared frame from the 120 Hz table."""

    grouped = table.groupby("orig_frame_idx", sort=True)
    varying = {
        name: int((grouped[name].nunique(dropna=False) > 1).sum()) for name in SOURCE_FEATURE_COLS
    }
    _require(
        not any(varying.values()),
        f"Legacy blob values differ within one prepared frame: {varying}",
    )
    # head(1) keeps NaN values; GroupBy.first() would skip them.
    single = grouped.head(1).sort_values("orig_frame_idx")
    _require(
        np.array_equal(single["orig_frame_idx"].to_numpy(), np.arange(frame_count)),
        f"Legacy blobs do not cover frames 0..{frame_count - 1}.",
    )
    records = single.loc[:, list(SOURCE_FEATURE_COLS)].assign(frame_idx=np.arange(frame_count))
    return build_source_feature_table(records.to_dict("records"))


def temporal_self_check(temporal: pd.DataFrame, legacy: pd.DataFrame) -> dict[str, Any]:
    """Count frames where recomputed source-rate columns differ from legacy ones."""

    reference = legacy.drop_duplicates("orig_frame_idx").sort_values("orig_frame_idx")
    current = temporal.sort_values("frame_idx")
    mismatched = {}
    for name in ("cc_count", *OCCLUSION_STATIC_FEATURE_COLS, *OCCLUSION_TEMPORAL_FEATURE_COLS):
        left = current[name].to_numpy(dtype=float)
        right = reference[name].to_numpy(dtype=float)
        same = np.isclose(left, right, rtol=1e-6, atol=1e-6, equal_nan=True)
        mismatched[name] = int((~same).sum())
    return {"frames": len(current), "mismatched_frames": mismatched}


def import_s5(
    sources: LegacySources, session_root: Path, timestamp: str, marker: Mapping[str, Any]
) -> tuple[Path, dict[str, Any]]:
    """Publish legacy blob base features on the app's authoritative 120 Hz grid."""

    eligible = validate_s1_for_blob_features(session_root)
    settings = load_blob_features_config(None)
    run_id = f"blob_features__{timestamp}"
    paths = s5._resolve_run_paths(session_root=session_root, run_id=run_id, output_root=None)
    paths.run_dir.mkdir(parents=True, exist_ok=False)
    created_at = _iso_now()

    legacy = pd.read_parquet(sources.blob_parquet)
    source = collapse_legacy_blobs(legacy, eligible.frame_count)
    temporal = apply_source_temporal_pipeline(
        source, max_gap_frames=settings.temporal.cc_count_gap_fill_max_gap
    )
    timing_map = build_nearest_neighbor_timing_map_from_prepared_sync(
        eligible.prepared_sync, target_fps=float(settings.target_fps)
    )
    table = build_blob_features_table(
        map_source_features_to_target(temporal, timing_map), timing_map
    )
    frame_errors = {"count": int((source["cc_count_raw"] < 0).sum()), "items": []}
    qc = evaluate_blob_features_qc(
        table=table,
        timing_map=timing_map,
        source_frame_count=eligible.frame_count,
        frame_errors=frame_errors,
    )
    assert_structural_qc(qc)
    write_blob_features_parquet(paths.blob_features, table)
    s5._persist_records(
        paths=paths,
        run_id=run_id,
        run_purpose=RUN_PURPOSE,
        created_at=created_at,
        completed_at=_iso_now(),
        status=STATUS_COMPLETED_WITH_WARNINGS if qc.has_warnings else STATUS_COMPLETED,
        eligible=eligible,
        config=settings,
        provenance=s5._s1_provenance(eligible),
        timing_map=timing_map,
        qc_summary=qc,
        frame_errors=frame_errors,
        error_message=None,
        blob_features_written=True,
    )
    checks = temporal_self_check(temporal, legacy)
    meta = json.loads(paths.run_meta.read_text(encoding="utf-8"))
    meta[IMPORT_MARKER] = {
        **marker,
        "legacy_blob_parquet": str(sources.blob_parquet),
        "legacy_blob_sha256": _sha256(sources.blob_parquet),
        "frames_were_segmented_by_this_import": False,
        "note": (
            "Base features are legacy values keyed by prepared frame; gap fill, rolling "
            "features and 120 Hz mapping were recomputed. settings.segmentation holds app "
            "defaults; the legacy run did not record its own settings."
        ),
        "legacy_rows": len(legacy),
        "imported_rows": len(table),
        "recomputed_versus_legacy": checks,
    }
    s5._write_json(paths.run_meta, meta)

    s5.validate_s5_run_for_downstream(paths.run_dir)
    latest = find_latest_eligible_s5_run(session_root)
    _require(
        latest is not None and Path(latest.run_dir).resolve() == paths.run_dir.resolve(),
        "S5 discovery does not accept the imported run.",
    )
    return paths.run_dir, checks


def run_app_s5(session_root: Path) -> Path:
    """Segment the app-geometry prepared video with the app's default S5 settings."""

    result = s5.run_blob_feature_extraction(
        s5.BlobFeaturesRequest(session_root=session_root, run_purpose=RUN_PURPOSE)
    )
    _require(result.success, f"App S5 failed: {result.error_message}")
    s5.validate_s5_run_for_downstream(result.run_dir)
    _require(find_latest_eligible_s5_run(session_root) is not None, "S5 is not eligible.")
    return result.run_dir


# --------------------------------------------------------------------------
# Session orchestration
# --------------------------------------------------------------------------


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_log(path: Path, **entries: object) -> None:
    lines = [f"{key}: {value}" for key, value in entries.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _load_script(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise LegacyImportError(f"Cannot load {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def final_csv_path(row: SessionRow, output_root: Path, config: ImportConfig) -> Path:
    """Return ``<csv_dirname>/<mouse>.csv``, or the configured name for a repeated mouse."""

    name = config.csv_names.get(row.old_session, row.mouse)
    return output_root / config.csv_dirname / f"{name}.csv"


def check_framewise_csv(path: Path, first_frame: int, end_exclusive: int) -> dict[str, Any]:
    """Require exactly one row per raw frame from ``first_frame`` to the trim end."""

    _require(path.name == FINAL_CSV_FORMAT, f"Exporter wrote {path.name}, not {FINAL_CSV_FORMAT}.")
    table = pd.read_csv(path, usecols=["frame", "dense_frame_idx"])
    frames = table["frame"].to_numpy()
    expected = np.arange(first_frame, end_exclusive)
    _require(
        np.array_equal(frames, expected),
        f"CSV frames are not exactly {first_frame}..{end_exclusive - 1}: {len(frames)} rows, "
        f"{len(frames) - len(np.unique(frames))} duplicates, "
        f"{len(np.setdiff1d(expected, frames))} missing.",
    )
    blank = frames[table["dense_frame_idx"].isna().to_numpy()]
    return {
        "first_frame": first_frame,
        "last_frame": end_exclusive - 1,
        "rows": len(frames),
        "rows_without_behavior_sample": [int(value) for value in blank],
    }


def check_output_target(row: SessionRow, output_root: Path, config: ImportConfig) -> None:
    """Refuse any target that already exists or duplicates an app session."""

    target = output_root / row.old_session
    _require(not target.exists(), f"Session folder already exists: {target}")
    is_default = output_root.resolve() == config.default_output_root.resolve()
    _require(
        not (is_default and row.mouse in config.existing_mice),
        f"Mouse {row.mouse} already has an app session; skipped by owner decision.",
    )
    final_csv = final_csv_path(row, output_root, config)
    _require(not final_csv.exists(), f"Final CSV already exists: {final_csv}")


def import_session(
    sources: LegacySources,
    output_root: Path,
    registry_root: Path,
    config: ImportConfig,
    geometry: str,
) -> dict[str, Any]:
    """Run the complete import for one gate-checked session."""

    row = sources.row
    check_output_target(row, output_root, config)
    project = ProjectService().create_project(output_root, row.old_session)
    root = project.root_dir
    record_dir = root / IMPORT_DIRNAME
    record_dir.mkdir()
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    marker = {
        "source": IMPORT_MARKER,
        "legacy_session": row.old_session,
        "legacy_iteration": config.legacy_iteration,
        "geometry": geometry,
        "imported_at": _iso_now(),
    }
    stages: dict[str, Any] = {}
    report: dict[str, Any] = {
        **marker,
        "session_root": str(root),
        "status": "running",
        "gates": dict(sources.checks),
        "stages": stages,
    }

    def begin(stage: str) -> None:
        print(f"[{row.old_session}] {_iso_now()} {stage}", flush=True)
        s3._write_json(record_dir / "import_report.json", report)

    try:
        s3._write_json(record_dir / "legacy_prepare_meta.json", sources.prepare_meta)
        begin("S1")
        mapping = None
        if geometry == GEOMETRY_APP:
            stages["s1"], mapping = import_s1_app(sources, project, config, marker)
        else:
            stages["s1"] = import_s1(sources, project, config, marker)
        begin("S2")
        s2_run = import_s2(sources, root, timestamp, marker, mapping)
        stages["s2"] = {"run_id": s2_run.name}
        begin("S3")
        s3_run, blanked = import_s3(sources, root, s2_run, timestamp, config, marker, mapping)
        stages["s3"] = {"run_id": s3_run.name, "headstage_points_blanked_by_acceptance": blanked}
        begin("S4")
        s4_result = run_pose_finalization(
            PoseFinalizationRequest(session_root=root, s3_run_dir=s3_run, run_purpose=RUN_PURPOSE)
        )
        _require(
            s4_result.success and find_latest_eligible_s4_run(root) is not None,
            f"S4 is not eligible: {s4_result.status}",
        )
        stages["s4"] = {"run_id": s4_result.run_id, "status": s4_result.status}
        begin("S5")
        if geometry == GEOMETRY_APP:
            s5_run = run_app_s5(root)
            stages["s5"] = {"run_id": s5_run.name, "computed_by_app": True}
        else:
            s5_run, checks = import_s5(sources, root, timestamp, marker)
            stages["s5"] = {"run_id": s5_run.name, "recomputed_versus_legacy": checks}
        begin("S6")
        s6_result = run_combined_feature_extraction(
            CombinedFeaturesRequest(
                session_root=root,
                s4_run_dir=s4_result.run_dir,
                s5_run_dir=s5_run,
                run_purpose=RUN_PURPOSE,
            )
        )
        _require(
            s6_result.success and find_latest_eligible_s6_for_s7(root) is not None,
            f"S6 is not eligible: {s6_result.status}",
        )
        stages["s6"] = {"run_id": s6_result.run_id, "status": s6_result.status}
        begin("S7-S9 and CSV export")
        resumed = _load_script("_hala_ri_resume_to_legacy_csv").resume_session(
            root, registry_root=registry_root, report_dir=record_dir, run_purpose=RUN_PURPOSE
        )
        stages["s7_to_csv"] = [
            {key: step.get(key) for key in ("stage", "ok", "run_id", "status", "job_dir")}
            for step in resumed["steps"]
        ]
        _require(bool(resumed.get("success")), f"S7-S9 failed: {resumed.get('error_message')}")
        exported = Path(resumed["csv_path"])
        report["csv_check"] = check_framewise_csv(
            exported, row.trim_start, row.raw_frames if row.trim_end is None else row.trim_end
        )
        csv_path = final_csv_path(row, output_root, config)
        _require(not csv_path.exists(), f"Final CSV already exists: {csv_path}")
        csv_path.parent.mkdir(exist_ok=True)
        shutil.copyfile(exported, csv_path)
        report["csv_path"] = str(csv_path)
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        s3._write_json(record_dir / "import_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line importer; return 1 when any session stopped."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        choices=(GEOMETRY_LEGACY, GEOMETRY_APP),
        required=True,
        help="Prepared-video geometry; deliberately has no default.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Check gates; write nothing.")
    parser.add_argument("--only", nargs="+", metavar="SESSION", help="Import only these sessions.")
    parser.add_argument("--output-root", type=Path, help="Parent folder for session folders.")
    parser.add_argument("--sessions-csv", type=Path, default=DEFAULT_SESSIONS_CSV)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--paths", type=Path, default=DEFAULT_PATHS, help="Local file with the real lab paths."
    )
    parser.add_argument("--registry-root", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args(argv)

    config = load_import_config(args.config, args.paths)
    output_root = (args.output_root or config.default_output_root).expanduser()
    rows = load_session_rows(args.sessions_csv, args.paths)
    targets = [final_csv_path(row, output_root, config) for row in rows]
    _require(len(set(targets)) == len(targets), "Two sessions would write the same final CSV.")
    if args.only:
        unknown = sorted(set(args.only) - {row.old_session for row in rows})
        if unknown:
            parser.error(f"Sessions not in {args.sessions_csv}: {', '.join(unknown)}")
        rows = [row for row in rows if row.old_session in args.only]
    if not args.dry_run:
        for path in (output_root, args.registry_root):
            if not path.is_dir():
                parser.error(f"Folder does not exist: {path}")

    failures = 0
    for row in rows:
        if row.action != "import":
            print(
                f"NOT IMPORTED {row.old_session}: action={row.action}. Run it through the app; "
                "crop confirmation and tracking acceptance need a person.",
                flush=True,
            )
            continue
        try:
            check_output_target(row, output_root, config)
            sources = collect_sources(row, config, args.geometry)
            if args.dry_run:
                print(f"PASS {row.old_session}: {json.dumps(dict(sources.checks))}", flush=True)
                continue
            report = import_session(
                sources, output_root, args.registry_root, config, args.geometry
            )
            print(f"DONE {row.old_session}: {report['csv_path']}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one session must not hide the others
            failures += 1
            print(f"STOPPED {row.old_session}: {type(exc).__name__}: {exc}", flush=True)
            if not isinstance(exc, LegacyImportError):
                traceback.print_exc()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
