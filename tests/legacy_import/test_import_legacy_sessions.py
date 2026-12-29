"""Gates and conversions of the legacy session importer (synthetic data only)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str) -> ModuleType:
    if name in sys.modules:  # other test files import the same script
        return sys.modules[name]
    spec = spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


importer = _load("import_legacy_sessions")
comparison = _load("compare_legacy_import")
LegacyImportError = importer.LegacyImportError


def _domains(**changes: Any) -> dict[str, Any]:
    frames = 10
    values: dict[str, Any] = {
        "raw_frames": 30,
        "trim_start": 20,
        "trim_end": None,
        "video_frames": frames,
        "sync": {
            "prepared_frame_idx": np.arange(frames - 1),
            "raw_frame_idx": 20 + np.arange(frames - 1),
        },
        "pose_frames": np.arange(frames),
        "track_frames": np.arange(1, frames),
        "blob_frames": np.arange(frames),
    }
    return {**values, **changes}


def test_frame_domains_accept_legacy_sync_without_last_container_frame() -> None:
    checks = importer.check_frame_domains(**_domains())
    assert checks["prepared_frames"] == 10
    assert checks["legacy_sync_frames"] == 9


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"video_frames": 9}, "Prepared video has 9"),
        (
            {"sync": {"prepared_frame_idx": np.arange(10), "raw_frame_idx": 20 + np.arange(10)}},
            "Legacy sync has 10",
        ),
        (
            {"sync": {"prepared_frame_idx": np.arange(9), "raw_frame_idx": 21 + np.arange(9)}},
            "one-to-one map",
        ),
        ({"pose_frames": np.arange(11)}, "pose frames 0..10"),
        ({"pose_frames": np.arange(5)}, "frames without pose"),
        ({"blob_frames": np.arange(9)}, "1 missing"),
        ({"blob_frames": np.arange(11)}, "1 out of range"),
    ],
)
def test_frame_domains_reject_disagreement(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(LegacyImportError, match=message):
        importer.check_frame_domains(**_domains(**changes))


def _pointer(content: bytes) -> bytes:
    oid = hashlib.sha256(content).hexdigest()
    return importer.LFS_POINTER_PREFIX + f"\noid sha256:{oid}\nsize {len(content)}\n".encode()


def _store(repo: Path, content: bytes, stored: bytes) -> None:
    oid = hashlib.sha256(content).hexdigest()
    target = repo / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    target.parent.mkdir(parents=True)
    target.write_bytes(stored)


def test_lfs_pointer_resolves_to_verified_object(tmp_path: Path) -> None:
    _store(tmp_path, b"payload", b"payload")
    assert importer.resolve_lfs_bytes(_pointer(b"payload"), tmp_path) == b"payload"
    assert importer.resolve_lfs_bytes(b"plain", tmp_path) == b"plain"


def test_lfs_pointer_rejects_missing_or_corrupt_object(tmp_path: Path) -> None:
    with pytest.raises(LegacyImportError, match="not available"):
        importer.resolve_lfs_bytes(_pointer(b"payload"), tmp_path)
    _store(tmp_path, b"payload", b"damaged")
    with pytest.raises(LegacyImportError, match="digest"):
        importer.resolve_lfs_bytes(_pointer(b"payload"), tmp_path)


def _legacy_meta(*, shift: float = 0.0) -> dict[str, Any]:
    # Native 100x50 at (10, 20), scale 2, padded by 4 px at the top.
    forward = np.array([[2.0, 0.0, -20.0 + shift], [0.0, 2.0, -36.0], [0.0, 0.0, 1.0]])
    return {
        "raw_video": {"width": 400, "height": 300},
        "prepare": {
            "geometry": {
                "quad_raw_tl_tr_br_bl": [[10, 20], [109, 20], [109, 69], [10, 69]],
                "H_raw_to_prepared_3x3": forward.tolist(),
                "H_prepared_to_raw_3x3": np.linalg.inv(forward).tolist(),
                "out_size_wh": [200, 108],
            },
            "canonical_resolution": {
                "enabled": True,
                "uniform_scale": 2.0,
                "scaled_wh": [200, 100],
                "pad_left": 0,
                "pad_top": 4,
            },
            "filters": {"roi": [10, 20, 109, 69], "transpose": None, "hflip": False},
        },
    }


def test_crop_plan_keeps_legacy_geometry() -> None:
    plan, pre_crop = importer.build_legacy_crop_plan(_legacy_meta())
    assert plan.native_size_wh == (100, 50)
    assert plan.canonical_geometry.padding_bottom == 4
    assert plan.pre_crop_roi.width == 400
    assert not pre_crop.enabled


def test_crop_plan_records_legacy_left_crop() -> None:
    meta = _legacy_meta()
    meta["prepare"]["initial_left_crop"] = {
        "enabled": True,
        "keep_left_of_x": 299,
        "source_size_wh": [300, 300],
    }
    plan, pre_crop = importer.build_legacy_crop_plan(meta)
    assert pre_crop.boundary_px == 300
    assert plan.pre_crop_roi.width == 300


def test_crop_plan_rejects_homography_of_another_video() -> None:
    with pytest.raises(LegacyImportError, match="misses the padded output rectangle by 2.00 px"):
        importer.build_legacy_crop_plan(_legacy_meta(shift=2.0))


def _blob_table() -> pd.DataFrame:
    frames = np.array([0, 1, 1, 2, 3])
    table = pd.DataFrame({"orig_frame_idx": frames})
    for offset, name in enumerate(importer.SOURCE_FEATURE_COLS):
        table[name] = frames * 0.5 + offset
    table["cc_count_raw"] = 1
    table["cc_count"] = 1.0
    return table


def test_blob_collapse_keeps_values_and_nan_per_frame() -> None:
    table = _blob_table()
    table.loc[table["orig_frame_idx"] == 2, "solidity"] = np.nan
    source = importer.collapse_legacy_blobs(table, 4)
    assert source["frame_idx"].tolist() == [0, 1, 2, 3]
    expected = table.drop_duplicates("orig_frame_idx")["solidity"].to_numpy()
    np.testing.assert_array_equal(source["solidity"].to_numpy(), expected)


def test_blob_collapse_rejects_conflicts_and_gaps() -> None:
    conflict = _blob_table()
    conflict.loc[2, "solidity"] += 1.0
    with pytest.raises(LegacyImportError, match="differ within one prepared frame"):
        importer.collapse_legacy_blobs(conflict, 4)
    with pytest.raises(LegacyImportError, match="do not cover"):
        importer.collapse_legacy_blobs(_blob_table(), 5)


def _config(root: Path) -> Any:
    return importer.ImportConfig(
        legacy_repo=root,
        legacy_iteration="v5",
        default_output_root=root,
        csv_dirname="csv_v2",
        csv_names={"5_second_up": "5_second"},
        nidaq_variable="frame_times_up",
        nidaq_units="seconds",
        approver="tester",
        approval_date="2026-01-01",
        git_history_commit="abc",
        existing_mice=("77",),
        crop_shift_files={},
    )


def _row(name: str, mouse: str) -> Any:
    return importer.SessionRow(
        old_session=name,
        mouse=mouse,
        raw_frames=30,
        raw_size_bytes=1,
        trim_start=20,
        trim_end=None,
        meta_source="on_disk",
        sync_source="on_disk",
        raw_video=Path("raw.avi"),
        nidaq_mat=Path("sync.mat"),
        action="import",
    )


def test_output_target_never_overwrites(tmp_path: Path) -> None:
    config = _config(tmp_path)
    importer.check_output_target(_row("1_up", "1"), tmp_path, config)
    with pytest.raises(LegacyImportError, match="already has an app session"):
        importer.check_output_target(_row("77_up", "77"), tmp_path, config)
    (tmp_path / "1_up").mkdir()
    with pytest.raises(LegacyImportError, match="already exists"):
        importer.check_output_target(_row("1_up", "1"), tmp_path, config)


SESSION_LISTS = (
    importer.DEFAULT_SESSIONS_CSV,
    importer.IMPORT_DOCS / "acceptance_9172.csv",
)


def _paths_file(tmp_path: Path) -> Path:
    names = [n for path in SESSION_LISTS for n in pd.read_csv(path)["old_session"].astype(str)]
    payload = {
        "legacy_repo": str(tmp_path / "legacy"),
        "default_output_root": str(tmp_path / "sessions"),
        "sessions": {
            name: {
                "raw_video": str(tmp_path / name / "raw.avi"),
                "nidaq_mat": str(tmp_path / name / "sync.mat"),
            }
            for name in names
        },
    }
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_committed_session_lists_and_config_load(tmp_path: Path) -> None:
    paths = _paths_file(tmp_path)
    config = importer.load_import_config(importer.DEFAULT_CONFIG, paths)
    assert config.legacy_repo == tmp_path / "legacy"
    assert config.default_output_root == tmp_path / "sessions"
    rows = [row for path in SESSION_LISTS for row in importer.load_session_rows(path, paths)]
    names = {row.old_session for row in rows}
    assert {"4050_up", "4050_final_up", "9172_up"} <= names
    assert all(row.raw_video == tmp_path / row.old_session / "raw.avi" for row in rows)
    assert all(row.nidaq_mat == tmp_path / row.old_session / "sync.mat" for row in rows)


def test_missing_or_unfilled_local_paths_stop(tmp_path: Path) -> None:
    with pytest.raises(LegacyImportError, match="Local paths file not found"):
        importer.load_import_config(importer.DEFAULT_CONFIG, tmp_path / "absent.yaml")
    example = importer.IMPORT_DOCS / "import_paths.example.yaml"
    with pytest.raises(LegacyImportError, match="must be an absolute path"):
        importer.load_import_config(importer.DEFAULT_CONFIG, example)
    with pytest.raises(LegacyImportError, match="has no session|must be an absolute path"):
        importer.load_session_rows(importer.DEFAULT_SESSIONS_CSV, example)


def test_committed_import_files_hold_no_absolute_paths() -> None:
    absolute = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[A-Za-z0-9]")
    files = [p for p in importer.IMPORT_DOCS.iterdir() if p != importer.DEFAULT_PATHS]
    assert files
    for path in files:
        assert not absolute.search(path.read_text(encoding="utf-8-sig")), path.name


def test_interval_matching_is_one_to_one() -> None:
    reference = np.array([[0, 9], [20, 29]])
    candidate = np.array([[0, 9], [1, 9], [28, 60]])
    assert comparison.match_intervals(reference, candidate, 0.5) == 1
    assert comparison.match_intervals(reference, candidate, 0.0) == 2


def test_binary_agreement_and_pearson() -> None:
    result = comparison.binary_agreement(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]))
    assert result["agreement"] == 0.75
    assert result["kappa"] == 0.5
    assert comparison.pearson(np.array([1.0, 2.0, 3.0, np.nan]), np.array([2.0, 4.0, 6.0, 1])) == 1
    assert comparison.pearson(np.ones(4), np.arange(4.0)) is None


def test_output_target_refuses_existing_csv(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert importer.final_csv_path(_row("1_up", "1"), tmp_path, config).name == "1.csv"
    assert (
        importer.final_csv_path(_row("5_second_up", "5"), tmp_path, config).name == "5_second.csv"
    )
    (tmp_path / "csv_v2").mkdir()
    (tmp_path / "csv_v2" / "1.csv").touch()
    with pytest.raises(LegacyImportError, match="Final CSV already exists"):
        importer.check_output_target(_row("1_up", "1"), tmp_path, config)


def test_csv_helper_accepts_v2_rows_without_dense_sample(tmp_path: Path) -> None:
    path = tmp_path / "legacy_framewise_v2.csv"
    path.write_text("frame,dense_frame_idx\n5,0\n6,1\n7,\n", encoding="utf-8")
    result = _load("_hala_ri_export_legacy_csv")._dense_continuity(path)
    assert result["n_rows"] == 3
    assert result["n_blank_dense"] == 1
    assert result["dense_max"] == 1


def test_app_geometry_reproduces_the_app_session_9172_homography() -> None:
    # Quads and app matrix recorded in the two prepare_meta.json files of 9172.
    legacy_quad = [
        [540.4324951171875, 482.9535217285156],
        [1374.6859130859375, 491.1458435058594],
        [1370.5277099609375, 914.5960083007812],
        [536.2742919921875, 906.4036865234375],
    ]
    app_forward = [
        [1.105643951140078, 0.01085722047990834, -600.559928614625],
        [-0.01083604039083427, 1.1034809581618732, -497.8643764250669],
        [0.0, 0.0, 1.0],
    ]
    legacy, _ = importer.build_legacy_crop_plan(_legacy_meta())
    legacy = legacy.model_copy(update={"quad_raw_tl_tr_br_bl": np.array(legacy_quad)})
    plan = importer.build_app_crop_plan(legacy, importer.PreprocessConfig())
    assert plan.prepared_size_wh == (928, 528)
    assert plan.native_size_wh == (840, 428)
    corners = np.array([[500.0, 450.0], [1400.0, 450.0], [1400.0, 950.0], [500.0, 950.0]])
    np.testing.assert_allclose(
        importer.project_points(plan.H_raw_to_prepared_3x3, corners),
        importer.project_points(np.array(app_forward), corners),
        atol=0.01,
    )


def test_frame_domains_skip_blobs_only_when_they_are_unused() -> None:
    checks = importer.check_frame_domains(**_domains(blob_frames=None))
    assert checks["blob_source_frames"] is None


def test_mapping_moves_only_coordinates(tmp_path: Path) -> None:
    mapping = np.array([[2.0, 0.0, 1.0], [0.0, 0.5, 3.0], [0.0, 0.0, 1.0]])
    table = pd.DataFrame({"x": [10.0, np.nan], "y": [20.0, np.nan], "score": [0.5, 0.1]})
    moved = importer.map_xy_columns(table, mapping, [("x", "y")])
    assert moved.loc[0, ["x", "y", "score"]].tolist() == [21.0, 13.0, 0.5]
    assert moved.loc[1, ["x", "y"]].isna().all()
    assert table.loc[0, "x"] == 10.0

    path = tmp_path / "pose.slp"
    dtype = [("x", "f8"), ("y", "f8"), ("visible", "?"), ("score", "f8")]
    with h5py.File(path, "w") as archive:
        archive["pred_points"] = np.array([(10.0, 20.0, True, 0.5)], dtype=dtype)
        archive["points"] = np.empty(0, dtype=dtype)
    importer.map_slp_points(path, mapping)
    with h5py.File(path) as archive:
        assert archive["pred_points"][0].tolist() == (21.0, 13.0, True, 0.5)


def test_geometry_must_be_chosen_explicitly() -> None:
    with pytest.raises(SystemExit):
        importer.main(["--dry-run"])


def _write_csv(path: Path, frames: list[int]) -> Path:
    dense = [*range(len(frames) - 1), None]
    pd.DataFrame({"frame": frames, "dense_frame_idx": dense}).to_csv(path, index=False)
    return path


def test_framewise_csv_must_hold_every_raw_frame_once(tmp_path: Path) -> None:
    path = tmp_path / "legacy_framewise_v2.csv"
    result = importer.check_framewise_csv(_write_csv(path, [20, 21, 22, 23]), 20, 24)
    assert result["rows"] == 4
    assert result["rows_without_behavior_sample"] == [23]
    for frames in ([21, 22, 23], [20, 21, 23], [20, 21, 21, 22, 23], [20, 21, 22]):
        with pytest.raises(LegacyImportError, match="not exactly 20..23"):
            importer.check_framewise_csv(_write_csv(path, frames), 20, 24)
    with pytest.raises(LegacyImportError, match="Exporter wrote"):
        importer.check_framewise_csv(tmp_path / "legacy_framewise_v1.csv", 20, 24)


def test_crop_shift_needs_the_same_video_and_a_small_residual(tmp_path: Path) -> None:
    video = tmp_path / "prepared_video.mp4"
    video.write_bytes(b"video")
    shift = {
        "prepared_video_sha256": hashlib.sha256(b"video").hexdigest(),
        "held_out_median_residual_px": 0.2,
        "max_regional_bias_px": 0.1,
        "max_frame_corner_px": 0.2,
    }
    path = tmp_path / "shift.json"
    path.write_text(json.dumps(shift), encoding="utf-8")
    assert importer.load_crop_shift(path, video) == shift
    path.write_text(json.dumps({**shift, "max_frame_corner_px": 0.5}), encoding="utf-8")
    with pytest.raises(LegacyImportError, match="limit is 0.5"):
        importer.load_crop_shift(path, video)
    video.write_bytes(b"other")
    with pytest.raises(LegacyImportError, match="different prepared video"):
        importer.load_crop_shift(path, video)
