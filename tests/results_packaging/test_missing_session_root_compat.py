"""Missing recorded session_root compatibility and cross-session binding."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from project.validation_policy import authoritative_validation_scope
from results_packaging.contracts import IntakeError
from results_packaging.eligibility import validate_s8_source_for_packaging
from results_packaging.publication import run_results_packaging_publication
from results_packaging.runner import ResultsPackagingRequest
from tests.results_packaging._fixtures import build_packaging_session
from tests.ui.test_increment_b1_authoritative_validation import (
    _LAB_SESSION,
    _S8_ID,
    _eligible_published,
    _lab_sentinels,
    _package_dir,
    _rewrite_session_paths,
)

_S7_ID = "behavioral_inference__20261026T163224"
_S6_ID = "combined_features__20261025T173244"
_SIBLING_S8_ID = "behavioral_arbitration__20261028T155722"


def _strip_session_root(meta_path: Path) -> None:
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload.pop("session_root", None)
    meta_path.write_text(json.dumps(payload), encoding="utf-8")


def _eligible_patches(info: dict[str, Any]):
    def fake_validate(path: Path | str) -> dict[str, Any]:
        return {
            "s8_run_dir": Path(path).resolve(),
            "status": "completed",
            "source_s7_run_dir": info["s7_run_dir"].resolve(),
            "source_s7_run_id": info["s7_run_id"],
            "source_s6_run_dir": info["s6_run_dir"].resolve(),
            "source_s6_run_id": info["s6_run_id"],
        }

    return (
        patch(
            "results_packaging.eligibility.validate_s8_run_for_downstream",
            side_effect=fake_validate,
        ),
    )


def test_same_session_missing_session_root_remains_compatible(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    session = Path(info["session_root"])
    _strip_session_root(Path(info["s8_run_dir"]) / "run_meta.json")
    s7_meta = Path(info["s7_run_dir"]) / "run_meta.json"
    if s7_meta.is_file():
        _strip_session_root(s7_meta)
    _strip_session_root(Path(info["s6_run_dir"]) / "run_meta.json")

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        with authoritative_validation_scope():
            result = validate_s8_source_for_packaging(
                session, s8_run_dir=info["s8_run_dir"]
            )
    assert result.s8_eligible
    assert result.session_root == session.resolve()
    assert result.s8_run_dir == Path(info["s8_run_dir"]).resolve()


def test_cross_session_missing_session_root_rejected_by_prepared_source_paths(
    tmp_path: Path,
) -> None:
    first = build_packaging_session(tmp_path / "a")
    second = build_packaging_session(tmp_path / "b")
    session_a = Path(first["session_root"])
    foreign_s8 = Path(second["s8_run_dir"])
    _strip_session_root(foreign_s8 / "run_meta.json")
    _strip_session_root(Path(second["s6_run_dir"]) / "run_meta.json")
    s7_meta = Path(second["s7_run_dir"]) / "run_meta.json"
    if s7_meta.is_file():
        _strip_session_root(s7_meta)

    with ExitStack() as stack:
        for item in _eligible_patches(second):
            stack.enter_context(item)
        with authoritative_validation_scope(), pytest.raises(
            IntakeError, match="outside packaging session_root"
        ):
            validate_s8_source_for_packaging(session_a, s8_run_dir=foreign_s8)


def _rewrite_prepared_paths(s6_meta_path: Path, session: Path) -> None:
    payload = json.loads(s6_meta_path.read_text(encoding="utf-8"))
    sync = str((session / "preprocess" / "prepared_sync.npz").resolve())
    video = str((session / "preprocess" / "prepared_video.mp4").resolve())
    for key in ("source_s4", "source_s5"):
        block = payload.get(key)
        if isinstance(block, dict):
            if "prepared_sync" in block:
                block["prepared_sync"] = sync
            source_s1 = block.get("source_s1")
            if isinstance(source_s1, dict):
                source_s1["prepared_sync"] = sync
                source_s1["prepared_video"] = video
    s6_meta_path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture(scope="module")
def production_sessions(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Path, Path]]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = _lab_sentinels()
    root = tmp_path_factory.mktemp("pq5_incb_session_root")
    session_a = root / "session_a"
    session_b = root / "session_b"
    shutil.copytree(_LAB_SESSION, session_a)
    shutil.copytree(_LAB_SESSION, session_b)
    _rewrite_session_paths(session_a, _LAB_SESSION)
    _rewrite_session_paths(session_b, _LAB_SESSION)
    yield session_a, session_b
    assert _lab_sentinels() == before


def _strip_production_session_roots(session: Path) -> None:
    for relative in (
        Path("behavioral_arbitration") / _S8_ID / "run_meta.json",
        Path("behavioral_arbitration") / _SIBLING_S8_ID / "run_meta.json",
        Path("behavioral_inference") / _S7_ID / "run_meta.json",
        Path("combined_features") / _S6_ID / "run_meta.json",
    ):
        path = session / relative
        if path.is_file():
            _strip_session_root(path)


def test_production_same_session_missing_session_root_still_validates(
    production_sessions: tuple[Path, Path],
) -> None:
    session_a, _session_b = production_sessions
    _strip_production_session_roots(session_a)
    clear_validation_memo()
    clear_digest_cache()
    with authoritative_validation_scope():
        result = validate_s8_source_for_packaging(
            session_a,
            s8_run_dir=session_a / "behavioral_arbitration" / _S8_ID,
        )
    assert result.s8_eligible
    assert result.s8_run_id == _S8_ID
    stamp = "20991224T500000"
    published = run_results_packaging_publication(
        ResultsPackagingRequest(
            session_root=session_a,
            s8_run_dir=session_a / "behavioral_arbitration" / _S8_ID,
            timestamp=stamp,
            build_package_tables=True,
        )
    )
    try:
        assert published.success
        assert _eligible_published(session_a, stamp)
    finally:
        published_dir = _package_dir(session_a, stamp)
        if published_dir.exists():
            shutil.rmtree(published_dir, ignore_errors=True)


def test_production_cross_session_missing_session_root_intact_lineage_fails_closed(
    production_sessions: tuple[Path, Path],
) -> None:
    """Intact foreign lineage is rejected; rewritten prepared paths remain a limitation."""
    session_a, session_b = production_sessions
    _strip_production_session_roots(session_a)
    _strip_production_session_roots(session_b)
    foreign_s8 = session_b / "behavioral_arbitration" / _S8_ID
    sibling_bouts = (
        session_b / "behavioral_arbitration" / _SIBLING_S8_ID / "behavior_bouts.parquet"
    )
    selected_bouts = foreign_s8 / "behavior_bouts.parquet"
    original_bouts = selected_bouts.read_bytes()
    selected_bouts.write_bytes(sibling_bouts.read_bytes())
    stamp = "20991224T500001"
    mixed_stamp = "20991224T500002"
    try:
        clear_validation_memo()
        clear_digest_cache()
        with authoritative_validation_scope(), pytest.raises(
            IntakeError, match="outside packaging session_root"
        ):
            validate_s8_source_for_packaging(session_a, s8_run_dir=foreign_s8)

        result = None
        try:
            result = run_results_packaging_publication(
                ResultsPackagingRequest(
                    session_root=session_a,
                    s8_run_dir=foreign_s8,
                    timestamp=stamp,
                    build_package_tables=True,
                )
            )
        except Exception:
            result = None
        assert result is None or not result.success
        assert not _eligible_published(session_a, stamp)

        s6_meta = session_b / "combined_features" / _S6_ID / "run_meta.json"
        original_s6 = s6_meta.read_text(encoding="utf-8")
        _rewrite_prepared_paths(s6_meta, session_a)
        mixed = None
        try:
            mixed = run_results_packaging_publication(
                ResultsPackagingRequest(
                    session_root=session_a,
                    s8_run_dir=foreign_s8,
                    timestamp=mixed_stamp,
                    build_package_tables=True,
                )
            )
        except Exception:
            mixed = None
        published = mixed is not None and mixed.success and _eligible_published(
            session_a, mixed_stamp
        )
        # Remaining limitation: omitted session_root skips identity. Intact
        # foreign prepared sources stay outside the packaging session and fail
        # closed above. Rewriting those prepared paths onto the packaging
        # session can satisfy path containment while S8 science remains foreign.
        if published:
            packaged = pd.read_parquet(
                _package_dir(session_a, mixed_stamp) / "behavior_bouts.parquet"
            )
            packaged_ids = set(packaged["run_id"].astype(str).unique())
            meta = json.loads(
                (_package_dir(session_a, mixed_stamp) / "run_meta.json").read_text(
                    encoding="utf-8"
                )
            )
            assert packaged_ids != {_S8_ID}
            assert Path(str(meta["source_s8"]["run_dir"])).resolve() == foreign_s8.resolve()
        s6_meta.write_text(original_s6, encoding="utf-8")
    finally:
        selected_bouts.write_bytes(original_bouts)
        for used in (stamp, mixed_stamp):
            published_dir = _package_dir(session_a, used)
            if published_dir.exists():
                shutil.rmtree(published_dir, ignore_errors=True)
