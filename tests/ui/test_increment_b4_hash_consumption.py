"""Increment B.4: scientific artifact hash/consumption consistency."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from tests.ui.test_increment_b1_authoritative_validation import (
    _LAB_SESSION,
    _S8_ID,
    _eligible_published,
    _lab_sentinels,
    _package_dir,
    _rewrite_session_paths,
    _sha256,
)

from project.file_digest import clear_digest_cache
from project.file_digest import sha256_file as real_sha256_file
from project.validation_memo import clear_validation_memo
from project.validation_policy import authoritative_validation_scope
from results_packaging.contracts import IntakeError
from results_packaging.eligibility import validate_s8_source_for_packaging
from results_packaging.publication import (
    _revalidate_sources_before_publish as real_revalidate,
)
from results_packaging.publication import run_results_packaging_publication
from results_packaging.runner import ResultsPackagingRequest

_SIBLING_S8_ID = "behavioral_arbitration__20261028T155722"
_STAMP_DEMONSTRATED = "20991224T400001"


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = _lab_sentinels()
    dest = tmp_path_factory.mktemp("pq5_incb4_prod") / "session"
    shutil.copytree(_LAB_SESSION, dest)
    _rewrite_session_paths(dest, _LAB_SESSION)
    yield dest
    assert _lab_sentinels() == before


def _s8_dir(session: Path, run_id: str = _S8_ID) -> Path:
    return session / "behavioral_arbitration" / run_id


def _replace_preserve_mtime(path: Path, payload: bytes) -> tuple[bytes, os.stat_result]:
    original = path.read_bytes()
    stat = path.stat()
    path.write_bytes(payload)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return original, stat


def _restore(path: Path, original: bytes, stat: os.stat_result) -> None:
    path.write_bytes(original)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def _publish(
    session: Path,
    timestamp: str,
    *,
    s8_run_dir: Path | None = None,
    output_root: Path | None = None,
) -> Any:
    request = ResultsPackagingRequest(
        session_root=session,
        s8_run_dir=s8_run_dir or _s8_dir(session),
        timestamp=timestamp,
        build_package_tables=True,
        output_root=output_root,
    )
    return run_results_packaging_publication(request)


def _cleanup(session: Path, timestamp: str) -> None:
    published = _package_dir(session, timestamp)
    if published.exists():
        shutil.rmtree(published, ignore_errors=True)


def _assert_consistent_publication(session: Path, timestamp: str, result: Any) -> None:
    """Publication may fail closed or succeed only from the selected source."""

    original_bouts = _sha256(_s8_dir(session) / "behavior_bouts.parquet")
    original_states = _sha256(_s8_dir(session) / "behavior_states.parquet")
    if result is None or not result.success:
        assert not _eligible_published(session, timestamp)
        return

    assert _eligible_published(session, timestamp)
    run_dir = _package_dir(session, timestamp)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    packaged = pd.read_parquet(run_dir / "behavior_bouts.parquet")
    source_s8 = meta["source_s8"]
    assert result.source_s8_run_id == _S8_ID
    assert source_s8["run_id"] == _S8_ID
    assert str(source_s8["behavior_bouts_sha256"]).lower() == original_bouts.lower()
    assert str(source_s8["behavior_states_sha256"]).lower() == original_states.lower()
    packaged_ids = set(packaged["run_id"].astype(str).unique())
    assert packaged_ids == {_S8_ID}
    source_ids = set(packaged["source_s8_run_id"].astype(str).unique())
    assert source_ids == {_S8_ID}


def test_demonstrated_same_size_bouts_replacement_cannot_publish_sibling_science(
    production_session: Path,
) -> None:
    """Preserve the demonstrated incorrect-publication path as a regression.

    Same-size preserved-mtime replacement of behavior_bouts.parquet between
    hash and first parquet read, then restoration of the original bytes before
    independent pre-publication revalidation, previously published sibling
    scientific rows while provenance recorded the original digest.
    """

    selected_bouts = _s8_dir(production_session) / "behavior_bouts.parquet"
    sibling_bouts = _s8_dir(production_session, _SIBLING_S8_ID) / "behavior_bouts.parquet"
    original = selected_bouts.read_bytes()
    sibling = sibling_bouts.read_bytes()
    original_stat = selected_bouts.stat()
    assert len(original) == len(sibling)
    assert original != sibling
    original_digest = _sha256(selected_bouts)
    sibling_digest = _sha256(sibling_bouts)
    assert original_digest != sibling_digest

    swapped = {"done": False}

    def hashing(path: Path | str) -> str:
        digest = real_sha256_file(path)
        resolved = Path(path).expanduser().resolve()
        if resolved == selected_bouts.resolve() and not swapped["done"]:
            swapped["done"] = True
            selected_bouts.write_bytes(sibling)
            os.utime(
                selected_bouts,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )
        return digest

    def revalidate(**kwargs: Any) -> None:
        _restore(selected_bouts, original, original_stat)
        return real_revalidate(**kwargs)

    clear_validation_memo()
    clear_digest_cache()
    result = None
    try:
        with patch("project.file_digest.sha256_file", side_effect=hashing), patch(
            "results_packaging.publication._revalidate_sources_before_publish",
            side_effect=revalidate,
        ):
            try:
                result = _publish(production_session, _STAMP_DEMONSTRATED)
            except Exception:
                result = None
        assert swapped["done"]
        _assert_consistent_publication(
            production_session, _STAMP_DEMONSTRATED, result
        )
        if result is not None and result.success:
            packaged = pd.read_parquet(
                _package_dir(production_session, _STAMP_DEMONSTRATED)
                / "behavior_bouts.parquet"
            )
            assert _SIBLING_S8_ID not in set(packaged["run_id"].astype(str))
    finally:
        _restore(selected_bouts, original, original_stat)
        _cleanup(production_session, _STAMP_DEMONSTRATED)


def _run_with_hash_swap(
    *,
    target: Path,
    replacement: bytes,
    restore_before_revalidate: bool,
    publish_session: Path,
    timestamp: str,
) -> Any:
    original = target.read_bytes()
    stat = target.stat()
    swapped = {"done": False}

    def hashing(path: Path | str) -> str:
        digest = real_sha256_file(path)
        resolved = Path(path).expanduser().resolve()
        if resolved == target.resolve() and not swapped["done"]:
            swapped["done"] = True
            target.write_bytes(replacement)
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return digest

    def revalidate(**kwargs: Any) -> None:
        if restore_before_revalidate:
            _restore(target, original, stat)
        return real_revalidate(**kwargs)

    clear_validation_memo()
    clear_digest_cache()
    result = None
    try:
        with patch("project.file_digest.sha256_file", side_effect=hashing), patch(
            "results_packaging.publication._revalidate_sources_before_publish",
            side_effect=revalidate,
        ):
            try:
                result = _publish(publish_session, timestamp)
            except Exception:
                result = None
        assert swapped["done"]
        return result
    finally:
        _restore(target, original, stat)


def _sibling_bytes(session: Path, name: str) -> bytes:
    return (_s8_dir(session, _SIBLING_S8_ID) / name).read_bytes()


def _valid_shifted_sync_bytes(path: Path) -> bytes:
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: np.array(archive[name], copy=True) for name in archive.files}
    payload["start_frame"] = np.asarray(int(payload["start_frame"]) + 1)
    payload["raw_decode_frame_idx"] = (
        np.asarray(payload["raw_decode_frame_idx"], dtype=np.int64) + 1
    )
    buffer_path = path.with_suffix(".replacement.npz")
    np.savez(buffer_path, **payload)
    data = buffer_path.read_bytes()
    buffer_path.unlink()
    return data


def test_a_replacement_between_hash_and_first_read(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "behavior_bouts.parquet"
    stamp = "20991224T400010"
    try:
        result = _run_with_hash_swap(
            target=target,
            replacement=_sibling_bytes(production_session, "behavior_bouts.parquet"),
            restore_before_revalidate=False,
            publish_session=production_session,
            timestamp=stamp,
        )
        _assert_consistent_publication(production_session, stamp, result)
    finally:
        _cleanup(production_session, stamp)


def test_b_same_size_preserved_mtime_replacement(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "behavior_states.parquet"
    sibling = _sibling_bytes(production_session, "behavior_states.parquet")
    assert len(target.read_bytes()) == len(sibling)
    stamp = "20991224T400011"
    try:
        result = _run_with_hash_swap(
            target=target,
            replacement=sibling,
            restore_before_revalidate=True,
            publish_session=production_session,
            timestamp=stamp,
        )
        _assert_consistent_publication(production_session, stamp, result)
        if result is not None and result.success:
            packaged = pd.read_parquet(
                _package_dir(production_session, stamp) / "behavior_bouts.parquet"
            )
            assert set(packaged["run_id"].astype(str).unique()) == {_S8_ID}
    finally:
        _cleanup(production_session, stamp)


def test_c_replacement_restored_before_post_read_verification(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "behavior_bouts.parquet"
    original = target.read_bytes()
    stat = target.stat()
    sibling = _sibling_bytes(production_session, "behavior_bouts.parquet")
    swapped = {"done": False}

    def hashing(path: Path | str) -> str:
        digest = real_sha256_file(path)
        resolved = Path(path).expanduser().resolve()
        if resolved == target.resolve() and not swapped["done"]:
            swapped["done"] = True
            target.write_bytes(sibling)
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return digest

    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot

    def consume_and_restore(self: Any, path: Path) -> Any:
        snapshot = real_consume(self, path)
        if Path(path).resolve() == target.resolve() and swapped["done"]:
            _restore(target, original, stat)
        return snapshot

    stamp = "20991224T400012"
    clear_validation_memo()
    clear_digest_cache()
    result = None
    try:
        with patch("project.file_digest.sha256_file", side_effect=hashing), patch(
            "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
            consume_and_restore,
        ):
            try:
                result = _publish(production_session, stamp)
            except Exception:
                result = None
        assert swapped["done"]
        _restore(target, original, stat)
        _assert_consistent_publication(production_session, stamp, result)
    finally:
        _restore(target, original, stat)
        _cleanup(production_session, stamp)


def test_d_replacement_restored_before_final_publication(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "behavior_bouts.parquet"
    stamp = "20991224T400013"
    try:
        result = _run_with_hash_swap(
            target=target,
            replacement=_sibling_bytes(production_session, "behavior_bouts.parquet"),
            restore_before_revalidate=True,
            publish_session=production_session,
            timestamp=stamp,
        )
        _assert_consistent_publication(production_session, stamp, result)
        if result is not None and result.success:
            packaged = pd.read_parquet(
                _package_dir(production_session, stamp) / "behavior_bouts.parquet"
            )
            assert _SIBLING_S8_ID not in set(packaged["run_id"].astype(str))
    finally:
        _cleanup(production_session, stamp)


def test_e_prepared_sync_replacement_during_consumption(
    production_session: Path,
) -> None:
    target = production_session / "preprocess" / "prepared_sync.npz"
    original = target.read_bytes()
    stat = target.stat()
    replacement = _valid_shifted_sync_bytes(target)
    stamp = "20991224T400014"
    try:
        result = _run_with_hash_swap(
            target=target,
            replacement=replacement,
            restore_before_revalidate=True,
            publish_session=production_session,
            timestamp=stamp,
        )
        _restore(target, original, stat)
        _assert_consistent_publication(production_session, stamp, result)
        if result is not None and result.success:
            sync_index = pd.read_parquet(
                _package_dir(production_session, stamp) / "sync_index.parquet"
            )
            original_decode = int(
                np.load(target, allow_pickle=False)["raw_decode_frame_idx"][0]
            )
            assert int(sync_index["raw_decode_frame_idx"].iloc[0]) == original_decode
    finally:
        _restore(target, original, stat)
        _cleanup(production_session, stamp)


def test_f_valid_json_replacement_during_metadata_consumption(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "run_meta.json"
    sibling = (_s8_dir(production_session, _SIBLING_S8_ID) / "run_meta.json").read_bytes()
    json.loads(sibling.decode("utf-8"))
    stamp = "20991224T400015"
    try:
        result = _run_with_hash_swap(
            target=target,
            replacement=sibling,
            restore_before_revalidate=True,
            publish_session=production_session,
            timestamp=stamp,
        )
        _assert_consistent_publication(production_session, stamp, result)
        if result is not None and result.success:
            meta = json.loads(
                (_package_dir(production_session, stamp) / "run_meta.json").read_text(
                    encoding="utf-8"
                )
            )
            assert meta["source_s8"]["run_id"] == _S8_ID
    finally:
        _cleanup(production_session, stamp)


def test_g_mutation_after_immutable_snapshot_established(
    production_session: Path,
) -> None:
    target = _s8_dir(production_session) / "behavior_bouts.parquet"
    original = target.read_bytes()
    stat = target.stat()
    sibling = _sibling_bytes(production_session, "behavior_bouts.parquet")
    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot
    mutated = {"done": False}

    def consume_then_mutate(self: Any, path: Path) -> Any:
        snapshot = real_consume(self, path)
        if Path(path).resolve() == target.resolve() and not mutated["done"]:
            mutated["done"] = True
            target.write_bytes(sibling)
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return snapshot

    stamp = "20991224T400016"
    clear_validation_memo()
    clear_digest_cache()
    result = None
    try:
        with patch(
            "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
            consume_then_mutate,
        ):
            try:
                result = _publish(production_session, stamp)
            except Exception:
                result = None
        assert mutated["done"]
        _restore(target, original, stat)
        _assert_consistent_publication(production_session, stamp, result)
    finally:
        _restore(target, original, stat)
        _cleanup(production_session, stamp)


def test_h_valid_unchanged_source_publication(production_session: Path) -> None:
    stamp = "20991224T400017"
    clear_validation_memo()
    clear_digest_cache()
    try:
        result = _publish(production_session, stamp)
        assert result.success
        _assert_consistent_publication(production_session, stamp, result)
    finally:
        _cleanup(production_session, stamp)


def test_i_repair_and_retry_after_failure(production_session: Path) -> None:
    target = _s8_dir(production_session) / "behavior_bouts.parquet"
    original = target.read_bytes()
    stat = target.stat()
    fail_stamp = "20991224T400018"
    retry_stamp = "20991224T400019"
    try:
        target.write_bytes(b"not-a-parquet")
        failed = None
        try:
            failed = _publish(production_session, fail_stamp)
        except Exception:
            failed = None
        assert failed is None or not failed.success
        assert not _eligible_published(production_session, fail_stamp)
        _restore(target, original, stat)
        retried = _publish(production_session, retry_stamp)
        assert retried.success
        _assert_consistent_publication(production_session, retry_stamp, retried)
    finally:
        _restore(target, original, stat)
        _cleanup(production_session, fail_stamp)
        _cleanup(production_session, retry_stamp)


def test_explicit_foreign_session_s8_cannot_silently_bind(
    production_session: Path,
) -> None:
    foreign = _LAB_SESSION / "behavioral_arbitration" / _S8_ID
    with authoritative_validation_scope(), pytest.raises(IntakeError):
        validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=foreign,
        )
    stamp = "20991224T400020"
    result = None
    try:
        try:
            result = _publish(
                production_session,
                stamp,
                s8_run_dir=foreign,
            )
        except Exception:
            result = None
        assert result is None or not result.success
        assert not _eligible_published(production_session, stamp)
    finally:
        _cleanup(production_session, stamp)


def test_custom_output_root_preserves_session_and_source_binding(
    production_session: Path,
    tmp_path: Path,
) -> None:
    stamp = "20991224T400021"
    output_root = tmp_path / "custom_results"
    try:
        result = _publish(
            production_session,
            stamp,
            output_root=output_root,
        )
        assert result.success
        run_dir = output_root / f"results_package__{stamp}"
        assert run_dir.is_dir()
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        assert Path(meta["session_root"]).resolve() == production_session.resolve()
        assert meta["source_s8"]["run_id"] == _S8_ID
        packaged = pd.read_parquet(run_dir / "behavior_bouts.parquet")
        assert set(packaged["run_id"].astype(str).unique()) == {_S8_ID}
        default_dir = _package_dir(production_session, stamp)
        assert not default_dir.exists()
    finally:
        if output_root.exists():
            shutil.rmtree(output_root, ignore_errors=True)

