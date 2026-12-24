"""Consumed-artifact snapshot threshold, identity, cleanup, and isolation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from project.operation_validation import (
    SNAPSHOT_MEMORY_LIMIT_BYTES,
    AuthoritativeEvidenceScope,
    SourceConsistencyError,
    operation_cached_json_mapping,
    scoped_read_parquet,
)
from project.validation_policy import (
    authoritative_validation_scope,
    current_authoritative_scope,
)

_SNAP_PREFIX = "bsuite-auth-snap-"
_LARGE_SIZE = SNAPSHOT_MEMORY_LIMIT_BYTES + 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _existing_snaps() -> set[Path]:
    root = Path(tempfile.gettempdir())
    return {path.resolve() for path in root.glob(f"{_SNAP_PREFIX}*") if path.is_file()}


def _write_sized(path: Path, size: int, fill: bytes) -> bytes:
    payload = (fill * ((size // len(fill)) + 1))[:size]
    path.write_bytes(payload)
    return payload


def _json_payload(size: int, marker: str) -> bytes:
    prefix = '{"marker": "' + marker + '", "pad": "'
    suffix = '"}'
    pad = max(0, size - len(prefix) - len(suffix))
    return (prefix + ("x" * pad) + suffix).encode("utf-8")


def test_in_memory_threshold_includes_limit(tmp_path: Path) -> None:
    path = tmp_path / "bounded.bin"
    payload = _write_sized(path, SNAPSHOT_MEMORY_LIMIT_BYTES, b"A")
    with authoritative_validation_scope() as scope:
        snapshot = scope.consume_snapshot(path.resolve())
        assert snapshot.data == payload
        assert snapshot.temp_path is None
        assert snapshot.size == SNAPSHOT_MEMORY_LIMIT_BYTES
        assert snapshot.digest == _sha256_bytes(payload)
        assert scope.snapshot_memory_bytes == SNAPSHOT_MEMORY_LIMIT_BYTES
        assert scope.temp_snapshot_bytes == 0


def test_temporary_file_used_above_limit(tmp_path: Path) -> None:
    path = tmp_path / "large.bin"
    payload = _write_sized(path, _LARGE_SIZE, b"B")
    before = _existing_snaps()
    with authoritative_validation_scope() as scope:
        snapshot = scope.consume_snapshot(path.resolve())
        assert snapshot.data is None
        assert snapshot.temp_path is not None
        assert snapshot.temp_path.is_file()
        assert snapshot.temp_path.name.startswith(_SNAP_PREFIX)
        assert snapshot.size == _LARGE_SIZE
        assert snapshot.digest == _sha256_bytes(payload)
        assert snapshot.read_bytes() == payload
        assert scope.temp_snapshot_bytes == _LARGE_SIZE
        assert scope.snapshot_memory_bytes == 0
        captured = snapshot.temp_path
    assert not captured.exists()
    assert _existing_snaps() <= before


def test_hash_and_parse_use_same_captured_bytes(tmp_path: Path) -> None:
    json_path = tmp_path / "meta.json"
    json_bytes = _json_payload(_LARGE_SIZE, "original-json")
    json_path.write_bytes(json_bytes)
    parquet_path = tmp_path / "table.parquet"
    frame = pd.DataFrame({"run_id": ["selected", "selected"], "value": [1, 2]})
    frame.to_parquet(parquet_path, index=False)
    parquet_bytes = parquet_path.read_bytes()

    with authoritative_validation_scope() as scope:
        parsed = operation_cached_json_mapping(json_path)
        json_snap = scope.snapshot_for(json_path.resolve())
        assert json_snap is not None
        assert json_snap.temp_path is not None
        assert parsed == json.loads(json_bytes.decode("utf-8"))
        assert json_snap.digest == _sha256_bytes(json_bytes)
        assert json_snap.read_bytes() == json_bytes
        assert scope.digest_file(json_path.resolve()) == json_snap.digest

        loaded = scoped_read_parquet(
            parquet_path, lambda: pd.read_parquet(parquet_path)
        )
        parquet_snap = scope.snapshot_for(parquet_path.resolve())
        assert parquet_snap is not None
        pd.testing.assert_frame_equal(loaded, frame)
        assert parquet_snap.digest == _sha256_bytes(parquet_bytes)
        source = parquet_snap.parquet_source()
        if isinstance(source, io.BytesIO):
            reread = pd.read_parquet(source)
        else:
            reread = pd.read_parquet(source)
        pd.testing.assert_frame_equal(reread, frame)


def test_real_large_parquet_snapshot_parses_captured_bytes(tmp_path: Path) -> None:
    path = tmp_path / "large_table.parquet"
    rows = 80_000
    frame = pd.DataFrame(
        {
            "run_id": ["selected"] * rows,
            "payload": [os.urandom(1024) for _ in range(rows)],
        }
    )
    frame.to_parquet(path, index=False, compression=None)
    payload = path.read_bytes()
    assert len(payload) > SNAPSHOT_MEMORY_LIMIT_BYTES

    with authoritative_validation_scope() as scope:
        loaded = scoped_read_parquet(path, lambda: pd.read_parquet(path))
        snapshot = scope.snapshot_for(path.resolve())
        assert snapshot is not None
        assert snapshot.temp_path is not None
        assert snapshot.data is None
        assert snapshot.digest == _sha256_bytes(payload)
        assert snapshot.read_bytes() == payload
        assert list(loaded["run_id"].unique()) == ["selected"]
        assert loaded["payload"].iloc[0] == frame["payload"].iloc[0]
        assert loaded["payload"].iloc[-1] == frame["payload"].iloc[-1]
        path.write_bytes(b"replaced-after-snapshot")
        reread = scoped_read_parquet(path, lambda: pd.read_parquet(path))
        pd.testing.assert_frame_equal(reread, loaded)
        assert scope.digest_file(path.resolve()) == snapshot.digest


def test_replacement_after_snapshot_does_not_change_consumed_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "consumed.json"
    original = _json_payload(_LARGE_SIZE, "captured")
    replacement = _json_payload(_LARGE_SIZE, "replaced")
    assert original != replacement
    path.write_bytes(original)

    with authoritative_validation_scope() as scope:
        first = operation_cached_json_mapping(path)
        snapshot = scope.snapshot_for(path.resolve())
        assert snapshot is not None
        path.write_bytes(replacement)
        second = operation_cached_json_mapping(path)
        assert first == {"marker": "captured", "pad": first["pad"]}
        assert second == first
        assert snapshot.read_bytes() == original
        assert snapshot.digest == _sha256_bytes(original)
        assert scope.digest_file(path.resolve()) == snapshot.digest
        assert path.read_bytes() == replacement


def test_cleanup_on_success_and_exception(tmp_path: Path) -> None:
    path = tmp_path / "cleanup.bin"
    _write_sized(path, _LARGE_SIZE, b"C")
    before = _existing_snaps()
    captured: Path | None = None
    with authoritative_validation_scope() as scope:
        snapshot = scope.consume_snapshot(path.resolve())
        captured = snapshot.temp_path
        assert captured is not None and captured.is_file()
    assert captured is not None
    assert not captured.exists()
    assert current_authoritative_scope() is None

    leaked: Path | None = None
    with pytest.raises(RuntimeError, match="boom"), authoritative_validation_scope() as scope:
        snapshot = scope.consume_snapshot(path.resolve())
        leaked = snapshot.temp_path
        assert leaked is not None and leaked.is_file()
        raise RuntimeError("boom")
    assert leaked is not None
    assert not leaked.exists()
    assert current_authoritative_scope() is None
    assert _existing_snaps() <= before


def test_temporary_file_creation_failure_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "create_fail.bin"
    _write_sized(path, 32, b"D")
    before = _existing_snaps()
    with patch(
        "project.operation_validation.SNAPSHOT_MEMORY_LIMIT_BYTES",
        8,
    ), patch(
        "project.operation_validation.tempfile.mkstemp",
        side_effect=OSError("temp creation failed"),
    ), authoritative_validation_scope() as scope, pytest.raises(
        SourceConsistencyError, match="Cannot create temporary snapshot"
    ):
        scope.consume_snapshot(path.resolve())
    assert current_authoritative_scope() is None
    assert _existing_snaps() <= before


def test_temporary_file_write_failure_cleans_partial_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "write_fail.bin"
    _write_sized(path, 64, b"E")
    before = _existing_snaps()
    created: list[Path] = []
    real_mkstemp = tempfile.mkstemp

    def tracking_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        fd, name = real_mkstemp(*args, **kwargs)
        created.append(Path(name))
        return fd, name

    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        mode = args[0] if args else kwargs.get("mode", "r")
        if self.name.startswith(_SNAP_PREFIX) and "w" in str(mode):
            raise OSError("temp write failed")
        return real_open(self, *args, **kwargs)

    with (
        patch(
            "project.operation_validation.SNAPSHOT_MEMORY_LIMIT_BYTES",
            8,
        ),
        patch(
            "project.operation_validation.tempfile.mkstemp",
            side_effect=tracking_mkstemp,
        ),
        patch.object(Path, "open", failing_open),
        authoritative_validation_scope() as scope,
        pytest.raises(SourceConsistencyError, match="Cannot capture"),
    ):
        scope.consume_snapshot(path.resolve())
    assert created
    assert all(not item.exists() for item in created)
    assert _existing_snaps() <= before
    assert current_authoritative_scope() is None


def test_operations_do_not_reuse_another_temporary_snapshot(tmp_path: Path) -> None:
    first_path = tmp_path / "first.bin"
    second_path = tmp_path / "second.bin"
    first_payload = _write_sized(first_path, _LARGE_SIZE, b"F")
    second_payload = _write_sized(second_path, _LARGE_SIZE, b"G")
    before = _existing_snaps()

    with authoritative_validation_scope() as first_scope:
        first = first_scope.consume_snapshot(first_path.resolve())
        first_temp = first.temp_path
        assert first_temp is not None
        first_bytes = first.read_bytes()
        with authoritative_validation_scope(fresh=True) as second_scope:
            assert second_scope is not first_scope
            second = second_scope.consume_snapshot(second_path.resolve())
            assert second.temp_path is not None
            assert second.temp_path != first_temp
            assert first_temp.is_file()
            assert second.read_bytes() == second_payload
            assert first.read_bytes() == first_payload
            assert second.digest == _sha256_bytes(second_payload)
            second_temp = second.temp_path
        assert second_temp is not None
        assert not second_temp.exists()
        assert first_temp.is_file()
        assert first.read_bytes() == first_bytes
        reused = first_scope.consume_snapshot(first_path.resolve())
        assert reused is first
        assert reused.temp_path == first_temp
    assert first_temp is not None
    assert not first_temp.exists()
    assert _existing_snaps() <= before


def test_same_scope_reuses_own_snapshot_only(tmp_path: Path) -> None:
    path = tmp_path / "reuse.bin"
    payload = _write_sized(path, _LARGE_SIZE, b"H")
    with authoritative_validation_scope() as scope:
        first = scope.consume_snapshot(path.resolve())
        path.write_bytes(_write_sized(path, _LARGE_SIZE, b"Z"))
        second = scope.consume_snapshot(path.resolve())
        assert second is first
        assert second.read_bytes() == payload
        assert isinstance(scope, AuthoritativeEvidenceScope)
        assert scope.snapshot_for(path.resolve()) is first
