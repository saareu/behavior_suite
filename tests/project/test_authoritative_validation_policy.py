"""Scoped authoritative validation must bypass caches without clearing them."""

from __future__ import annotations

from pathlib import Path

import pytest

from project.file_digest import clear_digest_cache, digest_cache_stats, sha256_file
from project.operation_validation import (
    current_operation_scope,
    operation_cached_json_mapping,
    operation_reuse,
    operation_validation_scope,
)
from project.validation_memo import (
    clear_validation_memo,
    memoized_validation,
    validation_memo_stats,
)
from project.validation_policy import (
    authoritative_validation_active,
    authoritative_validation_scope,
    current_authoritative_scope,
)


def test_authoritative_scope_is_inactive_by_default() -> None:
    assert authoritative_validation_active() is False
    with authoritative_validation_scope():
        assert authoritative_validation_active() is True
        with authoritative_validation_scope():
            assert authoritative_validation_active() is True
        assert authoritative_validation_active() is True
    assert authoritative_validation_active() is False


def test_authoritative_scope_bypasses_memo_without_clearing_it() -> None:
    clear_validation_memo()
    calls = {"n": 0}

    def compute() -> str:
        calls["n"] += 1
        return f"v{calls['n']}"

    first = memoized_validation(kind="demo", fingerprint=("a",), compute=compute)
    second = memoized_validation(kind="demo", fingerprint=("a",), compute=compute)
    assert first == second == "v1"
    assert calls["n"] == 1
    before, _ = validation_memo_stats()
    assert before >= 1

    with authoritative_validation_scope():
        third = memoized_validation(kind="demo", fingerprint=("a",), compute=compute)
        reused = memoized_validation(kind="demo", fingerprint=("a",), compute=compute)
    assert third == reused == "v2"
    assert calls["n"] == 2
    after, _ = validation_memo_stats()
    assert after >= 1
    fourth = memoized_validation(kind="demo", fingerprint=("a",), compute=compute)
    assert fourth == "v2"
    assert calls["n"] == 2


def test_authoritative_digest_recomputes_same_size_mtime(tmp_path: Path) -> None:
    clear_digest_cache()
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"abcd")
    first = sha256_file(path)
    stat = path.stat()
    path.write_bytes(b"abce")
    path.touch()
    import os

    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    cached = sha256_file(path)
    assert cached == first
    with authoritative_validation_scope():
        live = sha256_file(path)
        reused = sha256_file(path)
    assert live != first
    assert reused == live
    entries, _ = digest_cache_stats()
    assert entries >= 1
    assert sha256_file(path) == live


def test_authoritative_scope_bypasses_operation_reuse_and_json(
    tmp_path: Path,
) -> None:
    payload_path = tmp_path / "meta.json"
    payload_path.write_text('{"value": 1}', encoding="utf-8")
    calls = {"n": 0}

    def compute() -> int:
        calls["n"] += 1
        return calls["n"]

    with operation_validation_scope():
        assert operation_reuse(kind="k", key=("x",), compute=compute) == 1
        assert operation_reuse(kind="k", key=("x",), compute=compute) == 1
        first_json = operation_cached_json_mapping(payload_path)
        assert first_json == {"value": 1}
        stat = payload_path.stat()
        payload_path.write_text('{"value": 2}', encoding="utf-8")
        import os

        os.utime(payload_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        cached_json = operation_cached_json_mapping(payload_path)
        assert cached_json == {"value": 1}
        with authoritative_validation_scope():
            assert operation_reuse(kind="k", key=("x",), compute=compute) == 2
            assert operation_reuse(kind="k", key=("x",), compute=compute) == 2
            live_json = operation_cached_json_mapping(payload_path)
            assert live_json == {"value": 2}
            reused_json = operation_cached_json_mapping(payload_path)
            assert reused_json == {"value": 2}
        # Discovery operation cache remains intact for the concurrent listing path.
        assert operation_reuse(kind="k", key=("x",), compute=compute) == 1
        assert current_operation_scope() is not None


def test_nested_fresh_scope_does_not_share_evidence() -> None:
    calls = {"n": 0}

    def compute() -> int:
        calls["n"] += 1
        return calls["n"]

    with authoritative_validation_scope() as outer:
        assert memoized_validation(kind="demo", fingerprint=("n",), compute=compute) == 1
        assert current_authoritative_scope() is outer
        with authoritative_validation_scope(fresh=True) as inner:
            assert inner is not outer
            assert (
                memoized_validation(kind="demo", fingerprint=("n",), compute=compute)
                == 2
            )
        assert current_authoritative_scope() is outer
        assert memoized_validation(kind="demo", fingerprint=("n",), compute=compute) == 1
    assert calls["n"] == 2
    assert current_authoritative_scope() is None


def test_authoritative_scope_clears_on_exception() -> None:
    with pytest.raises(RuntimeError, match="boom"), authoritative_validation_scope():
        memoized_validation(
            kind="demo",
            fingerprint=("exc",),
            compute=lambda: "ok",
        )
        raise RuntimeError("boom")
    assert authoritative_validation_active() is False
    assert current_authoritative_scope() is None
