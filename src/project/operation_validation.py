"""Operation-scoped reuse for scientifically identical validation requests.

Discovery operations may reuse successful results for the duration of one
listing/validation walk. Authoritative scientific boundaries collect fresh
evidence and may reuse identical successful evidence only inside that same
boundary. This is not a process-local, TTL, or persistent eligibility cache.
Successful results only are retained; failures are recomputed. Cached
DataFrames and mappings are protected against consumer mutation.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from project.validation_memo import artifact_fingerprint

T = TypeVar("T")

_MISSING = object()
# Bounded JSON/parquet/sync artifacts stay in memory. Larger consumed files use
# a private temporary snapshot created while hashing, never a second path open
# as proof of previously consumed bytes.
SNAPSHOT_MEMORY_LIMIT_BYTES = 64 * 1024 * 1024
_current_scope: ContextVar[OperationValidationScope | None] = ContextVar(
    "operation_validation_scope",
    default=None,
)


@dataclass
class ConsumedArtifactSnapshot:
    """Immutable bytes captured for one authoritative consume/hash pair."""

    path: Path
    digest: str
    size: int
    data: bytes | None
    temp_path: Path | None

    def read_bytes(self) -> bytes:
        if self.data is not None:
            return self.data
        if self.temp_path is None:
            raise SourceConsistencyError(
                f"Consumed snapshot is missing bytes for {self.path}"
            )
        return self.temp_path.read_bytes()

    def parquet_source(self) -> io.BytesIO | Path:
        if self.data is not None:
            return io.BytesIO(self.data)
        if self.temp_path is None:
            raise SourceConsistencyError(
                f"Consumed snapshot is missing parquet bytes for {self.path}"
            )
        return self.temp_path

    def numpy_source(self) -> io.BytesIO | Path:
        return self.parquet_source()

    def cleanup(self) -> None:
        if self.temp_path is not None:
            with suppress(OSError):
                self.temp_path.unlink(missing_ok=True)
            self.temp_path = None
        self.data = None


class SourceConsistencyError(ValueError):
    """Raised when artifact identity changes during one validation operation."""


class OperationValidationScope:
    """In-memory reuse table for one discovery or validation operation."""

    def __init__(self) -> None:
        self._results: dict[tuple[Any, ...], Any] = {}
        self._json: dict[tuple[Any, ...], Any] = {}
        self._parquet: dict[tuple[Any, ...], Any] = {}

    def get(self, kind: str, key: tuple[Any, ...]) -> Any:
        return self._results.get((kind, key), _MISSING)

    def put_success(self, kind: str, key: tuple[Any, ...], value: Any) -> None:
        self._results[(kind, key)] = protect_reuse_value(value)

    def get_json(self, key: tuple[Any, ...]) -> Any:
        return self._json.get(key, _MISSING)

    def put_json(self, key: tuple[Any, ...], value: Any) -> None:
        self._json[key] = None if value is None else dict(value)

    def get_parquet(self, key: tuple[Any, ...]) -> Any:
        return self._parquet.get(key, _MISSING)

    def put_parquet(self, key: tuple[Any, ...], value: Any) -> None:
        self._parquet[key] = protect_reuse_value(value)

    def clear(self) -> None:
        self._results.clear()
        self._json.clear()
        self._parquet.clear()

    def stats(self) -> tuple[int, int]:
        return len(self._results), len(self._json)


class AuthoritativeEvidenceScope(OperationValidationScope):
    """Fresh evidence collected for one independent authoritative boundary."""

    def __init__(self) -> None:
        super().__init__()
        self._digests: dict[str, tuple[int, int, str]] = {}
        self._snapshots: dict[str, ConsumedArtifactSnapshot] = {}
        self.bytes_hashed = 0
        self.digest_calls = 0
        self.digest_reuses = 0
        self.parquet_reads = 0
        self.parquet_reuses = 0
        self.snapshot_memory_bytes = 0
        self.temp_snapshot_bytes = 0

    def digest_file(self, resolved: Path) -> str:
        """Hash current bytes once per path in this scope, then reuse.

        When an immutable consumed snapshot already exists, its digest is the
        authoritative identity. Reopening the original path is not treated as
        proof of previously consumed bytes.
        """

        self.digest_calls += 1
        key = str(resolved)
        snapshot = self._snapshots.get(key)
        if snapshot is not None:
            self.digest_reuses += 1
            return snapshot.digest

        try:
            before = resolved.stat()
        except OSError as exc:
            raise SourceConsistencyError(
                f"Cannot stat artifact for authoritative digest: {resolved}: {exc}"
            ) from exc
        size_before = int(before.st_size)
        mtime_before = _mtime_ns(before)
        stored = self._digests.get(key)
        if stored is not None:
            size, mtime_ns, digest = stored
            if size == size_before and mtime_ns == mtime_before:
                self.digest_reuses += 1
                return digest
            live = _hash_file(resolved)
            self.bytes_hashed += size_before
            after = _stat_or_raise(resolved)
            if int(after.st_size) != size_before or _mtime_ns(after) != mtime_before:
                raise SourceConsistencyError(
                    "Artifact changed while recomputing an authoritative digest: "
                    f"{resolved}"
                )
            if live != digest:
                raise SourceConsistencyError(
                    "Artifact content changed during authoritative validation: "
                    f"{resolved}"
                )
            self._digests[key] = (size_before, mtime_before, live)
            return live

        digest = _hash_file(resolved)
        self.bytes_hashed += size_before
        after = _stat_or_raise(resolved)
        if int(after.st_size) != size_before or _mtime_ns(after) != mtime_before:
            raise SourceConsistencyError(
                f"Artifact changed while hashing during authoritative validation: {resolved}"
            )
        self._digests[key] = (size_before, mtime_before, digest)
        return digest

    def consume_snapshot(self, resolved: Path) -> ConsumedArtifactSnapshot:
        """Capture the exact bytes that will be parsed and hashed together."""

        key = str(resolved)
        existing = self._snapshots.get(key)
        if existing is not None:
            return existing

        snapshot = _capture_snapshot(resolved)
        stored = self._digests.get(key)
        if stored is not None and stored[2] != snapshot.digest:
            snapshot.cleanup()
            raise SourceConsistencyError(
                "Consumed artifact bytes do not match the digest recorded in "
                f"this authoritative scope: {resolved}"
            )
        try:
            stat = resolved.stat()
            mtime_ns = _mtime_ns(stat)
        except OSError:
            mtime_ns = 0
        self.bytes_hashed += snapshot.size
        self._digests[key] = (snapshot.size, mtime_ns, snapshot.digest)
        self._snapshots[key] = snapshot
        if snapshot.temp_path is not None:
            self.temp_snapshot_bytes += snapshot.size
        else:
            self.snapshot_memory_bytes += snapshot.size
        return snapshot

    def snapshot_for(self, resolved: Path) -> ConsumedArtifactSnapshot | None:
        return self._snapshots.get(str(resolved))

    def recorded_digest(self, resolved: Path) -> str | None:
        stored = self._digests.get(str(resolved))
        if stored is None:
            return None
        return stored[2]

    def clear(self) -> None:
        super().clear()
        for snapshot in self._snapshots.values():
            snapshot.cleanup()
        self._snapshots.clear()
        self._digests.clear()
        self.snapshot_memory_bytes = 0
        self.temp_snapshot_bytes = 0


def current_operation_scope() -> OperationValidationScope | None:
    return _current_scope.get()


def current_reuse_scope() -> OperationValidationScope | None:
    """Return the active discovery or authoritative reuse table."""

    from project.validation_policy import (
        authoritative_validation_active,
        current_authoritative_scope,
    )

    if authoritative_validation_active():
        scope = current_authoritative_scope()
        if isinstance(scope, OperationValidationScope):
            return scope
        return None
    return current_operation_scope()


@contextmanager
def operation_validation_scope() -> Iterator[OperationValidationScope]:
    """Activate a nested-safe operation scope and discard it on exit."""

    existing = _current_scope.get()
    if existing is not None:
        yield existing
        return

    scope = OperationValidationScope()
    token = _current_scope.set(scope)
    try:
        yield scope
    finally:
        scope.clear()
        _current_scope.reset(token)


def protect_reuse_value(value: Any) -> Any:
    """Return a mutation-safe snapshot of a cached validation result."""

    try:
        import pandas as pd  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover - pandas is a project dependency
        pd = None

    if pd is not None and isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if isinstance(value, Mapping) and not isinstance(value, (str, bytes)):
        return {key: protect_reuse_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [protect_reuse_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(protect_reuse_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            field.name: protect_reuse_value(getattr(value, field.name))
            for field in fields(value)
        }
        try:
            return replace(value, **updates)
        except (TypeError, ValueError):
            return copy.deepcopy(value)
    return value


def reuse_identical(
    *,
    kind: str,
    key: tuple[Any, ...],
    compute: Callable[[], T],
) -> T:
    """Reuse a successful identical result inside the active reuse scope."""

    scope = current_reuse_scope()
    if scope is None:
        return compute()
    cached = scope.get(kind, key)
    if cached is not _MISSING:
        return protect_reuse_value(cached)  # type: ignore[no-any-return]
    value = compute()
    scope.put_success(kind, key, value)
    return value


def operation_reuse(
    *,
    kind: str,
    key: tuple[Any, ...],
    compute: Callable[[], T],
) -> T:
    """Reuse a successful result for an identical request inside one operation."""

    from project.validation_policy import authoritative_validation_active

    if authoritative_validation_active():
        return reuse_identical(
            kind=kind,
            key=authoritative_reuse_key(key),
            compute=compute,
        )
    scope = current_operation_scope()
    if scope is None:
        return compute()
    cached = scope.get(kind, key)
    if cached is not _MISSING:
        return protect_reuse_value(cached)  # type: ignore[no-any-return]
    value = compute()
    scope.put_success(kind, key, value)
    return value


def scoped_validation(
    *,
    kind: str,
    key: tuple[Any, ...],
    compute: Callable[[], T],
) -> T:
    """Reuse identical ancestor validation inside discovery or authoritative scopes.

    This does not write the process-local memo. Discovery without an operation
    scope still recomputes.
    """

    return operation_reuse(kind=kind, key=key, compute=compute)


def authoritative_reuse_key(fingerprint: tuple[Any, ...]) -> tuple[Any, ...]:
    """Extend a fingerprint with current-scope content digests where possible."""

    from project.file_digest import sha256_file
    from project.validation_policy import authoritative_validation_active

    if not authoritative_validation_active():
        return fingerprint
    extra: list[Any] = []
    for item in _walk_fingerprint(fingerprint):
        if not isinstance(item, str):
            continue
        path = Path(item)
        if path.is_file():
            extra.append(sha256_file(path))
    if not extra:
        return fingerprint
    return (*fingerprint, *extra)


def operation_cached_json_mapping(path: Path) -> dict[str, Any] | None:
    """Load a JSON object, reusing the parse inside the active operation."""

    from project.validation_policy import authoritative_validation_active

    resolved = Path(path)
    authoritative = authoritative_validation_active()
    scope = current_reuse_scope()
    if authoritative:
        resolved = resolved.expanduser().resolve(strict=False)
        if not resolved.is_file() and not _authoritative_snapshot_exists(resolved):
            return None
        snapshot = _consume_authoritative_snapshot(resolved)
        digest = snapshot.digest
        cache_key = (str(resolved), digest)
        if scope is not None:
            cached = scope.get_json(cache_key)
            if cached is not _MISSING:
                return None if cached is None else dict(cached)
        payload = _read_json_mapping_bytes(snapshot.read_bytes())
        if scope is not None:
            scope.put_json(cache_key, None if payload is None else dict(payload))
        return payload

    fingerprint = artifact_fingerprint(resolved)
    if scope is not None:
        cached = scope.get_json(fingerprint)
        if cached is not _MISSING:
            return None if cached is None else dict(cached)

    payload = _read_json_mapping(resolved)
    if scope is not None:
        scope.put_json(fingerprint, None if payload is None else dict(payload))
    return payload


def load_json_object_cached(path: Path) -> dict[str, Any] | None:
    """Return a JSON object using scoped reuse, or None when unreadable."""

    return operation_cached_json_mapping(path)


def scoped_read_parquet(
    path: Path | str,
    reader: Callable[[], T],
) -> T:
    """Read a parquet table, reusing a protected copy inside the active scope."""

    from project.file_digest import sha256_file

    resolved = Path(path).expanduser().resolve(strict=False)
    scope = current_reuse_scope()
    if scope is None:
        return reader()

    from project.validation_policy import authoritative_validation_active

    if authoritative_validation_active() and isinstance(
        scope, AuthoritativeEvidenceScope
    ):
        snapshot = scope.consume_snapshot(resolved)
        digest = snapshot.digest
        cache_key = (str(resolved), digest)
        cached = scope.get_parquet(cache_key)
        if cached is not _MISSING:
            scope.parquet_reuses += 1
            return protect_reuse_value(cached)  # type: ignore[no-any-return]
        scope.parquet_reads += 1
        value = _read_parquet_snapshot(snapshot)
        scope.put_parquet(cache_key, value)
        return protect_reuse_value(value)  # type: ignore[no-any-return]

    digest = sha256_file(resolved)
    cache_key = (str(resolved), digest)
    cached = scope.get_parquet(cache_key)
    if cached is not _MISSING:
        return protect_reuse_value(cached)  # type: ignore[no-any-return]

    value = reader()
    scope.put_parquet(cache_key, value)
    return protect_reuse_value(value)  # type: ignore[no-any-return]


def assert_artifact_matches_digest(path: Path | str, expected_digest: str) -> None:
    """Fail closed when a later read disagrees with evidence from this scope."""

    from project.validation_policy import (
        authoritative_validation_active,
        current_authoritative_scope,
    )

    if not authoritative_validation_active():
        return
    resolved = Path(path).expanduser().resolve(strict=False)
    scope = current_authoritative_scope()
    if not isinstance(scope, AuthoritativeEvidenceScope):
        return
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise SourceConsistencyError(
            f"Validated artifact disappeared during authoritative validation: {resolved}"
        ) from exc
    snapshot = scope.snapshot_for(resolved)
    if snapshot is not None:
        if snapshot.digest != expected_digest:
            raise SourceConsistencyError(
                "Validated evidence and consumed artifact bytes refer to different "
                f"source versions: {resolved}"
            )
        return
    stored = scope._digests.get(str(resolved))
    if stored is None:
        return
    size, mtime_ns, digest = stored
    if digest != expected_digest:
        raise SourceConsistencyError(
            f"Authoritative digest evidence disagrees for {resolved}"
        )
    if int(stat.st_size) != size or _mtime_ns(stat) != mtime_ns:
        live = scope.digest_file(resolved)
        if live != expected_digest:
            raise SourceConsistencyError(
                "Validated evidence and consumed artifact bytes refer to different "
                f"source versions: {resolved}"
            )


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return dict(payload)


def _read_json_mapping_bytes(data: bytes) -> dict[str, Any] | None:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return dict(payload)


def _consume_authoritative_snapshot(path: Path) -> ConsumedArtifactSnapshot:
    from project.validation_policy import current_authoritative_scope

    scope = current_authoritative_scope()
    if not isinstance(scope, AuthoritativeEvidenceScope):
        raise SourceConsistencyError(
            f"Authoritative snapshot requested without an evidence scope: {path}"
        )
    return scope.consume_snapshot(path)


def _authoritative_snapshot_exists(path: Path) -> bool:
    from project.validation_policy import current_authoritative_scope

    scope = current_authoritative_scope()
    if not isinstance(scope, AuthoritativeEvidenceScope):
        return False
    return scope.snapshot_for(path) is not None


def _read_parquet_snapshot(snapshot: ConsumedArtifactSnapshot) -> Any:
    import pandas as pd

    return pd.read_parquet(snapshot.parquet_source())


def _capture_snapshot(path: Path) -> ConsumedArtifactSnapshot:
    try:
        size_hint = int(path.stat().st_size)
    except OSError as exc:
        raise SourceConsistencyError(
            f"Cannot stat artifact for authoritative snapshot: {path}: {exc}"
        ) from exc

    digest = hashlib.sha256()
    if size_hint <= SNAPSHOT_MEMORY_LIMIT_BYTES:
        try:
            with path.open("rb") as stream:
                data = stream.read()
        except OSError as exc:
            raise SourceConsistencyError(
                f"Cannot read artifact for authoritative snapshot: {path}: {exc}"
            ) from exc
        digest.update(data)
        return ConsumedArtifactSnapshot(
            path=path,
            digest=digest.hexdigest(),
            size=len(data),
            data=data,
            temp_path=None,
        )

    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix="bsuite-auth-snap-",
            suffix=path.suffix,
        )
    except OSError as exc:
        raise SourceConsistencyError(
            f"Cannot create temporary snapshot for {path}: {exc}"
        ) from exc
    os.close(fd)
    temp_path = Path(temporary_name)
    written = 0
    try:
        with path.open("rb") as src, temp_path.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                dst.write(chunk)
                written += len(chunk)
    except OSError as exc:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)
        raise SourceConsistencyError(
            f"Cannot capture authoritative snapshot: {path}: {exc}"
        ) from exc
    return ConsumedArtifactSnapshot(
        path=path,
        digest=digest.hexdigest(),
        size=written,
        data=None,
        temp_path=temp_path,
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _mtime_ns(stat: Any) -> int:
    return int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)))


def _stat_or_raise(path: Path) -> Any:
    try:
        return path.stat()
    except OSError as exc:
        raise SourceConsistencyError(
            f"Artifact disappeared after hashing during authoritative validation: {path}"
        ) from exc


def _walk_fingerprint(value: Any) -> Iterator[Any]:
    if isinstance(value, tuple):
        for item in value:
            yield from _walk_fingerprint(item)
        return
    yield value
