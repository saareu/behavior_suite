"""Scoped validation policy for discovery reuse versus scientific authority.

Discovery and selected-source checks may reuse process-local memos, digest
caches, and operation-local snapshots. Scientific execution and publication
must establish current eligibility independently of those historical successes.

Each independent authoritative boundary starts a fresh evidence scope.
Nested validators share that scope. An explicit fresh nested boundary
creates an independent evidence scope even when another authoritative call
is already active. Temporary evidence is discarded on completion or
exception. Shared process-local caches are never cleared.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_authoritative: ContextVar[bool] = ContextVar(
    "authoritative_scientific_validation",
    default=False,
)
_authoritative_scope: ContextVar[Any] = ContextVar(
    "authoritative_evidence_scope",
    default=None,
)


def authoritative_validation_active() -> bool:
    """Return True when the current operation requires authoritative validation."""

    return bool(_authoritative.get())


def current_authoritative_scope() -> Any:
    """Return the active authoritative evidence scope, if any."""

    return _authoritative_scope.get()


@contextmanager
def authoritative_validation_scope(*, fresh: bool = False) -> Iterator[Any]:
    """Activate an authoritative scientific boundary.

    Nested calls share the current evidence scope unless ``fresh=True``.
    A fresh nested boundary collects independent evidence and restores the
    outer scope afterwards. Historical process-local cache hits are never
    trusted inside any authoritative boundary.
    """

    from project.operation_validation import AuthoritativeEvidenceScope

    current = _authoritative_scope.get()
    if current is not None and not fresh:
        token_flag = _authoritative.set(True)
        try:
            yield current
        finally:
            _authoritative.reset(token_flag)
        return

    scope = AuthoritativeEvidenceScope()
    token_scope = _authoritative_scope.set(scope)
    token_flag = _authoritative.set(True)
    try:
        yield scope
    finally:
        scope.clear()
        _authoritative_scope.reset(token_scope)
        _authoritative.reset(token_flag)
