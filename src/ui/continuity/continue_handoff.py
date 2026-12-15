"""Session-only Continue handoff helpers for Product Quality Sprint 4 Increment A.

Continue is navigation and shared discovery-root transfer only. These helpers
never invoke scientific runners, never select run-id hints, and never acquire
S10 drafts or WriterLocks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

# Source subsystem → destination open_* target id used by MainWindow wiring.
CONTINUE_TRANSITIONS: Mapping[str, str] = {
    "s4": "s5",
    "s5": "s6",
    "s6": "s7",
    "s7": "s8",
    "s8": "s9",
    "s9": "s10",
}

CONTINUE_BUTTON_LABELS: Mapping[str, str] = {
    "s4": "Continue to Video Features",
    "s5": "Continue to Combined Features",
    "s6": "Continue to Behavioral Inference",
    "s7": "Continue to Behavioral Arbitration",
    "s8": "Continue to Results Packaging",
    "s9": "Continue to Behavioral Review",
}


def session_root_for_continue(session_root: object) -> Path | None:
    """Return a usable session/discovery root, or ``None`` when unbound."""

    if isinstance(session_root, Path):
        return session_root
    if isinstance(session_root, str) and session_root.strip():
        return Path(session_root)
    return None


def continue_enabled(*, session_root: object, page_busy: bool) -> bool:
    """Enable Continue only when a session is bound and the source page is idle.

    Completed upstream scientific output is intentionally not required. Missing
    destination prerequisites are handled by ordinary destination discovery UI.
    """

    return session_root_for_continue(session_root) is not None and not page_busy
