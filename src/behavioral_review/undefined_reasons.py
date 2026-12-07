"""Reason-aware helpers for reviewed ``undefined`` classifications.

Automated S8 semantics for ``unresolved_invalid_evidence`` remain unchanged.
Reviewed bulk scientific removal uses ``manually_removed`` and must not be
treated as weak automated evidence. Ordinary S10 ``set_exclusive_label`` to
``undefined`` continues to stamp historical ``manual_review`` when empty.
"""

from __future__ import annotations

from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from behavioral_review.contracts import (
    EVIDENCE_MANUAL_REMOVAL,
    EVIDENCE_MISSING,
    EVIDENCE_UNOBSERVED,
    LABEL_UNDEFINED_VALUE,
    UNDEFINED_REASON_MANUALLY_REMOVED,
    UNDEFINED_REASON_ORDINARY_MANUAL,
    UNDEFINED_REASON_UNRESOLVED_INVALID,
)

REASON_CATEGORY_UNRESOLVED_INVALID = "unresolved_invalid_evidence"
REASON_CATEGORY_MANUALLY_REMOVED = "manually_removed"
REASON_CATEGORY_ORDINARY_MANUAL = "manual_review"
REASON_CATEGORY_OTHER = "other"
REASON_CATEGORY_EMPTY = "empty"


def normalize_undefined_reason(value: Any) -> str:
    """Return a stripped string reason; empty when missing/NaN."""

    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_manual_removal_reason(reason: Any) -> bool:
    return normalize_undefined_reason(reason) == UNDEFINED_REASON_MANUALLY_REMOVED


def is_automated_unresolved_reason(reason: Any) -> bool:
    return normalize_undefined_reason(reason) == UNDEFINED_REASON_UNRESOLVED_INVALID


def is_ordinary_manual_reason(reason: Any) -> bool:
    """Historical ordinary edit stamp; not reinterpreted as manually_removed."""

    return normalize_undefined_reason(reason) == UNDEFINED_REASON_ORDINARY_MANUAL


def classify_undefined_reason(reason: Any) -> str:
    """Bucket a reason for QC/reporting without rewriting historical values."""

    text = normalize_undefined_reason(reason)
    if not text:
        return REASON_CATEGORY_EMPTY
    if text == UNDEFINED_REASON_UNRESOLVED_INVALID:
        return REASON_CATEGORY_UNRESOLVED_INVALID
    if text == UNDEFINED_REASON_MANUALLY_REMOVED:
        return REASON_CATEGORY_MANUALLY_REMOVED
    if text == UNDEFINED_REASON_ORDINARY_MANUAL:
        return REASON_CATEGORY_ORDINARY_MANUAL
    return REASON_CATEGORY_OTHER


def exclusive_evidence_state_for_undefined(undefined_reason: Any) -> str:
    """Map undefined + reason to display evidence state.

    ``manually_removed`` is researcher removal, not unobserved automation.
    Historical ``manual_review`` and automated unresolved keep prior mapping.
    """

    text = normalize_undefined_reason(undefined_reason)
    if text == UNDEFINED_REASON_MANUALLY_REMOVED:
        return EVIDENCE_MANUAL_REMOVAL
    if text:
        return EVIDENCE_UNOBSERVED
    return EVIDENCE_MISSING


def summarize_undefined_reason_coverage(states: pd.DataFrame | None) -> dict[str, Any]:
    """Reason-aware undefined coverage for reviewed/packaged state tables.

    Preserves total-label ``undefined_coverage`` separately from reason splits.
    Does not reinterpret unknown historical reasons as ``manually_removed``.
    """

    empty = {
        "undefined_coverage": {"n_rows": 0, "fraction": 0.0},
        "undefined_reason_coverage": {
            REASON_CATEGORY_UNRESOLVED_INVALID: 0,
            REASON_CATEGORY_MANUALLY_REMOVED: 0,
            REASON_CATEGORY_ORDINARY_MANUAL: 0,
            REASON_CATEGORY_OTHER: 0,
            REASON_CATEGORY_EMPTY: 0,
        },
        "n_manually_removed_samples": 0,
        "n_unresolved_invalid_undefined_samples": 0,
        "n_ordinary_manual_undefined_samples": 0,
    }
    if states is None or states.empty or "behavior_label" not in states.columns:
        return empty

    labels = states["behavior_label"].astype(str)
    undefined_mask = labels.eq(LABEL_UNDEFINED_VALUE)
    n_rows = int(len(states))
    n_undefined = int(undefined_mask.sum())
    coverage = {
        "n_rows": n_undefined,
        "fraction": float(n_undefined / n_rows) if n_rows else 0.0,
    }
    reason_counts = {
        REASON_CATEGORY_UNRESOLVED_INVALID: 0,
        REASON_CATEGORY_MANUALLY_REMOVED: 0,
        REASON_CATEGORY_ORDINARY_MANUAL: 0,
        REASON_CATEGORY_OTHER: 0,
        REASON_CATEGORY_EMPTY: 0,
    }
    if "undefined_reason" in states.columns and n_undefined:
        reasons = states.loc[undefined_mask, "undefined_reason"]
        for value in reasons.tolist():
            reason_counts[classify_undefined_reason(value)] += 1
    elif n_undefined:
        reason_counts[REASON_CATEGORY_EMPTY] = n_undefined

    return {
        "undefined_coverage": coverage,
        "undefined_reason_coverage": reason_counts,
        "n_manually_removed_samples": int(
            reason_counts[REASON_CATEGORY_MANUALLY_REMOVED]
        ),
        "n_unresolved_invalid_undefined_samples": int(
            reason_counts[REASON_CATEGORY_UNRESOLVED_INVALID]
        ),
        "n_ordinary_manual_undefined_samples": int(
            reason_counts[REASON_CATEGORY_ORDINARY_MANUAL]
        ),
    }
