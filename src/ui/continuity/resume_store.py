"""QSettings persistence for Continuity resume context (Increment B).

Remember-only: never auto-applied at application launch (W4(c)).
"""

from __future__ import annotations

import json

from PySide6.QtCore import QSettings

from ui.continuity.resume_context import (
    CONTINUITY_RESUME_SCHEMA,
    SUPPORTED_CONTINUITY_SCHEMAS,
    ContinuityResumeContext,
)

_SETTINGS_ORG = "BehaviorSuite"
_SETTINGS_APP = "BehaviorSuite"
_CONTINUITY_KEY = "workspace/continuity_resume_v1"


class ContinuityResumeStore:
    """Load/save a single Continuity resume payload without science run ids."""

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings(_SETTINGS_ORG, _SETTINGS_APP)

    @property
    def settings_key(self) -> str:
        return _CONTINUITY_KEY

    def load(self) -> ContinuityResumeContext | None:
        """Return a validated Continuity payload, or ``None`` when missing/unsafe."""

        raw = self._settings.value(_CONTINUITY_KEY, "")
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        schema = payload.get("schema_version")
        if schema not in SUPPORTED_CONTINUITY_SCHEMAS:
            return None
        try:
            return ContinuityResumeContext.model_validate(payload)
        except Exception:
            return None

    def save(self, context: ContinuityResumeContext) -> None:
        if context.schema_version != CONTINUITY_RESUME_SCHEMA:
            raise ValueError(
                f"Refusing to persist unsupported Continuity schema "
                f"{context.schema_version!r}"
            )
        self._settings.setValue(
            _CONTINUITY_KEY,
            json.dumps(context.model_dump(mode="json")),
        )
        self._settings.sync()

    def clear(self) -> None:
        self._settings.remove(_CONTINUITY_KEY)
        self._settings.sync()
