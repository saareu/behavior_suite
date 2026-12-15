"""Minimal Continuity resume context (Product Quality Sprint 4 Increment B).

Separate from ``RecentTargetEntry``: remembers last bound subsystem and optional
S10 workspace layout only. Never stores scientific run-id hints, draft identity,
WriterLock, journal, gallery filters, or widget state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from workspace.models import RecentTargetEntry, normalize_path, utc_now_iso

CONTINUITY_RESUME_SCHEMA = "continuity_resume_v1"
SUPPORTED_CONTINUITY_SCHEMAS: frozenset[str] = frozenset({CONTINUITY_RESUME_SCHEMA})

ContinuitySubsystem = Literal[
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
]

SUPPORTED_SUBSYSTEMS: frozenset[str] = frozenset(
    {"s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10"}
)

S10_WORKSPACE_TIMELINE = "timeline"
S10_WORKSPACE_GALLERY = "gallery"
S10_WORKSPACE_BULK = "bulk_review"
S10_WORKSPACE_PUBLISH = "publish_export"

SUPPORTED_S10_WORKSPACES: frozenset[str] = frozenset(
    {
        S10_WORKSPACE_TIMELINE,
        S10_WORKSPACE_GALLERY,
        S10_WORKSPACE_BULK,
        S10_WORKSPACE_PUBLISH,
    }
)

SUBSYSTEM_DISPLAY_NAMES: dict[str, str] = {
    "s1": "Subsystem 1 — Preprocess",
    "s2": "Subsystem 2 — Pose Inference",
    "s3": "Subsystem 3 — Tracking Review",
    "s4": "Subsystem 4 — Pose Finalization",
    "s5": "Subsystem 5 — Video Features",
    "s6": "Subsystem 6 — Combined Features",
    "s7": "Subsystem 7 — Behavioral Inference",
    "s8": "Subsystem 8 — Behavioral Arbitration",
    "s9": "Subsystem 9 — Results Packaging",
    "s10": "Subsystem 10 — Behavioral Review",
}

S10_WORKSPACE_DISPLAY_NAMES: dict[str, str] = {
    S10_WORKSPACE_TIMELINE: "Detailed Timeline",
    S10_WORKSPACE_GALLERY: "Gallery",
    S10_WORKSPACE_BULK: "Bulk Review",
    S10_WORKSPACE_PUBLISH: "Publish / Export",
}


class ContinuityResumeContext(BaseModel):
    """Versioned Continuity payload persisted via QSettings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["continuity_resume_v1"] = CONTINUITY_RESUME_SCHEMA
    project_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    subsession_id: str | None = None
    analysis_target_id: str = Field(min_length=1)
    project_root: Path
    session_root: Path
    discovery_root: Path
    display_name: str = Field(min_length=1)
    catalog_path: Path | None = None
    last_subsystem: ContinuitySubsystem
    s10_workspace: str | None = None
    updated_utc: str = Field(default_factory=utc_now_iso)

    @field_validator(
        "project_root",
        "session_root",
        "discovery_root",
        "catalog_path",
        mode="before",
    )
    @classmethod
    def _coerce_paths(cls, value: Any) -> Path | None:
        if value is None or value == "":
            return None
        return normalize_path(value)

    @field_validator("last_subsystem", mode="before")
    @classmethod
    def _normalize_subsystem(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text not in SUPPORTED_SUBSYSTEMS:
            raise ValueError(f"Unsupported Continuity subsystem: {value!r}")
        return text

    @field_validator("s10_workspace", mode="before")
    @classmethod
    def _normalize_s10_workspace(cls, value: Any) -> str | None:
        if value is None or value == "":
            return None
        text = str(value).strip().lower()
        if text not in SUPPORTED_S10_WORKSPACES:
            raise ValueError(f"Unsupported S10 workspace: {value!r}")
        return text

    def to_recent_entry(self) -> RecentTargetEntry:
        """Project Continuity identity into a D0 ``RecentTargetEntry`` for restore."""

        return RecentTargetEntry(
            project_id=self.project_id,
            session_id=self.session_id,
            subsession_id=self.subsession_id,
            analysis_target_id=self.analysis_target_id,
            project_root=self.project_root,
            session_root=self.session_root,
            discovery_root=self.discovery_root,
            display_name=self.display_name,
            catalog_path=self.catalog_path,
        )

    def same_session_as(self, entry: RecentTargetEntry) -> bool:
        return (
            self.session_id == entry.session_id
            and self.session_root == entry.session_root
            and self.discovery_root == entry.discovery_root
            and self.analysis_target_id == entry.analysis_target_id
        )

    def compact_summary(self) -> str:
        """One-line operator summary for the session-selection bar."""

        destination = SUBSYSTEM_DISPLAY_NAMES.get(
            self.last_subsystem, self.last_subsystem
        )
        bits = [self.display_name, destination]
        if self.last_subsystem == "s10" and self.s10_workspace:
            bits.append(
                S10_WORKSPACE_DISPLAY_NAMES.get(
                    self.s10_workspace, self.s10_workspace
                )
            )
        bits.append(str(self.session_root))
        return " · ".join(bits)

    @classmethod
    def from_recent_entry(
        cls,
        entry: RecentTargetEntry,
        *,
        last_subsystem: str,
        s10_workspace: str | None = None,
        previous: ContinuityResumeContext | None = None,
    ) -> ContinuityResumeContext:
        """Build a Continuity record from a successfully bound recent entry."""

        workspace = s10_workspace
        if last_subsystem != "s10":
            workspace = None
        elif workspace is None and previous is not None and previous.same_session_as(entry):
            workspace = previous.s10_workspace
        return cls(
            project_id=entry.project_id,
            session_id=entry.session_id,
            subsession_id=entry.subsession_id,
            analysis_target_id=entry.analysis_target_id,
            project_root=entry.project_root,
            session_root=entry.session_root,
            discovery_root=entry.discovery_root,
            display_name=entry.display_name,
            catalog_path=entry.catalog_path,
            last_subsystem=last_subsystem,  # type: ignore[arg-type]
            s10_workspace=workspace,
            updated_utc=utc_now_iso(),
        )


def normalize_s10_workspace(value: object) -> str | None:
    """Return a supported S10 workspace id, or ``None`` when invalid/absent."""

    if value is None:
        return None
    text = str(value).strip().lower()
    if text in SUPPORTED_S10_WORKSPACES:
        return text
    return None


def resolve_s10_workspace_for_reopen(saved: object) -> str:
    """Valid saved S10 workspace, else Detailed Timeline fallback."""

    normalized = normalize_s10_workspace(saved)
    return normalized or S10_WORKSPACE_TIMELINE
