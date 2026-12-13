"""Subsystem 10 (behavioral review) Sprint 1–4 contracts.

Source open, sync mapping, prepared-video access, read-only inspection,
framewise correction events, durable working drafts, review-status
vocabulary, and immutable reviewed-run publication / discovery.
"""

from __future__ import annotations

from behavioral_arbitration.contracts import (
    EXCLUSIVE_ETHOGRAM_LABELS as S8_EXCLUSIVE_ETHOGRAM_LABELS,
)
from behavioral_arbitration.contracts import LABEL_ENGAGED, LABEL_UNDEFINED
from behavioral_arbitration.contracts import (
    PARALLEL_CHANNELS as S8_PARALLEL_CHANNELS,
)
from behavioral_arbitration.contracts import (
    RESIDUAL_UNRESOLVED_INVALID as S8_RESIDUAL_UNRESOLVED_INVALID,
)
from behavioral_arbitration.contracts import TARGET_FPS as S8_TARGET_FPS
from results_packaging.contracts import (
    BOUT_NAVIGATION_COLUMNS,
    EXPECTED_S8_BOUTS_SCHEMA_VERSION,
    EXPECTED_S8_STATES_SCHEMA_VERSION,
)

# On-disk layout (working drafts created in Sprint 3; publish in Sprint 4).
BEHAVIORAL_REVIEW_DIRNAME = "behavioral_review"
BEHAVIORAL_REVIEW_RUN_PREFIX = "behavioral_review"
WORKING_DIRNAME = "working"
WORKING_MANIFEST_FILENAME = "working_manifest.json"
CORRECTION_EVENTS_FILENAME = "correction_events.jsonl"
JOURNAL_CURSOR_FILENAME = "journal_cursor.json"
JOURNAL_RECOVERY_BACKUPS_DIRNAME = "recovery_backups"
REVIEW_BOUT_STATUS_FILENAME = "review_bout_status.jsonl"
NOTES_FILENAME = "notes.jsonl"
LOCKS_DIRNAME = "locks"
WRITER_LOCK_FILENAME = "writer.lock"
SNAPSHOTS_DIRNAME = "snapshots"

# Schema stamps.
INSPECTION_SESSION_SCHEMA_VERSION = "behavioral_review_inspection_session_v1"
SOURCE_SNAPSHOT_SCHEMA_VERSION = "behavioral_review_source_snapshot_v1"
ETHOGRAM_WINDOW_SCHEMA_VERSION = "behavioral_review_ethogram_window_v1"
BOUT_BROWSER_SCHEMA_VERSION = "behavioral_review_bout_browser_v1"
EVIDENCE_WINDOW_SCHEMA_VERSION = "behavioral_review_evidence_window_v1"
TIMELINE_VIEW_SCHEMA_VERSION = "behavioral_review_timeline_view_v1"
GALLERY_INDEX_SCHEMA_VERSION = "behavioral_review_gallery_index_v1"
GALLERY_CARD_SCHEMA_VERSION = "behavioral_review_gallery_card_v1"
GALLERY_SOURCE_AUTOMATED = "automated"
GALLERY_SOURCE_PUBLISHED = "published"
GALLERY_SOURCE_WORKING = "working_draft"
GALLERY_SOURCE_BULK = "bulk_review"
# Practical A1 preview concurrency (validated by focused tests; not unbounded).
GALLERY_DEFAULT_MAX_CONCURRENT_PREVIEWS = 4
GALLERY_DEFAULT_MAX_QUEUED_PREVIEW_REQUESTS = 16
GALLERY_DEFAULT_PREVIEW_PAD_SEC = 0.5
BULK_GALLERY_DEFAULT_COLUMNS = 3
BULK_GALLERY_PLAYBACK_AUTOPLAY = "autoplay"
BULK_GALLERY_PLAYBACK_HOVER = "hover"
BULK_GALLERY_SORT_TIME = "time"
BULK_GALLERY_SORT_DURATION_ASC = "duration_asc"
BULK_GALLERY_SORT_DURATION_DESC = "duration_desc"
# Bulk gallery presentation-only display modes (Sprint 4 Focal Identity & Crop).
BULK_VIEW_MODE_FULL_ARENA = "full_arena"
BULK_VIEW_MODE_FOCUSED_CROP = "focused_crop"
BULK_VIEW_MODES = frozenset(
    {BULK_VIEW_MODE_FULL_ARENA, BULK_VIEW_MODE_FOCUSED_CROP}
)
# Fixed focused-crop presentation parameters (not scientific thresholds).
# Margin is a fraction of the combined reliable body extent, floored in pixels.
BULK_FOCAL_CROP_MARGIN_FRAC = 0.25
BULK_FOCAL_CROP_MIN_MARGIN_PX = 16
# If the clamped crop would still cover this fraction of the prepared frame,
# cropping provides little benefit → full-arena fallback.
BULK_FOCAL_CROP_MAX_ARENA_COVERAGE = 0.85
# Require this fraction of preview frames with reliable dual-animal localization
# before accepting a fixed crop. MVP uses complete padded-interval coverage
# (1.0): every prepared frame in the inclusive padded preview must localize
# both focal and partner. Conservative visualization policy — not a claim of
# experimentally validated tracking reliability.
BULK_FOCAL_CROP_MIN_COVERAGE_FRAC = 1.0
# Presentation-only focused-crop body-extent landmarks drawn from the supported
# S3 current_lab profile nodes (see tracking_correction.REQUIRED_PROFILE_NODES):
# anterior ``nose``, central torso ``spine_base``, posterior ``tail_base``.
# Complete dual localization (≥1 drawable in-bounds node) is necessary but not
# sufficient for focused crop; these three landmarks must also be present and
# in-bounds for both identities on every padded-interval frame. ``neck`` and
# ``headstage`` are intentionally not required (nonessential / implant).
# Not a new scientific pose-validity contract and not experimentally tuned.
BULK_FOCAL_CROP_EXTENT_LANDMARKS: tuple[str, ...] = (
    "nose",
    "spine_base",
    "tail_base",
)
# Bulk gallery presentation-only filters (Sprint 3; display projection, not science).
BULK_PRESENTATION_FILTER_ALL = "all"
BULK_PRESENTATION_FILTER_RETAINED = "retained"
BULK_PRESENTATION_FILTER_MARKED = "marked"
BULK_PRESENTATION_FILTER_CONFLICTING = "conflicting"
BULK_PRESENTATION_FILTERS = frozenset(
    {
        BULK_PRESENTATION_FILTER_ALL,
        BULK_PRESENTATION_FILTER_RETAINED,
        BULK_PRESENTATION_FILTER_MARKED,
        BULK_PRESENTATION_FILTER_CONFLICTING,
    }
)
# Card presentation kinds (UI-only projection; never a scientific status/schema).
BULK_CARD_PRESENTATION_RETAINED_CANDIDATE = "retained_candidate"
BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE = "marked_false_positive"
BULK_CARD_PRESENTATION_APPLIED_ACCEPTED = "applied_accepted"
BULK_CARD_PRESENTATION_APPLIED_REMOVED = "applied_removed"
BULK_CARD_PRESENTATION_PENDING_RESTORATION = "pending_restoration"
BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL = "pending_new_removal"
BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED = "reopened_carried_rejected"
BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED = "reopened_carried_retained"
BULK_CARD_PRESENTATION_VALIDITY_CONFLICT = "validity_conflict"
BULK_CARD_PRESENTATION_READ_ONLY = "read_only"
BULK_CARD_PRESENTATION_KINDS = frozenset(
    {
        BULK_CARD_PRESENTATION_RETAINED_CANDIDATE,
        BULK_CARD_PRESENTATION_MARKED_FALSE_POSITIVE,
        BULK_CARD_PRESENTATION_APPLIED_ACCEPTED,
        BULK_CARD_PRESENTATION_APPLIED_REMOVED,
        BULK_CARD_PRESENTATION_PENDING_RESTORATION,
        BULK_CARD_PRESENTATION_PENDING_NEW_REMOVAL,
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_REJECTED,
        BULK_CARD_PRESENTATION_REOPENED_CARRIED_RETAINED,
        BULK_CARD_PRESENTATION_VALIDITY_CONFLICT,
        BULK_CARD_PRESENTATION_READ_ONLY,
    }
)
CORRECTION_EVENTS_SCHEMA_VERSION = "behavioral_review_correction_events_v1"
JOURNAL_CURSOR_SCHEMA_VERSION = "behavioral_review_journal_cursor_v1"
WORKING_MANIFEST_SCHEMA_VERSION = "behavioral_review_working_manifest_v1"
BOUT_STATUS_SCHEMA_VERSION = "behavioral_review_bout_status_v1"
EDITING_SESSION_SCHEMA_VERSION = "behavioral_review_editing_session_v1"
REVIEWED_BOUTS_SCHEMA_VERSION = "behavioral_review_bouts_v1"
REVIEWED_STATES_SCHEMA_VERSION = "behavioral_review_states_v1"
REVIEW_MANIFEST_SCHEMA_VERSION = "behavioral_review_manifest_v1"
REVIEW_QC_SCHEMA_VERSION = "behavioral_review_qc_v1"
REVIEW_RUN_META_SCHEMA_VERSION = "behavioral_review_run_meta_v1"
REVIEW_SETTINGS_SCHEMA_VERSION = "behavioral_review_settings_v1"
CORRECTION_EVENTS_HISTORY_SCHEMA_VERSION = (
    "behavioral_review_correction_events_history_v1"
)

# Published artifact filenames (S10-B §7.1).
REVIEW_MANIFEST_FILENAME = "review_manifest.json"
CORRECTION_EVENTS_PARQUET_FILENAME = "correction_events.parquet"
CORRECTION_EVENTS_HISTORY_FILENAME = "correction_events_history.parquet"
REVIEWED_BEHAVIOR_STATES_FILENAME = "reviewed_behavior_states.parquet"
REVIEWED_BEHAVIOR_BOUTS_FILENAME = "reviewed_behavior_bouts.parquet"
REVIEW_BOUT_STATUS_PARQUET_FILENAME = "review_bout_status.parquet"
REVIEWER_NOTES_PARQUET_FILENAME = "reviewer_notes.parquet"
QC_FILENAME = "qc.json"
RUN_META_FILENAME = "run_meta.json"
SETTINGS_USED_FILENAME = "settings_used.yaml"
PROCESSING_LOG_FILENAME = "processing_log.txt"

REQUIRED_PUBLISHED_SCIENCE_ARTIFACTS: tuple[str, ...] = (
    CORRECTION_EVENTS_PARQUET_FILENAME,
    CORRECTION_EVENTS_HISTORY_FILENAME,
    REVIEWED_BEHAVIOR_STATES_FILENAME,
    REVIEWED_BEHAVIOR_BOUTS_FILENAME,
    REVIEW_BOUT_STATUS_PARQUET_FILENAME,
    REVIEW_MANIFEST_FILENAME,
    QC_FILENAME,
)

# Downstream source-type selection (automated vs reviewed).
SOURCE_TYPE_AUTOMATED = "automated"
SOURCE_TYPE_REVIEWED = "reviewed"

# Publication / run lifecycle statuses (historical; never rewritten for eligibility).
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_COMPLETED_WITH_WARNINGS = "completed_with_warnings"
STATUS_FAILED = "failed"
PUBLICATION_STATE_PUBLISHED = "published"
PUBLICATION_STATE_FAILED = "failed"
RUN_LIFECYCLE_PUBLISHED_ACCEPTED = "published_accepted"
RUN_LIFECYCLE_SUPERSEDED = "superseded"

# Discovery classifications (current eligibility; distinct from historical status).
CLASS_ELIGIBLE = "eligible"
CLASS_COMPLETED_WITH_WARNINGS = "completed_with_warnings"
CLASS_STALE_PARENT = "stale_parent"
CLASS_DRAFT = "draft"
CLASS_FAILED_OR_INCOMPLETE = "failed_or_incomplete"
CLASS_SUPERSEDED = "superseded"
CLASS_MISSING_REQUIRED_ARTIFACTS = "missing_required_artifacts"

# Analysis clock for reviewed bout durations (matches S8).
REVIEW_TARGET_FPS = float(S8_TARGET_FPS)  # 120.0
LABEL_RECONSTRUCTION_MANUAL = "manual_review"

# Reviewed-only undefined_reason vocabulary (does not redefine S8 automated emit).
# Automated S8 finalize continues to write unresolved_invalid_evidence only.
UNDEFINED_REASON_UNRESOLVED_INVALID = S8_RESIDUAL_UNRESOLVED_INVALID
UNDEFINED_REASON_MANUALLY_REMOVED = "manually_removed"
# Historical ordinary S10 set_exclusive_label→undefined stamp (not bulk removal).
UNDEFINED_REASON_ORDINARY_MANUAL = "manual_review"
REVIEWED_UNDEFINED_REASON_VALUES = frozenset(
    {
        UNDEFINED_REASON_UNRESOLVED_INVALID,
        UNDEFINED_REASON_MANUALLY_REMOVED,
        UNDEFINED_REASON_ORDINARY_MANUAL,
    }
)

EXPECTED_S8_STATES_SCHEMA = EXPECTED_S8_STATES_SCHEMA_VERSION
EXPECTED_S8_BOUTS_SCHEMA = EXPECTED_S8_BOUTS_SCHEMA_VERSION
EXPECTED_PACKAGE_BOUTS_SCHEMA = "results_package_bouts_v1"
BULK_TASK_INVENTORY_SCHEMA_VERSION = "behavioral_review_bulk_task_inventory_v1"
BULK_TASK_SCHEMA_VERSION = "behavioral_review_bulk_task_v1"
BULK_REVIEW_DECISIONS_FILENAME = "bulk_review_decisions.json"
BULK_DECISIONS_SCHEMA_VERSION = "behavioral_review_bulk_decisions_v1"
# Journal marker op for whole-label bulk approval (Increment 1C).
OP_BULK_LABEL_APPROVAL = "bulk_label_approval_marker"
# Compat alias retained from Increment 1B proposal naming.
PROPOSED_OP_BULK_LABEL_APPROVAL = OP_BULK_LABEL_APPROVAL
BULK_APPROVAL_MARKER_SCHEMA_VERSION = (
    "behavioral_review_bulk_label_approval_marker_v1"
)
# Reapproval / compensating-transition marker schema (Increment 1D).
BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2 = (
    "behavioral_review_bulk_label_approval_marker_v2"
)
PROPOSED_BULK_APPROVAL_MARKER_SCHEMA_VERSION = BULK_APPROVAL_MARKER_SCHEMA_VERSION
BULK_APPROVAL_MARKER_SCHEMA_VERSIONS = frozenset(
    {
        BULK_APPROVAL_MARKER_SCHEMA_VERSION,
        BULK_APPROVAL_MARKER_SCHEMA_VERSION_V2,
    }
)
BULK_APPROVAL_KIND_FIRST = "first"
BULK_APPROVAL_KIND_REAPPROVAL = "reapproval"
BULK_APPROVAL_KINDS = frozenset(
    {BULK_APPROVAL_KIND_FIRST, BULK_APPROVAL_KIND_REAPPROVAL}
)
# Reviewed restoration representation (manual-review provenance retained).
BULK_RESTORATION_REPRESENTATION: dict[str, str] = {
    "behavior_label_source": "original_automated_label",
    "undefined_reason": "",
    "label_reconstruction": LABEL_RECONSTRUCTION_MANUAL,
    "exclusive_pred_policy": "sync_to_restored_label",
    "hierarchy_residual_kind_policy": "preserve",
    "manual_review_provenance": "retained",
}

# Pending bulk staging vocabulary (sidecar only; not scientific approval).
BULK_STAGING_MODE_INITIAL = "initial"
BULK_STAGING_MODE_REOPENED = "reopened"
BULK_STAGING_MODES = frozenset(
    {BULK_STAGING_MODE_INITIAL, BULK_STAGING_MODE_REOPENED}
)
BULK_APPROVAL_STATE_UNREVIEWED = "unreviewed"
BULK_APPROVAL_STATE_PENDING = "pending"
BULK_APPROVAL_STATE_APPROVED = "approved"
BULK_APPROVAL_STATE_REOPENED = "reopened"
BULK_APPROVAL_STATE_CACHE_VALUES = frozenset(
    {
        BULK_APPROVAL_STATE_UNREVIEWED,
        BULK_APPROVAL_STATE_PENDING,
        BULK_APPROVAL_STATE_APPROVED,
        BULK_APPROVAL_STATE_REOPENED,
    }
)

# Channels / identity grains (match S8/S9).
CHANNEL_EXCLUSIVE = "exclusive"
CHANNEL_CONTACT = "contact"
CHANNEL_SIDE_BY_SIDE = "side_by_side"
CHANNEL_VALUES = frozenset({CHANNEL_EXCLUSIVE, CHANNEL_CONTACT, CHANNEL_SIDE_BY_SIDE})

IDENTITY_DIRECTIONAL = "directional"
IDENTITY_SYMMETRIC_PAIR = "symmetric_pair"

# Exclusive labels including published ``undefined`` (distinct from engaged).
EXCLUSIVE_ETHOGRAM_LABELS: tuple[str, ...] = (
    *S8_EXCLUSIVE_ETHOGRAM_LABELS,
    LABEL_UNDEFINED,
)
PARALLEL_CHANNELS: tuple[str, ...] = S8_PARALLEL_CHANNELS
LABEL_ENGAGED_VALUE = LABEL_ENGAGED
LABEL_UNDEFINED_VALUE = LABEL_UNDEFINED
# Reviewed residual representation recorded on approval markers / removal payloads.
BULK_APPROVAL_RESIDUAL_REPRESENTATION: dict[str, str] = {
    "behavior_label": LABEL_UNDEFINED_VALUE,
    "undefined_reason": UNDEFINED_REASON_MANUALLY_REMOVED,
    "label_reconstruction": LABEL_RECONSTRUCTION_MANUAL,
    "exclusive_pred_policy": "clear_to_zero",
    "hierarchy_residual_kind_policy": "preserve",
}

# Evidence availability vocabulary (display only; not science rewrite).
EVIDENCE_AVAILABLE = "available"
EVIDENCE_MISSING = "missing"
EVIDENCE_UNAVAILABLE = "unavailable"
EVIDENCE_INVALID = "invalid"
EVIDENCE_VALID_NEGATIVE = "valid_negative"
EVIDENCE_VALID_POSITIVE = "valid_positive"
EVIDENCE_UNOBSERVED = "unobserved"
# Researcher bulk/scientific removal residual (not weak automated evidence).
EVIDENCE_MANUAL_REMOVAL = "manual_removal"

# Session modes.
MODE_INSPECTION = "inspection"
MODE_EDITING = "editing"

# Per-bout review status (U3: no uncertain in MVP).
STATUS_UNREVIEWED = "unreviewed"
STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"
STATUS_VOIDED = "voided"
BOUT_STATUS_VALUES = frozenset(
    {STATUS_UNREVIEWED, STATUS_ACCEPTED, STATUS_REJECTED, STATUS_VOIDED}
)
DECISION_STATUS_VALUES = frozenset(
    {STATUS_UNREVIEWED, STATUS_ACCEPTED, STATUS_REJECTED}
)

# Status attachment kinds.
STATUS_TARGET_SOURCE_BOUT = "source_bout"
STATUS_TARGET_REVIEWED_BOUT = "reviewed_bout"
STATUS_TARGET_INTERVAL_KEY = "interval_key"

# Bout id kinds for status/note targets.
BOUT_ID_KIND_SOURCE_S8 = "source_s8_bout_id"
BOUT_ID_KIND_PACKAGE = "package_bout_id"
BOUT_ID_KIND_REVIEWED = "reviewed_bout_id"
BOUT_ID_KIND_INTERVAL = "interval_key"

# Correction / review ops (U2 reciprocal deferred — not in active catalog).
OP_SET_EXCLUSIVE_LABEL = "set_exclusive_label"
OP_SET_PARALLEL_PRED = "set_parallel_pred"
OP_CLEAR_PARALLEL_PRED = "clear_parallel_pred"
OP_TRIM_BOUT_BOUNDARY = "trim_bout_boundary"
OP_SPLIT_BOUT_AT_SAMPLE = "split_bout_at_sample"
OP_MERGE_ADJACENT_BOUTS = "merge_adjacent_bouts"
OP_SET_BOUT_REVIEW_STATUS = "set_bout_review_status"
OP_ADD_NOTE = "add_note"
OP_EDIT_NOTE = "edit_note"
OP_DELETE_NOTE = "delete_note"
OP_SESSION_MARKER = "session_marker"

FRAMEWISE_OPS = frozenset(
    {
        OP_SET_EXCLUSIVE_LABEL,
        OP_SET_PARALLEL_PRED,
        OP_CLEAR_PARALLEL_PRED,
        OP_TRIM_BOUT_BOUNDARY,
        OP_SPLIT_BOUT_AT_SAMPLE,
        OP_MERGE_ADJACENT_BOUTS,
    }
)
GEOMETRY_CHANGING_OPS = frozenset(
    {
        OP_SET_EXCLUSIVE_LABEL,
        OP_SET_PARALLEL_PRED,
        OP_CLEAR_PARALLEL_PRED,
        OP_TRIM_BOUT_BOUNDARY,
        OP_SPLIT_BOUT_AT_SAMPLE,
        OP_MERGE_ADJACENT_BOUTS,
    }
)
STATUS_OPS = frozenset({OP_SET_BOUT_REVIEW_STATUS})
NOTE_OPS = frozenset({OP_ADD_NOTE, OP_EDIT_NOTE, OP_DELETE_NOTE})
# Non-geometry markers: session lifecycle + bulk label approval authority.
MARKER_OPS = frozenset({OP_SESSION_MARKER, OP_BULK_LABEL_APPROVAL})
KNOWN_OPS = frozenset(FRAMEWISE_OPS | STATUS_OPS | NOTE_OPS | MARKER_OPS)

VOID_REASON_GEOMETRY_CHANGED = "geometry_changed"
RUN_LIFECYCLE_NOT_STARTED = "not_started"
RUN_LIFECYCLE_IN_PROGRESS = "in_progress"
PUBLICATION_STATE_DRAFT = "draft"

# Writer lock policy.
LOCK_STALE_SECONDS_DEFAULT = 3600.0

# Default window / LOD budgets (GUI may override).
DEFAULT_ETHOGRAM_HALF_WINDOW = 240  # ±2 s at 120 Hz
DEFAULT_EVIDENCE_HALF_WINDOW = 120  # ±1 s
DEFAULT_TIMELINE_MAX_SEGMENTS = 2_000

# Core S8 state columns for ethogram inspection (column-projected reads).
ETHOGRAM_IDENTITY_COLUMNS: tuple[str, ...] = (
    "dense_frame_idx",
    "sample_idx",
    "time_sec",
    "focal_id",
    "partner_id",
    "pair_id",
    "mouse_a",
    "mouse_b",
)
ETHOGRAM_LABEL_COLUMNS: tuple[str, ...] = (
    "behavior_label",
    "label_reconstruction",
    "undefined_reason",
    "hierarchy_residual_kind",
)
ETHOGRAM_PARALLEL_COLUMNS: tuple[str, ...] = (
    "pred_contact",
    "prob_contact",
    "pred_side_by_side",
    "prob_side_by_side",
)
ETHOGRAM_ECHO_VALIDITY_COLUMNS: tuple[str, ...] = (
    "input_valid_contact",
    "score_origin_contact",
    "arbitration_input_valid_contact",
    "input_valid_side_by_side",
    "score_origin_side_by_side",
    "arbitration_input_valid_side_by_side",
    "input_valid_nose_to_nose",
    "score_origin_nose_to_nose",
    "arbitration_input_valid_nose_to_nose",
    "input_valid_nose_to_body",
    "score_origin_nose_to_body",
    "arbitration_input_valid_nose_to_body",
    "input_valid_nose_to_tail",
    "score_origin_nose_to_tail",
    "arbitration_input_valid_nose_to_tail",
    "input_valid_approach",
    "score_origin_approach",
    "arbitration_input_valid_approach",
    "input_valid_retract",
    "score_origin_retract",
    "arbitration_input_valid_retract",
    "input_valid_mutually_disengaged",
    "score_origin_mutually_disengaged",
    "arbitration_input_valid_mutually_disengaged",
)
ETHOGRAM_ECHO_PROB_COLUMNS: tuple[str, ...] = (
    "prob_nose_to_nose",
    "prob_nose_to_body",
    "prob_nose_to_tail",
    "prob_approach",
    "prob_retract",
    "prob_mutually_disengaged",
    "prob_engaged",
    "pred_nose_to_nose",
    "pred_nose_to_body",
    "pred_nose_to_tail",
    "pred_approach",
    "pred_retract",
    "pred_mutually_disengaged",
    "pred_engaged",
)

# Required packaged bout science + seek columns for S10 open.
REQUIRED_PACKAGE_BOUT_COLUMNS: tuple[str, ...] = (
    "bout_id",
    "source_s8_bout_id",
    "channel",
    "identity_grain",
    "behavior_name",
    "focal_id",
    "partner_id",
    "mouse_a_id",
    "mouse_b_id",
    "pair_id",
    "start_sample_idx",
    "end_sample_idx",
    "bout_duration_frames",
    "bout_duration_sec",
    "package_run_id",
    "s8_bouts_schema_version",
    *BOUT_NAVIGATION_COLUMNS,
)


class BehavioralReviewError(Exception):
    """Base error for Subsystem 10."""


class SourceError(BehavioralReviewError):
    """S9 package intake / eligibility / provenance failure."""


class SyncMappingError(BehavioralReviewError):
    """Dense ↔ prepared mapping failure."""


class VideoAccessError(BehavioralReviewError):
    """Prepared-video open / decode failure."""


class SessionError(BehavioralReviewError):
    """Read-only inspection session navigation failure."""


class InspectionError(BehavioralReviewError):
    """Ethogram / bout / evidence inspection failure (read-only layer)."""


class EditingError(BehavioralReviewError):
    """Edit-mode gate, correction validation, or apply failure."""


class JournalError(BehavioralReviewError):
    """Durable event journal / cursor / recovery failure."""


class LockError(BehavioralReviewError):
    """Single-writer lock conflict or stale-lock policy failure."""


class DraftError(BehavioralReviewError):
    """Working draft create / open / identity failure."""


class BulkDecisionError(BehavioralReviewError):
    """Pending bulk-review decision staging / sidecar persistence failure."""


class BulkApprovalError(BehavioralReviewError):
    """Whole-label bulk approval precondition / conflict / commit failure."""


class PublicationError(BehavioralReviewError):
    """Reviewed-run publication / eligibility / discovery failure."""


class ProvenanceError(PublicationError):
    """Parent package / source digest drift blocking publication or use."""
