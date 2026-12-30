"""Validate eligible S9 packages as export sources (no package mutation)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from project.file_digest import sha256_file
from project.operation_validation import operation_reuse, scoped_read_parquet
from project.validation_memo import artifact_fingerprint
from project.validation_policy import authoritative_validation_scope
from results_packaging.contracts import (
    BEHAVIOR_BOUTS_FILENAME,
    PACKAGE_MANIFEST_FILENAME,
    QC_FILENAME,
    RUN_META_FILENAME,
    STATUS_COMPLETED,
    STATUS_COMPLETED_WITH_WARNINGS,
    SYNC_INDEX_FILENAME,
    VERIFICATION_STRENGTH_CONTENT_HASH,
    ProvenanceError,
    PublicationError,
)
from results_packaging.export import load_json_object
from results_packaging.media_csv_export.contracts import (
    SOURCE_VIDEO_KIND_PREPARED,
    ExportSourceError,
)
from results_packaging.media_csv_export.video import VideoProbe, probe_video
from results_packaging.publication import validate_s9_run_for_downstream


@dataclass(frozen=True, slots=True)
class ExportSourcePackage:
    """Validated S9 package snapshot for one export job."""

    package_dir: Path
    package_run_id: str
    package_status: str
    session_root: Path | None
    run_meta: dict[str, Any]
    package_manifest: dict[str, Any]
    behavior_bouts: pd.DataFrame
    behavior_bouts_sha256: str
    sync_index_sha256: str
    package_manifest_sha256: str
    source_s8_run_id: str | None
    source_s8_run_dir: Path | None
    source_s7_run_id: str | None
    source_s6_run_id: str | None
    source_video_path: Path | None
    source_video_kind: str
    source_video_fingerprint: list[Any] | None
    source_video_sha256: str | None
    source_video_verification_strength: str | None
    currently_eligible: bool
    stale_warning: str | None
    video_probe: VideoProbe | None
    # Policy used to open this snapshot. S9 export creation never honors it.
    allow_stale_source: bool = False


STALE_EXPORT_REFUSAL = (
    "allow_stale_source=True cannot authorize a new scientific export; "
    "current authoritative eligibility is required."
)


@contextmanager
def explain_refused_stale_override(
    requested: bool, *error_types: type[Exception]
) -> Iterator[None]:
    """Explain a refused override while preserving the source failure reason."""

    try:
        yield
    except Exception as exc:
        if not requested or not isinstance(exc, (ExportSourceError, *error_types)):
            raise
        raise type(exc)(f"{exc} {STALE_EXPORT_REFUSAL}") from exc


def validate_package_for_export(
    package_dir: Path | str,
    *,
    require_video: bool,
    allow_stale_source: bool = False,
) -> ExportSourcePackage:
    """Validate a completed S9 package for media/CSV export.

    Create/retry exports require a **currently eligible** S9 package
    (``allow_stale_source=False``). Do not silently export from stale packages
    or substitute another package/video. Historical job inspection may pass
    ``allow_stale_source=True`` to reopen completed exports without mutating
    them. S9 export creation and retry never honor that override. Explicit
    archival export from stale packages is deferred. Missing prepared video
    still blocks media exports.

    Discovery and historical inspection may reuse process-local summaries.
    Scientific export execution must call this inside a fresh
    ``authoritative_validation_scope`` so historical eligibility cannot
    authorize a new export.
    """

    run_dir = Path(package_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise ExportSourceError(f"S9 package directory does not exist: {run_dir}")

    meta_preview = load_json_object(run_dir / RUN_META_FILENAME) if (
        run_dir / RUN_META_FILENAME
    ).is_file() else {}
    source_video = (
        meta_preview.get("source_video")
        if isinstance(meta_preview.get("source_video"), Mapping)
        else {}
    )
    video_path = source_video.get("path") if isinstance(source_video, Mapping) else None
    reuse_key = (
        str(run_dir),
        bool(require_video),
        bool(allow_stale_source),
        artifact_fingerprint(run_dir / RUN_META_FILENAME),
        artifact_fingerprint(run_dir / BEHAVIOR_BOUTS_FILENAME),
        artifact_fingerprint(run_dir / SYNC_INDEX_FILENAME),
        artifact_fingerprint(run_dir / PACKAGE_MANIFEST_FILENAME),
        artifact_fingerprint(run_dir / QC_FILENAME),
        artifact_fingerprint(video_path),
    )
    return operation_reuse(
        kind="validate_package_for_export",
        key=reuse_key,
        compute=lambda: _validate_package_for_export_uncached(
            run_dir,
            require_video=require_video,
            allow_stale_source=allow_stale_source,
        ),
    )


def _validate_package_for_export_uncached(
    run_dir: Path,
    *,
    require_video: bool,
    allow_stale_source: bool,
) -> ExportSourcePackage:
    meta_path = run_dir / RUN_META_FILENAME
    if not meta_path.is_file():
        raise ExportSourceError(f"Missing run_meta.json: {meta_path}")
    meta = load_json_object(meta_path)
    status = _optional_text(meta.get("status"))
    if status not in (STATUS_COMPLETED, STATUS_COMPLETED_WITH_WARNINGS):
        raise ExportSourceError(
            f"S9 package is not completed (status={status or 'missing'!r})."
        )

    for name in (
        BEHAVIOR_BOUTS_FILENAME,
        SYNC_INDEX_FILENAME,
        PACKAGE_MANIFEST_FILENAME,
        QC_FILENAME,
    ):
        if not (run_dir / name).is_file():
            raise ExportSourceError(f"S9 package missing required artifact: {name}")

    bouts_path = run_dir / BEHAVIOR_BOUTS_FILENAME
    sync_path = run_dir / SYNC_INDEX_FILENAME
    manifest_path = run_dir / PACKAGE_MANIFEST_FILENAME
    bouts_sha = sha256_file(bouts_path)
    sync_sha = sha256_file(sync_path)
    manifest_sha = sha256_file(manifest_path)
    manifest = load_json_object(manifest_path)

    # Prefer embedded package digests when present.
    _assert_embedded_digest(manifest, role="behavior_bouts", path=bouts_path, live=bouts_sha)
    _assert_embedded_digest(manifest, role="sync_index", path=sync_path, live=sync_sha)

    currently_eligible = True
    stale_warning: str | None = None
    try:
        validate_s9_run_for_downstream(run_dir)
    except (PublicationError, ProvenanceError) as exc:
        currently_eligible = False
        if not allow_stale_source:
            raise ExportSourceError(
                f"S9 package is not currently eligible for export: {exc}"
            ) from exc
        stale_warning = (
            "Source package is stale or upstream references drifted; export "
            f"allowed from immutable package bytes with warning: {exc}"
        )

    source_s8: dict[str, Any] = (
        dict(meta["source_s8"]) if isinstance(meta.get("source_s8"), Mapping) else {}
    )
    source_s7: dict[str, Any] = (
        dict(meta["source_s7"]) if isinstance(meta.get("source_s7"), Mapping) else {}
    )
    source_s6: dict[str, Any] = (
        dict(meta["source_s6"]) if isinstance(meta.get("source_s6"), Mapping) else {}
    )
    source_video: dict[str, Any] = (
        dict(meta["source_video"])
        if isinstance(meta.get("source_video"), Mapping)
        else {}
    )

    video_path_text = _optional_text(source_video.get("path"))
    video_path = Path(video_path_text).expanduser().resolve() if video_path_text else None
    video_probe: VideoProbe | None = None
    if require_video:
        if video_path is None:
            raise ExportSourceError(
                "Media export requires package source_video.path (prepared video)."
            )
        if not video_path.is_file():
            raise ExportSourceError(f"Prepared video missing for media export: {video_path}")
        _check_video_fingerprint(source_video, video_path)
        video_probe = probe_video(video_path)
    elif video_path is not None and video_path.is_file():
        try:
            _check_video_fingerprint(source_video, video_path)
        except ExportSourceError:
            if not allow_stale_source:
                raise

    session_root_text = _optional_text(meta.get("session_root"))
    package_run_id = _optional_text(meta.get("run_id")) or run_dir.name
    bouts = scoped_read_parquet(bouts_path, lambda: pd.read_parquet(bouts_path))
    fingerprint_raw = source_video.get("fingerprint")
    source_video_fingerprint: list[Any] | None
    if isinstance(fingerprint_raw, list):
        source_video_fingerprint = list(fingerprint_raw)
    elif video_path is not None:
        source_video_fingerprint = list(artifact_fingerprint(video_path))
    else:
        source_video_fingerprint = None

    return ExportSourcePackage(
        package_dir=run_dir,
        package_run_id=package_run_id,
        package_status=status or STATUS_COMPLETED,
        session_root=Path(session_root_text).resolve() if session_root_text else None,
        run_meta=meta,
        package_manifest=manifest,
        behavior_bouts=bouts,
        behavior_bouts_sha256=bouts_sha,
        sync_index_sha256=sync_sha,
        package_manifest_sha256=manifest_sha,
        source_s8_run_id=_optional_text(source_s8.get("run_id")),
        source_s8_run_dir=(
            Path(str(source_s8["run_dir"])).resolve()
            if _optional_text(source_s8.get("run_dir"))
            else None
        ),
        source_s7_run_id=_optional_text(source_s7.get("run_id")),
        source_s6_run_id=_optional_text(source_s6.get("run_id")),
        source_video_path=video_path,
        source_video_kind=SOURCE_VIDEO_KIND_PREPARED,
        source_video_fingerprint=source_video_fingerprint,
        source_video_sha256=_optional_text(source_video.get("sha256")),
        source_video_verification_strength=_optional_text(
            source_video.get("verification_strength")
        ),
        currently_eligible=currently_eligible,
        stale_warning=stale_warning,
        video_probe=video_probe,
        allow_stale_source=bool(allow_stale_source),
    )


def authorize_export_source(
    source: ExportSourcePackage,
    *,
    require_video: bool,
) -> ExportSourcePackage:
    """Return the strictly authorized source for a new or resumed S9 export.

    The supplied snapshot only pins identity. Publication consumes the source
    validated inside the active authoritative scope, so a snapshot opened for
    historical inspection cannot authorize or feed an export.
    """

    with (
        authoritative_validation_scope(),
        explain_refused_stale_override(source.allow_stale_source),
    ):
        live = validate_package_for_export(
            source.package_dir,
            require_video=require_video,
            allow_stale_source=False,
        )
        if not live.currently_eligible:
            raise ExportSourceError(
                "S9 package is not currently eligible for export."
            )
        if not source.currently_eligible or source.stale_warning:
            raise ExportSourceError(
                "S9 package snapshot was opened while not currently eligible for "
                f"export: {source.stale_warning or 'stale source'}"
            )
        _assert_same_source(source, live, require_video=require_video)
        return live


def assert_source_unchanged(
    source: ExportSourcePackage,
    *,
    require_video: bool,
) -> None:
    """Re-check live package evidence against the execution snapshot.

    Revalidation runs in an independent fresh authoritative scope immediately
    before the completion seal. S9 export publication passes only strictly
    authorized sources, so current eligibility is always required there. The
    recorded policy is followed only for the overlay caller (Increment C.2c).
    """

    stale = bool(source.allow_stale_source)
    with authoritative_validation_scope(fresh=True):
        live = validate_package_for_export(
            source.package_dir,
            require_video=require_video,
            allow_stale_source=stale,
        )
        if not stale and not live.currently_eligible:
            raise ExportSourceError(
                "S9 package is no longer currently eligible at export completion."
            )
        _assert_same_source(source, live, require_video=require_video)


def _assert_same_source(
    source: ExportSourcePackage,
    live: ExportSourcePackage,
    *,
    require_video: bool,
) -> None:
    if live.behavior_bouts_sha256.lower() != source.behavior_bouts_sha256.lower():
        raise ExportSourceError(
            "Package behavior_bouts.parquet digest changed since export started."
        )
    if live.sync_index_sha256.lower() != source.sync_index_sha256.lower():
        raise ExportSourceError(
            "Package sync_index.parquet digest changed since export started."
        )
    if live.package_manifest_sha256.lower() != source.package_manifest_sha256.lower():
        raise ExportSourceError(
            "Package package_manifest.json digest changed since export started."
        )
    if require_video:
        if live.source_video_path != source.source_video_path:
            raise ExportSourceError(
                "Prepared video path changed since export started."
            )
        if source.source_video_path is None or not source.source_video_path.is_file():
            raise ExportSourceError("Prepared video missing at retry/finalize.")
        if (
            source.source_video_sha256
            and live.source_video_sha256
            and live.source_video_sha256.lower() != source.source_video_sha256.lower()
        ):
            raise ExportSourceError(
                "Prepared video SHA256 changed since export started."
            )
        if (
            source.source_video_fingerprint is not None
            and live.source_video_fingerprint is not None
            and list(live.source_video_fingerprint)
            != list(source.source_video_fingerprint)
        ):
            raise ExportSourceError(
                "Prepared video fingerprint changed since export started."
            )


def _assert_embedded_digest(
    manifest: Mapping[str, Any],
    *,
    role: str,
    path: Path,
    live: str,
) -> None:
    for entry in manifest.get("package_artifacts", []) or []:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("role") != role:
            continue
        recorded = _optional_text(entry.get("sha256"))
        if recorded is None:
            continue
        if recorded.lower() != live.lower():
            raise ExportSourceError(
                f"Package {role} SHA256 does not match manifest-recorded digest "
                f"({path})."
            )
        return


def _check_video_fingerprint(source_video: Mapping[str, Any], video_path: Path) -> None:
    strength = _optional_text(source_video.get("verification_strength"))
    recorded_sha = _optional_text(source_video.get("sha256"))
    if strength == VERIFICATION_STRENGTH_CONTENT_HASH and recorded_sha is not None:
        live = sha256_file(video_path)
        if live.lower() != recorded_sha.lower():
            raise ExportSourceError(
                "Prepared video SHA256 no longer matches package-recorded digest."
            )
        return
    recorded_fp = source_video.get("fingerprint")
    if recorded_fp is not None:
        live_fp = list(artifact_fingerprint(video_path))
        if list(recorded_fp) != live_fp:
            raise ExportSourceError(
                "Prepared video size/mtime fingerprint no longer matches the "
                "fingerprint recorded by the S9 package."
            )


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None
