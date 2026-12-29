"""Shared disposable Session E helpers for Increment C.1 S7/S8 regressions."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from tests.ui.test_increment_b_final_safety import (
    _LAB_SESSION,
    _TEXT_SUFFIXES,
    _rewrite_session_paths,
)

S3_ID = "current_lab_two_mouse_headstage_v1__20260919T181948"
S4_ID = "pose_finalization__20261025T173206"
S5_ID = "blob_features__20261021T152749"
S6_ID = "combined_features__20261025T173244"
S7_ID = "behavioral_inference__20261026T163224"
S8_ID = "behavioral_arbitration__20261028T164423"
_REPO = Path(__file__).resolve().parents[2]
LAB_MODELS = _REPO / "models"
_MODEL_FAMILIES = ("dyadic", "focal")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lab_sentinels() -> dict[str, str]:
    paths = {
        "s7": _LAB_SESSION / "behavioral_inference" / S7_ID / "predictions.parquet",
        "s6": _LAB_SESSION
        / "combined_features"
        / S6_ID
        / "dyadic_features_full.parquet",
        "s4": _LAB_SESSION / "pose_finalization" / S4_ID / "final_pose.parquet",
        "s5": _LAB_SESSION / "blob_features" / S5_ID / "blob_features.parquet",
        "s3": _LAB_SESSION / "tracking_correction" / S3_ID / "run_meta.json",
        "s8_states": _LAB_SESSION
        / "behavioral_arbitration"
        / S8_ID
        / "behavior_states.parquet",
        "model": LAB_MODELS / "dyadic" / "v1" / "nose_to_nose" / "model.joblib",
        "feature_spec": LAB_MODELS
        / "dyadic"
        / "v1"
        / "nose_to_nose"
        / "feature_spec.json",
    }
    return {name: sha256(path) for name, path in paths.items()}


def copy_production_session(dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(_LAB_SESSION, dest)
    _rewrite_session_paths(dest, _LAB_SESSION)
    _use_disposable_models(dest)
    return dest


def session_models(session: Path) -> Path:
    """Return the disposable model registry that belongs to a copied session."""

    return session.parent / f"{session.name}_models"


def _use_disposable_models(session: Path) -> None:
    """Copy the behavior registries and repoint recorded bundle paths at the copy.

    Drift tests mutate model files. The tracked registry is shared with every
    other process (``legacy/models`` is a link to it), so it stays read-only.
    """

    models = session_models(session)
    if models.exists():
        shutil.rmtree(models)
    for family in _MODEL_FAMILIES:
        shutil.copytree(LAB_MODELS / family, models / family)
    replacements = [
        (render(str(source / family)), render(str(models / family)))
        for source in (_REPO / "legacy" / "models", LAB_MODELS)
        for family in _MODEL_FAMILIES
        for render in (
            lambda text: text.replace("\\", "\\\\"),
            lambda text: text.replace("\\", "/"),
            str,
        )
    ]
    for path in session.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        updated = text
        for old, new in replacements:
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated, encoding="utf-8")


def session_paths(session: Path) -> dict[str, Path]:
    nose_to_nose = session_models(session) / "dyadic" / "v1" / "nose_to_nose"
    return {
        "s3_meta": session / "tracking_correction" / S3_ID / "run_meta.json",
        "s4_pose": session / "pose_finalization" / S4_ID / "final_pose.parquet",
        "s5_blob": session / "blob_features" / S5_ID / "blob_features.parquet",
        "s6_feat": session
        / "combined_features"
        / S6_ID
        / "dyadic_features_full.parquet",
        "s6_dir": session / "combined_features" / S6_ID,
        "s7_pred": session / "behavioral_inference" / S7_ID / "predictions.parquet",
        "s7_dyadic_wide": session
        / "behavioral_inference"
        / S7_ID
        / "dyadic_predictions_wide.parquet",
        "s7_focal_wide": session
        / "behavioral_inference"
        / S7_ID
        / "focal_predictions_wide.parquet",
        "s7_dir": session / "behavioral_inference" / S7_ID,
        "s8_dir": session / "behavioral_arbitration" / S8_ID,
        "model": nose_to_nose / "model.joblib",
        "feature_spec": nose_to_nose / "feature_spec.json",
    }


@contextmanager
def restored(path: Path) -> Iterator[None]:
    original = path.read_bytes()
    stat = path.stat()
    try:
        yield
    finally:
        path.write_bytes(original)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def same_size_preserved_mtime(path: Path) -> None:
    original = bytearray(path.read_bytes())
    stat = path.stat()
    original[-1] = original[-1] ^ 0x01
    path.write_bytes(bytes(original))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def supersede_s3(path: Path) -> None:
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["acceptance_state"] = "superseded"
    path.write_text(json.dumps(meta), encoding="utf-8")


def hide_file(path: Path) -> Path:
    hidden = path.with_suffix(path.suffix + ".hidden")
    path.replace(hidden)
    return hidden


def restore_hidden(path: Path, hidden: Path) -> None:
    if hidden.exists() and not path.exists():
        hidden.replace(path)
    elif hidden.exists():
        hidden.unlink()


def s7_config(session: Path) -> Any:
    from behavioral_inference.config import load_behavioral_inference_config
    from combined_features.config import ModelRegistrySettings

    cfg = load_behavioral_inference_config(
        Path(__file__).resolve().parents[2]
        / "configs"
        / "subsystem_07"
        / "behavioral_inference_default.yaml"
    )
    return replace(
        cfg,
        model_registry=ModelRegistrySettings(
            root=session_models(session),
            dyadic_subdir="dyadic/v1",
            focal_subdir="focal/v1",
            include_obsolete=False,
            include_focal=True,
        ),
    ).validated()


def s7_run_dir(session: Path, timestamp: str) -> Path:
    return session / "behavioral_inference" / f"behavioral_inference__{timestamp}"


def s8_run_dir(session: Path, timestamp: str) -> Path:
    return session / "behavioral_arbitration" / f"behavioral_arbitration__{timestamp}"


def published_status(run_dir: Path) -> str | None:
    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    status = meta.get("status")
    return str(status) if isinstance(status, str) else None


def s7_newly_eligible(session: Path, timestamp: str) -> bool:
    from behavioral_inference.runner import is_s7_run_eligible_for_downstream

    run_dir = s7_run_dir(session, timestamp)
    status = published_status(run_dir)
    if status not in {"completed", "completed_with_warnings"}:
        return False
    return is_s7_run_eligible_for_downstream(run_dir)


def s8_newly_eligible(session: Path, timestamp: str) -> bool:
    from behavioral_arbitration.runner import is_s8_run_eligible_for_downstream

    run_dir = s8_run_dir(session, timestamp)
    status = published_status(run_dir)
    if status not in {"completed", "completed_with_warnings"}:
        return False
    return is_s8_run_eligible_for_downstream(run_dir)


def s7_fresh_authoritative_eligible(run_dir: Path) -> bool:
    from behavioral_inference.runner import is_s7_run_eligible_for_downstream
    from project.file_digest import clear_digest_cache
    from project.validation_memo import clear_validation_memo
    from project.validation_policy import authoritative_validation_scope

    clear_digest_cache()
    clear_validation_memo()
    with authoritative_validation_scope(fresh=True):
        return is_s7_run_eligible_for_downstream(run_dir)


def s8_fresh_authoritative_eligible(run_dir: Path) -> bool:
    from behavioral_arbitration.runner import is_s8_run_eligible_for_downstream
    from project.file_digest import clear_digest_cache
    from project.validation_memo import clear_validation_memo
    from project.validation_policy import authoritative_validation_scope

    clear_digest_cache()
    clear_validation_memo()
    with authoritative_validation_scope(fresh=True):
        return is_s8_run_eligible_for_downstream(run_dir)


def s7_discovery_classification(session: Path, timestamp: str) -> str | None:
    from behavioral_inference.run_discovery import summarize_behavioral_inference_project

    run_id = f"behavioral_inference__{timestamp}"
    summary = summarize_behavioral_inference_project(session)
    for run in summary.runs:
        if run.run_id == run_id:
            return str(run.classification)
    return None


def s8_discovery_classification(session: Path, timestamp: str) -> str | None:
    from behavioral_arbitration.run_discovery import (
        summarize_behavioral_arbitration_project,
    )

    run_id = f"behavioral_arbitration__{timestamp}"
    summary = summarize_behavioral_arbitration_project(session)
    for run in summary.runs:
        if run.run_id == run_id:
            return str(run.classification)
    return None


def cleanup_run(run_dir: Path) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)


def warm_s7_s8_discovery(session: Path) -> None:
    from behavioral_arbitration.intake import assess_s7_for_s8
    from behavioral_arbitration.runner import is_s8_run_eligible_for_downstream
    from behavioral_inference.runner import is_s7_run_eligible_for_downstream
    from combined_features.runner import is_s6_run_eligible_for_downstream

    paths = session_paths(session)
    assert is_s6_run_eligible_for_downstream(paths["s6_dir"])
    assert is_s7_run_eligible_for_downstream(paths["s7_dir"])
    assert assess_s7_for_s8(session, paths["s7_dir"]).s8_ready
    assert is_s8_run_eligible_for_downstream(paths["s8_dir"])


Mutator = Callable[[Path], None]
