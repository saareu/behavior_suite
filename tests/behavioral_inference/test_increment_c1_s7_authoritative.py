"""Increment C.1: S7 authoritative execution and publication."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from behavioral_inference.config import DEFAULT_WORKING_THRESHOLDS
from behavioral_inference.contracts import (
    BehavioralInferenceCancelledError,
    PublicationError,
)
from behavioral_inference.runner import (
    BehavioralInferenceRequest,
    is_s7_run_eligible_for_downstream,
    run_behavioral_inference_publication,
)
from blob_features.contracts import BlobFeaturesError
from combined_features.contracts import CombinedFeaturesError
from combined_features.runner import is_s6_run_eligible_for_downstream
from pose_finalization.contracts import PoseFinalizationError
from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from tests.ui._increment_c1_support import (
    S6_ID,
    S7_ID,
    cleanup_run,
    copy_production_session,
    hide_file,
    lab_sentinels,
    published_status,
    restore_hidden,
    restored,
    s7_config,
    s7_discovery_classification,
    s7_fresh_authoritative_eligible,
    s7_newly_eligible,
    s7_run_dir,
    same_size_preserved_mtime,
    session_models,
    session_paths,
    supersede_s3,
    warm_s7_s8_discovery,
)
from tests.ui.test_increment_b_final_safety import _LAB_SESSION
from ui.controllers.behavioral_inference_controller import (
    BehavioralInferenceController,
    BehavioralInferenceUiError,
    BehavioralInferenceUiSettings,
)


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = lab_sentinels()
    dest = tmp_path_factory.mktemp("pq5_c1_s7") / "session"
    copy_production_session(dest)
    yield dest
    assert lab_sentinels() == before


def _publish(session: Path, timestamp: str, **kwargs: Any) -> Any:
    paths = session_paths(session)
    return run_behavioral_inference_publication(
        BehavioralInferenceRequest(
            session_root=session,
            s6_run_dir=paths["s6_dir"],
            config=s7_config(session),
            run_purpose="c1_s7",
            timestamp=timestamp,
        ),
        **kwargs,
    )


def _assert_s7_rejected(session: Path, timestamp: str) -> None:
    with pytest.raises(
        (
            PublicationError,
            BehavioralInferenceCancelledError,
            CombinedFeaturesError,
            PoseFinalizationError,
            BlobFeaturesError,
        )
    ):
        _publish(session, timestamp)
    assert not s7_newly_eligible(session, timestamp)
    status = published_status(s7_run_dir(session, timestamp))
    assert status not in {"completed", "completed_with_warnings"}
    cleanup_run(s7_run_dir(session, timestamp))


def test_warm_cache_s3_supersession_cannot_publish_s7(production_session: Path) -> None:
    warm_s7_s8_discovery(production_session)
    paths = session_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        assert is_s6_run_eligible_for_downstream(paths["s6_dir"])
        _assert_s7_rejected(production_session, "20991227T110001")


def test_missing_s6_features_cannot_publish_s7(production_session: Path) -> None:
    warm_s7_s8_discovery(production_session)
    feat = session_paths(production_session)["s6_feat"]
    hidden = hide_file(feat)
    try:
        _assert_s7_rejected(production_session, "20991227T110002")
    finally:
        restore_hidden(feat, hidden)


@pytest.mark.parametrize(
    ("key", "timestamp"),
    (
        ("s6_feat", "20991227T110021"),
        ("s4_pose", "20991227T110022"),
        ("s5_blob", "20991227T110023"),
    ),
)
def test_same_size_preserved_mtime_upstream_cannot_publish_s7(
    production_session: Path, key: str, timestamp: str
) -> None:
    warm_s7_s8_discovery(production_session)
    target = session_paths(production_session)[key]
    with restored(target):
        same_size_preserved_mtime(target)
        _assert_s7_rejected(production_session, timestamp)


def test_modified_model_and_feature_spec_cannot_publish_s7(
    production_session: Path,
) -> None:
    warm_s7_s8_discovery(production_session)
    paths = session_paths(production_session)
    with restored(paths["model"]):
        same_size_preserved_mtime(paths["model"])
        _assert_s7_rejected(production_session, "20991227T110003")
    with restored(paths["feature_spec"]):
        paths["feature_spec"].write_text("{not-valid-json", encoding="utf-8")
        _assert_s7_rejected(production_session, "20991227T110004")


def test_s6_replacement_between_hash_and_consumption_cannot_publish_s7(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    original = feat.read_bytes()
    swapped = {"done": False}

    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot

    def _consume(self: AuthoritativeEvidenceScope, resolved: Path) -> Any:
        snapshot = real_consume(self, resolved)
        if resolved == feat.resolve() and not swapped["done"]:
            feat.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
            swapped["done"] = True
        return snapshot

    with restored(feat), patch(
        "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
        _consume,
    ):
        _assert_s7_rejected(production_session, "20991227T110005")
        assert swapped["done"]


def test_model_replacement_between_hash_and_load_cannot_publish_s7(
    production_session: Path,
) -> None:
    model = session_paths(production_session)["model"]
    original = model.read_bytes()
    swapped = {"done": False}
    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot

    def _consume(self: AuthoritativeEvidenceScope, resolved: Path) -> Any:
        snapshot = real_consume(self, resolved)
        if resolved == model.resolve() and not swapped["done"]:
            model.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
            swapped["done"] = True
        return snapshot

    with restored(model), patch(
        "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
        _consume,
    ):
        _assert_s7_rejected(production_session, "20991227T110006")


def test_s7_mid_run_s3_supersession_cannot_publish(production_session: Path) -> None:
    paths = session_paths(production_session)

    def _supersede_on_inference(progress: Any) -> None:
        if getattr(progress, "phase", None) == "running_detector_inference":
            supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        with pytest.raises(PublicationError):
            _publish(
                production_session,
                "20991227T110016",
                progress_callback=_supersede_on_inference,
            )
        assert not s7_newly_eligible(production_session, "20991227T110016")
        cleanup_run(s7_run_dir(production_session, "20991227T110016"))


def test_mutation_between_s7_execution_and_publication_fails_closed(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]

    def _mutate_on_revalidate(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            same_size_preserved_mtime(feat)

    with restored(feat):
        with pytest.raises(PublicationError):
            _publish(
                production_session,
                "20991227T110007",
                progress_callback=_mutate_on_revalidate,
            )
        assert not s7_newly_eligible(production_session, "20991227T110007")
        cleanup_run(s7_run_dir(production_session, "20991227T110007"))


def test_s7_replacement_restored_before_publication_can_succeed(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    original = feat.read_bytes()
    stat = feat.stat()
    mutated = {"done": False}

    def _swap_then_restore(progress: Any) -> None:
        phase = getattr(progress, "phase", None)
        if phase == "running_detector_inference" and not mutated["done"]:
            feat.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
            mutated["done"] = True
        if phase == "revalidating_sources" and mutated["done"]:
            feat.write_bytes(original)
            feat.touch()
            import os

            os.utime(feat, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    try:
        result = _publish(
            production_session,
            "20991227T110008",
            progress_callback=_swap_then_restore,
        )
        assert result.success
        assert s7_newly_eligible(production_session, "20991227T110008")
        meta = json.loads(result.run_meta_path.read_text(encoding="utf-8"))
        assert meta["source_s6"]["run_id"] == S6_ID
        assert meta["source_s6"]["dyadic_features_sha256"]
    finally:
        feat.write_bytes(original)
        import os

        os.utime(feat, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        cleanup_run(s7_run_dir(production_session, "20991227T110008"))


def test_s7_failure_cleanup_repair_and_retry(production_session: Path) -> None:
    feat = session_paths(production_session)["s6_feat"]
    hidden = hide_file(feat)
    try:
        _assert_s7_rejected(production_session, "20991227T110009")
    finally:
        restore_hidden(feat, hidden)
    result = _publish(production_session, "20991227T110010")
    try:
        assert result.success
        assert s7_newly_eligible(production_session, "20991227T110010")
    finally:
        cleanup_run(result.run_dir)


def test_s7_cancellation_during_validation_and_computation(
    production_session: Path,
) -> None:
    with pytest.raises(BehavioralInferenceCancelledError):
        _publish(
            production_session,
            "20991227T110011",
            cancellation_requested=lambda: True,
        )
    assert not s7_newly_eligible(production_session, "20991227T110011")
    cleanup_run(s7_run_dir(production_session, "20991227T110011"))

    calls = {"n": 0}

    def _cancel_after_start() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(BehavioralInferenceCancelledError):
        _publish(
            production_session,
            "20991227T110012",
            cancellation_requested=_cancel_after_start,
        )
    assert not s7_newly_eligible(production_session, "20991227T110012")
    cleanup_run(s7_run_dir(production_session, "20991227T110012"))


def test_s7_gui_without_refresh_cannot_publish_after_supersession(
    production_session: Path,
) -> None:
    clear_validation_memo()
    clear_digest_cache()
    controller = BehavioralInferenceController()
    controller.set_session(production_session)
    controller.update_settings(
        BehavioralInferenceUiSettings(
            parity_mode="legacy_parity",
            model_registry_root=session_models(production_session),
            selected_detectors_dyadic=("nose_to_nose",),
            selected_detectors_focal=("approach",),
            working_thresholds=dict(DEFAULT_WORKING_THRESHOLDS),
        )
    )
    warm_s7_s8_discovery(production_session)
    paths = session_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        timestamp = "20991227T110013"
        try:
            request, _identity = controller.build_request(timestamp=timestamp)
        except BehavioralInferenceUiError:
            assert not s7_newly_eligible(production_session, timestamp)
            return
        with pytest.raises(
            (PublicationError, BehavioralInferenceUiError, CombinedFeaturesError)
        ):
            controller.execute_request(request)
        assert not s7_newly_eligible(production_session, timestamp)
        cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_concurrent_discovery_does_not_authorize_stale_publication(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    errors: list[BaseException] = []

    def _discover() -> None:
        try:
            is_s6_run_eligible_for_downstream(paths["s6_dir"])
            is_s7_run_eligible_for_downstream(paths["s7_dir"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    warm_s7_s8_discovery(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        worker = threading.Thread(target=_discover)
        worker.start()
        try:
            _assert_s7_rejected(production_session, "20991227T110014")
        finally:
            worker.join(timeout=30)
        assert not errors


def test_s7_direct_runner_records_current_source_identity(
    production_session: Path,
) -> None:
    result = _publish(production_session, "20991227T110015")
    try:
        assert result.success
        meta = json.loads(result.run_meta_path.read_text(encoding="utf-8"))
        paths = session_paths(production_session)
        assert meta["source_s6"]["run_id"] == S6_ID
        historical = json.loads(
            (paths["s7_dir"] / "run_meta.json").read_text(encoding="utf-8")
        )
        assert (
            meta["source_s6"]["dyadic_features_sha256"]
            == historical["source_s6"]["dyadic_features_sha256"]
        )
        preds = pd.read_parquet(result.predictions_path)
        hist = pd.read_parquet(paths["s7_dir"] / "predictions.parquet")
        assert len(preds) == len(hist)
        assert list(preds["detector_name"].unique()) == list(
            hist["detector_name"].unique()
        ) or set(preds["detector_name"]) == set(hist["detector_name"])
        assert result.source_s6_run_id == S6_ID
    finally:
        cleanup_run(result.run_dir)


S7_SCIENCE = (
    "predictions.parquet",
    "specialist_predictions.parquet",
    "dyadic_predictions_wide.parquet",
    "focal_predictions_wide.parquet",
    "qc.json",
    "model_manifest.json",
)


def _assert_s7_unpublished(
    session: Path,
    timestamp: str,
    *,
    runner_error: BaseException | None,
    result: Any | None = None,
    status: str = "failed",
    leftovers: tuple[str, ...] = (),
) -> None:
    run_dir = s7_run_dir(session, timestamp)
    if result is not None:
        assert result.success is False
        assert result.status not in {"completed", "completed_with_warnings"}
    else:
        assert runner_error is not None
    assert published_status(run_dir) == status
    assert not s7_newly_eligible(session, timestamp)
    assert not s7_fresh_authoritative_eligible(run_dir)
    assert s7_discovery_classification(session, timestamp) == "failed_or_incomplete"
    remaining = tuple(name for name in S7_SCIENCE if (run_dir / name).exists())
    assert remaining == leftovers
    historical = session_paths(session)["s7_dir"]
    assert historical.is_dir()
    assert (historical / "predictions.parquet").is_file()


def test_s7_s3_supersession_during_artifact_writing_cannot_publish(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    timestamp = "20991227T111001"
    observed: dict[str, Any] = {}

    def _observe_then_supersede(progress: Any) -> None:
        if getattr(progress, "phase", None) != "writing_artifacts" or observed:
            return
        run_dir = s7_run_dir(production_session, timestamp)
        observed["status"] = published_status(run_dir)
        observed["eligible"] = s7_newly_eligible(production_session, timestamp)
        observed["fresh"] = s7_fresh_authoritative_eligible(run_dir)
        observed["classification"] = s7_discovery_classification(
            production_session, timestamp
        )
        supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        error: BaseException | None = None
        try:
            _publish(
                production_session,
                timestamp,
                progress_callback=_observe_then_supersede,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        assert observed["status"] == "running"
        assert observed["eligible"] is False
        assert observed["fresh"] is False
        assert observed["classification"] == "failed_or_incomplete"
        _assert_s7_unpublished(production_session, timestamp, runner_error=error)
        cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_s3_supersession_after_writing_before_completion_cannot_publish(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    timestamp = "20991227T111002"

    def _supersede_after_write(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        error: BaseException | None = None
        try:
            _publish(
                production_session,
                timestamp,
                progress_callback=_supersede_after_write,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        _assert_s7_unpublished(production_session, timestamp, runner_error=error)
        run_dir = s7_run_dir(production_session, timestamp)
        assert not (run_dir / "predictions.parquet").exists()
        cleanup_run(run_dir)


def test_s7_same_size_s6_replacement_during_publication_cannot_publish(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    timestamp = "20991227T111003"

    def _replace_after_write(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            same_size_preserved_mtime(feat)

    with restored(feat):
        error: BaseException | None = None
        try:
            _publish(
                production_session,
                timestamp,
                progress_callback=_replace_after_write,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        _assert_s7_unpublished(production_session, timestamp, runner_error=error)
        cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_model_and_feature_spec_drift_during_publication_cannot_publish(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    timestamp_model = "20991227T111004"
    timestamp_spec = "20991227T111005"

    def _mutate_model(progress: Any) -> None:
        if getattr(progress, "phase", None) == "writing_artifacts":
            same_size_preserved_mtime(paths["model"])

    def _mutate_spec(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            paths["feature_spec"].write_text("{not-valid-json", encoding="utf-8")

    with restored(paths["model"]):
        error: BaseException | None = None
        try:
            _publish(
                production_session,
                timestamp_model,
                progress_callback=_mutate_model,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        _assert_s7_unpublished(
            production_session, timestamp_model, runner_error=error
        )
        cleanup_run(s7_run_dir(production_session, timestamp_model))

    with restored(paths["feature_spec"]):
        error = None
        try:
            _publish(
                production_session,
                timestamp_spec,
                progress_callback=_mutate_spec,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        _assert_s7_unpublished(
            production_session, timestamp_spec, runner_error=error
        )
        cleanup_run(s7_run_dir(production_session, timestamp_spec))


def test_s7_source_invalidation_at_latest_pre_seal_point_cannot_publish(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    timestamp = "20991227T111006"
    seen = {"revalidate": False, "completed_before_seal": False}

    def _invalidate_at_revalidate(progress: Any) -> None:
        phase = getattr(progress, "phase", None)
        if phase == "completed":
            seen["completed_before_seal"] = published_status(
                s7_run_dir(production_session, timestamp)
            ) not in {"completed", "completed_with_warnings"}
        if phase == "revalidating_sources":
            seen["revalidate"] = True
            same_size_preserved_mtime(feat)

    with restored(feat):
        error: BaseException | None = None
        try:
            _publish(
                production_session,
                timestamp,
                progress_callback=_invalidate_at_revalidate,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        assert seen["revalidate"] is True
        assert seen["completed_before_seal"] is False
        _assert_s7_unpublished(production_session, timestamp, runner_error=error)
        cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_successful_publication_notifies_only_after_durable_seal(
    production_session: Path,
) -> None:
    timestamp = "20991227T111007"
    phases: list[str] = []
    sealed_when_completed: dict[str, Any] = {}

    def _progress(progress: Any) -> None:
        phase = str(getattr(progress, "phase", ""))
        phases.append(phase)
        if phase == "completed":
            run_dir = s7_run_dir(production_session, timestamp)
            sealed_when_completed["status"] = published_status(run_dir)
            sealed_when_completed["eligible"] = s7_fresh_authoritative_eligible(run_dir)

    result = _publish(production_session, timestamp, progress_callback=_progress)
    try:
        assert result.success
        assert phases.index("writing_artifacts") < phases.index("revalidating_sources")
        assert phases.index("revalidating_sources") < phases.index("completed")
        assert sealed_when_completed["status"] in {
            "completed",
            "completed_with_warnings",
        }
        assert sealed_when_completed["eligible"] is True
        assert s7_newly_eligible(production_session, timestamp)
        assert s7_discovery_classification(production_session, timestamp) in {
            "eligible",
            "completed_with_warnings",
        }
        historical = json.loads(
            (session_paths(production_session)["s7_dir"] / "run_meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert historical["run_id"] == S7_ID
    finally:
        cleanup_run(result.run_dir)


def test_s7_completion_callback_failure_does_not_unpublish(
    production_session: Path,
) -> None:
    timestamp = "20991227T111008"

    def _raise_on_completed(progress: Any) -> None:
        if getattr(progress, "phase", None) == "completed":
            raise RuntimeError("completion callback failed")

    result = _publish(
        production_session, timestamp, progress_callback=_raise_on_completed
    )
    try:
        assert result.success
        assert published_status(result.run_dir) in {
            "completed",
            "completed_with_warnings",
        }
        assert result.predictions_path is not None
        assert result.predictions_path.is_file()
        assert s7_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s7_final_revalidation_cleanup_failure_does_not_report_success(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    timestamp = "20991227T111009"

    def _invalidate(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            same_size_preserved_mtime(feat)

    real_unlink = Path.unlink

    def _locked(self: Path, missing_ok: bool = False) -> None:
        if self.name == "predictions.parquet":
            raise PermissionError("file is locked")
        real_unlink(self, missing_ok=missing_ok)

    with restored(feat), patch.object(Path, "unlink", _locked):
        error: BaseException | None = None
        result = None
        try:
            result = _publish(
                production_session,
                timestamp,
                progress_callback=_invalidate,
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        assert "could not be removed: predictions.parquet" in str(error)
        _assert_s7_unpublished(
            production_session,
            timestamp,
            runner_error=error,
            result=result,
            leftovers=("predictions.parquet",),
        )
        cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_cancellation_immediately_before_publication(
    production_session: Path,
) -> None:
    timestamp = "20991227T111010"
    state = {"qc": False, "publication": False}

    def _progress(progress: Any) -> None:
        if getattr(progress, "phase", None) == "computing_qc":
            state["qc"] = True

    def _cancel() -> bool:
        return bool(state["qc"] and not state["publication"])

    def _publication_started() -> None:
        state["publication"] = True

    with pytest.raises(BehavioralInferenceCancelledError):
        _publish(
            production_session,
            timestamp,
            progress_callback=_progress,
            cancellation_requested=_cancel,
            publication_started=_publication_started,
        )
    assert state["publication"] is False
    _assert_s7_unpublished(
        production_session,
        timestamp,
        runner_error=BehavioralInferenceCancelledError("canceled"),
        status="canceled",
    )
    cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_late_cancellation_after_publication_starts_still_completes(
    production_session: Path,
) -> None:
    timestamp = "20991227T111011"
    state = {"publication": False}

    def _cancel() -> bool:
        return bool(state["publication"])

    def _publication_started() -> None:
        state["publication"] = True

    result = _publish(
        production_session,
        timestamp,
        cancellation_requested=_cancel,
        publication_started=_publication_started,
    )
    try:
        assert state["publication"] is True
        assert result.success
        assert published_status(result.run_dir) in {
            "completed",
            "completed_with_warnings",
        }
        assert s7_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s7_staged_artifacts_are_not_discoverable(production_session: Path) -> None:
    from behavioral_inference.run_discovery import find_latest_eligible_s7_run

    timestamp = "20991227T111012"
    observed: dict[str, Any] = {}

    def _observe(progress: Any) -> None:
        if getattr(progress, "phase", None) != "revalidating_sources":
            return
        run_dir = s7_run_dir(production_session, timestamp)
        observed["staged"] = all((run_dir / name).is_file() for name in S7_SCIENCE)
        observed["status"] = published_status(run_dir)
        observed["eligible"] = s7_newly_eligible(production_session, timestamp)
        observed["fresh"] = s7_fresh_authoritative_eligible(run_dir)
        observed["classification"] = s7_discovery_classification(
            production_session, timestamp
        )
        latest = find_latest_eligible_s7_run(production_session)
        observed["latest"] = latest.run_id if latest is not None else None

    result = _publish(production_session, timestamp, progress_callback=_observe)
    try:
        assert observed["staged"] is True
        assert observed["status"] == "running"
        assert observed["eligible"] is False
        assert observed["fresh"] is False
        assert observed["classification"] == "failed_or_incomplete"
        assert observed["latest"] != result.run_id
        assert s7_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s7_relinked_s6_lineage_cannot_publish(production_session: Path) -> None:
    import behavioral_inference.runner as runner_mod

    timestamp = "20991227T111013"
    state = {"staged": False}
    real_validate = runner_mod.validate_s6_run_for_downstream

    def _validate(run_dir: Any) -> dict[str, Any]:
        info = dict(real_validate(run_dir))
        if state["staged"]:
            info["s4_run_dir"] = Path(info["s4_run_dir"]).with_name("other_s4_run")
        return info

    def _progress(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            state["staged"] = True

    with (
        patch.object(runner_mod, "validate_s6_run_for_downstream", _validate),
        pytest.raises(PublicationError, match="s4_run_dir changed"),
    ):
        _publish(production_session, timestamp, progress_callback=_progress)
    _assert_s7_unpublished(
        production_session, timestamp, runner_error=PublicationError("relinked")
    )
    cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_seal_write_failure_is_failed_and_cleaned(production_session: Path) -> None:
    import behavioral_inference.runner as runner_mod

    timestamp = "20991227T111014"
    phases: list[str] = []
    real_write = runner_mod._write_json

    def _write(path: Path, payload: Any) -> None:
        if path.name == "run_meta.json" and str(payload["status"]).startswith("completed"):
            path.write_text("{", encoding="utf-8")
            raise OSError("disk full")
        real_write(path, payload)

    with (
        patch.object(runner_mod, "_write_json", _write),
        pytest.raises(PublicationError, match="could not be sealed: disk full"),
    ):
        _publish(
            production_session,
            timestamp,
            progress_callback=lambda event: phases.append(str(event.phase)),
        )
    assert "completed" not in phases
    _assert_s7_unpublished(
        production_session, timestamp, runner_error=PublicationError("seal")
    )
    cleanup_run(s7_run_dir(production_session, timestamp))


def test_s7_companion_record_failure_keeps_sealed_result(
    production_session: Path,
) -> None:
    timestamp = "20991227T111015"
    with patch(
        "behavioral_inference.runner._write_processing_log",
        side_effect=OSError("log locked"),
    ):
        result = _publish(production_session, timestamp)
    try:
        assert result.success
        assert any("log locked" in warning for warning in result.warnings)
        assert s7_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)
