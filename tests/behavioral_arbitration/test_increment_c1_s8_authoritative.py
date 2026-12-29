"""Increment C.1: S8 authoritative execution and publication."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from behavioral_arbitration.contracts import BehavioralArbitrationCancelledError
from behavioral_arbitration.runner import (
    BehavioralArbitrationRequest,
    run_behavioral_arbitration_publication,
)
from behavioral_inference.runner import is_s7_run_eligible_for_downstream
from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from tests.ui._increment_c1_support import (
    S6_ID,
    S7_ID,
    S8_ID,
    cleanup_run,
    copy_production_session,
    hide_file,
    lab_sentinels,
    published_status,
    restore_hidden,
    restored,
    s8_discovery_classification,
    s8_fresh_authoritative_eligible,
    s8_newly_eligible,
    s8_run_dir,
    same_size_preserved_mtime,
    session_paths,
    supersede_s3,
    warm_s7_s8_discovery,
)
from tests.ui.test_increment_b_final_safety import _LAB_SESSION
from ui.controllers.behavioral_arbitration_controller import (
    BehavioralArbitrationController,
    BehavioralArbitrationUiError,
)


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = lab_sentinels()
    dest = tmp_path_factory.mktemp("pq5_c1_s8") / "session"
    copy_production_session(dest)
    yield dest
    assert lab_sentinels() == before


def _publish(session: Path, timestamp: str, **kwargs: Any) -> Any:
    paths = session_paths(session)
    return run_behavioral_arbitration_publication(
        BehavioralArbitrationRequest(
            session_root=session,
            s7_run_dir=paths["s7_dir"],
            run_purpose="c1_s8",
            timestamp=timestamp,
        ),
        **kwargs,
    )


def _assert_s8_rejected(session: Path, timestamp: str) -> None:
    result = None
    raised = False
    try:
        result = _publish(session, timestamp)
    except Exception:
        raised = True
    if result is not None:
        assert result.success is False
        assert result.status not in {"completed", "completed_with_warnings"}
    else:
        assert raised
    assert not s8_newly_eligible(session, timestamp)
    status = published_status(s8_run_dir(session, timestamp))
    assert status not in {"completed", "completed_with_warnings"}
    cleanup_run(s8_run_dir(session, timestamp))


def test_warm_cache_s3_supersession_cannot_publish_s8(production_session: Path) -> None:
    warm_s7_s8_discovery(production_session)
    paths = session_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        assert is_s7_run_eligible_for_downstream(paths["s7_dir"])
        _assert_s8_rejected(production_session, "20991227T120001")


def test_missing_s6_features_cannot_publish_s8(production_session: Path) -> None:
    warm_s7_s8_discovery(production_session)
    feat = session_paths(production_session)["s6_feat"]
    hidden = hide_file(feat)
    try:
        _assert_s8_rejected(production_session, "20991227T120002")
    finally:
        restore_hidden(feat, hidden)


@pytest.mark.parametrize(
    ("key", "timestamp"),
    (
        ("s6_feat", "20991227T120021"),
        ("s4_pose", "20991227T120022"),
        ("s5_blob", "20991227T120023"),
        ("s7_pred", "20991227T120024"),
        ("s7_dyadic_wide", "20991227T120025"),
        ("s7_focal_wide", "20991227T120026"),
    ),
)
def test_same_size_preserved_mtime_sources_cannot_publish_s8(
    production_session: Path, key: str, timestamp: str
) -> None:
    warm_s7_s8_discovery(production_session)
    target = session_paths(production_session)[key]
    with restored(target):
        same_size_preserved_mtime(target)
        _assert_s8_rejected(production_session, timestamp)


def test_s8_s6_feature_replacement_between_hash_and_consumption_fails_closed(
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
        _assert_s8_rejected(production_session, "20991227T120015")
        assert swapped["done"]


def test_s8_wide_replacement_between_hash_and_consumption_fails_closed(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_dyadic_wide"]
    original = wide.read_bytes()
    swapped = {"done": False}
    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot

    def _consume(self: AuthoritativeEvidenceScope, resolved: Path) -> Any:
        snapshot = real_consume(self, resolved)
        if resolved == wide.resolve() and not swapped["done"]:
            wide.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
            swapped["done"] = True
        return snapshot

    with restored(wide), patch(
        "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
        _consume,
    ):
        _assert_s8_rejected(production_session, "20991227T120003")
        assert swapped["done"]


def test_mutation_between_s8_execution_and_publication_fails_closed(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_focal_wide"]

    def _mutate_on_qc(progress: Any) -> None:
        if getattr(progress, "phase", None) == "qc":
            same_size_preserved_mtime(wide)

    with restored(wide):
        result = _publish(
            production_session,
            "20991227T120004",
            progress_callback=_mutate_on_qc,
        )
        assert result.success is False
        assert not s8_newly_eligible(production_session, "20991227T120004")
        cleanup_run(s8_run_dir(production_session, "20991227T120004"))


def test_s8_replacement_restored_before_publication_can_succeed(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_dyadic_wide"]
    original = wide.read_bytes()
    stat = wide.stat()
    mutated = {"done": False}

    def _swap_then_restore(progress: Any) -> None:
        phase = getattr(progress, "phase", None)
        if phase == "arbitration" and not mutated["done"]:
            wide.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
            mutated["done"] = True
        if phase == "qc" and mutated["done"]:
            wide.write_bytes(original)
            os.utime(wide, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    try:
        result = _publish(
            production_session,
            "20991227T120005",
            progress_callback=_swap_then_restore,
        )
        assert result.success
        assert s8_newly_eligible(production_session, "20991227T120005")
        meta = json.loads(result.run_meta_path.read_text(encoding="utf-8"))
        assert meta["source_s7"]["run_id"] == S7_ID
        assert meta["source_s6"]["run_id"] == S6_ID
        assert Path(meta["source_s6"]["run_dir"]).resolve() == session_paths(
            production_session
        )["s6_dir"].resolve()
    finally:
        wide.write_bytes(original)
        os.utime(wide, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        cleanup_run(s8_run_dir(production_session, "20991227T120005"))


def test_s8_failure_cleanup_repair_and_retry(production_session: Path) -> None:
    feat = session_paths(production_session)["s6_feat"]
    hidden = hide_file(feat)
    try:
        _assert_s8_rejected(production_session, "20991227T120006")
    finally:
        restore_hidden(feat, hidden)
    result = _publish(production_session, "20991227T120007")
    try:
        assert result.success
        assert s8_newly_eligible(production_session, "20991227T120007")
    finally:
        cleanup_run(result.run_dir)


def test_s8_cancellation_during_validation_and_computation(
    production_session: Path,
) -> None:
    with pytest.raises(BehavioralArbitrationCancelledError):
        _publish(
            production_session,
            "20991227T120008",
            cancellation_requested=lambda: True,
        )
    assert not s8_newly_eligible(production_session, "20991227T120008")
    cleanup_run(s8_run_dir(production_session, "20991227T120008"))

    calls = {"n": 0}

    def _cancel_later() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    try:
        result = _publish(
            production_session,
            "20991227T120009",
            cancellation_requested=_cancel_later,
        )
    except BehavioralArbitrationCancelledError:
        result = None
    if result is not None:
        assert result.success is False
        assert result.status in {"canceled", "failed"}
    assert not s8_newly_eligible(production_session, "20991227T120009")
    cleanup_run(s8_run_dir(production_session, "20991227T120009"))


def test_s8_gui_without_refresh_cannot_publish_after_supersession(
    production_session: Path,
) -> None:
    clear_validation_memo()
    clear_digest_cache()
    controller = BehavioralArbitrationController()
    controller.set_session(production_session)
    warm_s7_s8_discovery(production_session)
    paths = session_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        timestamp = "20991227T120010"
        identity = controller.begin_arbitration_launch(timestamp=timestamp)
        try:
            result = controller.execute_arbitration_launch(identity)
        except BehavioralArbitrationUiError:
            assert not s8_newly_eligible(production_session, timestamp)
            cleanup_run(s8_run_dir(production_session, timestamp))
            return
        assert result.success is False
        assert not s8_newly_eligible(production_session, timestamp)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_concurrent_discovery_does_not_authorize_stale_publication(
    production_session: Path,
) -> None:
    from behavioral_arbitration.intake import assess_s7_for_s8

    paths = session_paths(production_session)
    errors: list[BaseException] = []

    def _discover() -> None:
        try:
            assess_s7_for_s8(production_session, paths["s7_dir"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    warm_s7_s8_discovery(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        worker = threading.Thread(target=_discover)
        worker.start()
        try:
            _assert_s8_rejected(production_session, "20991227T120011")
        finally:
            worker.join(timeout=30)
        assert not errors


def test_s8_preserves_linked_s7_s6_and_consumes_wide_tables(
    production_session: Path,
) -> None:
    result = _publish(production_session, "20991227T120012")
    try:
        assert result.success
        meta = json.loads(result.run_meta_path.read_text(encoding="utf-8"))
        paths = session_paths(production_session)
        historical = json.loads(
            (paths["s8_dir"] / "run_meta.json").read_text(encoding="utf-8")
        )
        assert meta["source_s7"]["run_id"] == S7_ID
        assert meta["source_s6"]["run_id"] == S6_ID
        assert meta["source_s7"]["predictions_sha256"]
        assert meta["source_s7"]["dyadic_wide_sha256"]
        assert meta["source_s7"]["focal_wide_sha256"]
        states = pd.read_parquet(result.behavior_states_path)
        hist_states = pd.read_parquet(paths["s8_dir"] / "behavior_states.parquet")
        assert len(states) == len(hist_states)
        assert set(states["behavior_label"]) == set(hist_states["behavior_label"])
        bouts = pd.read_parquet(result.behavior_bouts_path)
        hist_bouts = pd.read_parquet(paths["s8_dir"] / "behavior_bouts.parquet")
        assert len(bouts) == len(hist_bouts)
        assert historical["source_s7"]["run_id"] == S7_ID
    finally:
        cleanup_run(result.run_dir)


def test_modified_canonical_predictions_during_s8_cannot_publish(
    production_session: Path,
) -> None:
    pred = session_paths(production_session)["s7_pred"]

    def _mutate_on_qc(progress: Any) -> None:
        if getattr(progress, "phase", None) == "qc":
            same_size_preserved_mtime(pred)

    with restored(pred):
        result = _publish(
            production_session,
            "20991227T120014",
            progress_callback=_mutate_on_qc,
        )
        assert result.success is False
        assert not s8_newly_eligible(production_session, "20991227T120014")
        cleanup_run(s8_run_dir(production_session, "20991227T120014"))


def test_s8_mid_run_s3_supersession_cannot_publish(production_session: Path) -> None:
    paths = session_paths(production_session)

    def _supersede_on_states(progress: Any) -> None:
        if getattr(progress, "phase", None) == "states":
            supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        result = _publish(
            production_session,
            "20991227T120013",
            progress_callback=_supersede_on_states,
        )
        assert result.success is False
        assert not s8_newly_eligible(production_session, "20991227T120013")
        cleanup_run(s8_run_dir(production_session, "20991227T120013"))


def _assert_s8_unpublished(
    session: Path,
    timestamp: str,
    result: Any | None,
    runner_error: BaseException | None,
    *,
    status: str = "failed",
    leftovers: tuple[str, ...] = (),
) -> None:
    run_dir = s8_run_dir(session, timestamp)
    if result is not None:
        assert result.success is False
        assert result.status not in {"completed", "completed_with_warnings"}
    elif runner_error is None:
        raise AssertionError("S8 publication neither failed nor returned a result")
    assert published_status(run_dir) == status
    assert not s8_newly_eligible(session, timestamp)
    assert not s8_fresh_authoritative_eligible(run_dir)
    assert s8_discovery_classification(session, timestamp) == "failed_or_incomplete"
    science = (
        "behavior_states.parquet",
        "behavior_bouts.parquet",
        "arbitration_diagnostics.parquet",
        "qc.json",
    )
    assert tuple(name for name in science if (run_dir / name).exists()) == leftovers
    historical = session_paths(session)["s8_dir"]
    assert historical.is_dir()
    assert (historical / "behavior_states.parquet").is_file()
    assert json.loads((historical / "run_meta.json").read_text(encoding="utf-8"))[
        "run_id"
    ] == S8_ID


def _publish_s8_capturing(
    session: Path, timestamp: str, **kwargs: Any
) -> tuple[Any | None, BaseException | None]:
    try:
        return _publish(session, timestamp, **kwargs), None
    except Exception as exc:  # noqa: BLE001
        return None, exc


def test_s8_s3_supersession_during_artifact_writing_cannot_publish(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    timestamp = "20991227T121001"
    observed: dict[str, Any] = {}

    def _observe_then_supersede(progress: Any) -> None:
        if getattr(progress, "phase", None) != "publish" or observed:
            return
        run_dir = s8_run_dir(production_session, timestamp)
        observed["status"] = published_status(run_dir)
        observed["eligible"] = s8_newly_eligible(production_session, timestamp)
        observed["fresh"] = s8_fresh_authoritative_eligible(run_dir)
        observed["classification"] = s8_discovery_classification(
            production_session, timestamp
        )
        supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_observe_then_supersede,
        )
        assert observed["status"] == "running"
        assert observed["eligible"] is False
        assert observed["fresh"] is False
        assert observed["classification"] == "failed_or_incomplete"
        _assert_s8_unpublished(production_session, timestamp, result, error)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_s3_supersession_after_writing_before_completion_cannot_publish(
    production_session: Path,
) -> None:
    paths = session_paths(production_session)
    timestamp = "20991227T121002"

    def _supersede_after_write(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            supersede_s3(paths["s3_meta"])

    with restored(paths["s3_meta"]):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_supersede_after_write,
        )
        _assert_s8_unpublished(production_session, timestamp, result, error)
        run_dir = s8_run_dir(production_session, timestamp)
        assert not (run_dir / "behavior_states.parquet").exists()
        cleanup_run(run_dir)


def test_s8_same_size_s6_replacement_during_publication_cannot_publish(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    timestamp = "20991227T121003"

    def _replace_after_write(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            same_size_preserved_mtime(feat)

    with restored(feat):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_replace_after_write,
        )
        _assert_s8_unpublished(production_session, timestamp, result, error)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_wide_table_replacement_during_publication_cannot_publish(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_dyadic_wide"]
    timestamp = "20991227T121004"

    def _replace_during_publish(progress: Any) -> None:
        if getattr(progress, "phase", None) == "publish":
            same_size_preserved_mtime(wide)

    with restored(wide):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_replace_during_publish,
        )
        _assert_s8_unpublished(production_session, timestamp, result, error)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_source_invalidation_at_latest_pre_seal_point_cannot_publish(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_focal_wide"]
    timestamp = "20991227T121005"
    seen = {"revalidate": False}

    def _invalidate_at_revalidate(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            seen["revalidate"] = True
            same_size_preserved_mtime(wide)

    with restored(wide):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_invalidate_at_revalidate,
        )
        assert seen["revalidate"] is True
        _assert_s8_unpublished(production_session, timestamp, result, error)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_successful_publication_notifies_only_after_durable_seal(
    production_session: Path,
) -> None:
    timestamp = "20991227T121006"
    phases: list[str] = []
    sealed_when_complete: dict[str, Any] = {}

    def _progress(progress: Any) -> None:
        phase = str(getattr(progress, "phase", ""))
        phases.append(phase)
        if phase == "complete":
            run_dir = s8_run_dir(production_session, timestamp)
            sealed_when_complete["status"] = published_status(run_dir)
            sealed_when_complete["eligible"] = s8_fresh_authoritative_eligible(run_dir)

    result = _publish(production_session, timestamp, progress_callback=_progress)
    try:
        assert result.success
        assert phases.index("publish") < phases.index("revalidating_sources")
        assert phases.index("revalidating_sources") < phases.index("complete")
        assert sealed_when_complete["status"] in {
            "completed",
            "completed_with_warnings",
        }
        assert sealed_when_complete["eligible"] is True
        assert s8_newly_eligible(production_session, timestamp)
        assert s8_discovery_classification(production_session, timestamp) in {
            "eligible",
            "completed_with_warnings",
        }
        historical = json.loads(
            (session_paths(production_session)["s8_dir"] / "run_meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert historical["run_id"] == S8_ID
    finally:
        cleanup_run(result.run_dir)


def test_s8_completion_callback_failure_does_not_unpublish(
    production_session: Path,
) -> None:
    timestamp = "20991227T121007"

    def _raise_on_complete(progress: Any) -> None:
        if getattr(progress, "phase", None) == "complete":
            raise RuntimeError("completion callback failed")

    result = _publish(
        production_session, timestamp, progress_callback=_raise_on_complete
    )
    try:
        assert result.success
        assert published_status(result.run_dir) in {
            "completed",
            "completed_with_warnings",
        }
        assert result.behavior_states_path is not None
        assert result.behavior_states_path.is_file()
        assert s8_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s8_final_revalidation_cleanup_failure_does_not_report_success(
    production_session: Path,
) -> None:
    feat = session_paths(production_session)["s6_feat"]
    timestamp = "20991227T121008"

    def _invalidate(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            same_size_preserved_mtime(feat)

    real_unlink = Path.unlink

    def _locked(self: Path, missing_ok: bool = False) -> None:
        if self.name == "behavior_states.parquet":
            raise PermissionError("file is locked")
        real_unlink(self, missing_ok=missing_ok)

    with restored(feat), patch.object(Path, "unlink", _locked):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=_invalidate,
        )
        assert result is not None
        assert "could not be removed: behavior_states.parquet" in str(
            result.error_message
        )
        _assert_s8_unpublished(
            production_session,
            timestamp,
            result,
            error,
            leftovers=("behavior_states.parquet",),
        )
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_cancellation_immediately_before_publication(
    production_session: Path,
) -> None:
    timestamp = "20991227T121009"
    state = {"qc": False, "publication": False}

    def _progress(progress: Any) -> None:
        if getattr(progress, "phase", None) == "qc":
            state["qc"] = True

    def _cancel() -> bool:
        return bool(state["qc"] and not state["publication"])

    def _publication_started() -> None:
        state["publication"] = True

    result, error = _publish_s8_capturing(
        production_session,
        timestamp,
        progress_callback=_progress,
        cancellation_requested=_cancel,
        publication_started=_publication_started,
    )
    assert state["publication"] is False
    assert isinstance(error, BehavioralArbitrationCancelledError) or (
        result is not None and result.status == "canceled"
    )
    _assert_s8_unpublished(
        production_session, timestamp, result, error, status="canceled"
    )
    cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_late_cancellation_after_publication_starts_still_completes(
    production_session: Path,
) -> None:
    timestamp = "20991227T121010"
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
        assert s8_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s8_staged_artifacts_are_not_discoverable(production_session: Path) -> None:
    from behavioral_arbitration.run_discovery import find_latest_eligible_s8_run

    timestamp = "20991227T121011"
    observed: dict[str, Any] = {}

    def _observe(progress: Any) -> None:
        if getattr(progress, "phase", None) != "revalidating_sources":
            return
        run_dir = s8_run_dir(production_session, timestamp)
        observed["staged"] = all(
            (run_dir / name).is_file()
            for name in ("behavior_states.parquet", "behavior_bouts.parquet", "qc.json")
        )
        observed["status"] = published_status(run_dir)
        observed["eligible"] = s8_newly_eligible(production_session, timestamp)
        observed["fresh"] = s8_fresh_authoritative_eligible(run_dir)
        observed["classification"] = s8_discovery_classification(
            production_session, timestamp
        )
        latest = find_latest_eligible_s8_run(production_session)
        observed["latest"] = latest.run_id if latest is not None else None

    result = _publish(production_session, timestamp, progress_callback=_observe)
    try:
        assert observed["staged"] is True
        assert observed["status"] == "running"
        assert observed["eligible"] is False
        assert observed["fresh"] is False
        assert observed["classification"] == "failed_or_incomplete"
        assert observed["latest"] != result.run_id
        assert s8_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s8_wide_table_deleted_during_publication_cannot_publish(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_dyadic_wide"]
    timestamp = "20991227T121012"
    hidden: list[Path] = []

    def _delete(progress: Any) -> None:
        if getattr(progress, "phase", None) == "revalidating_sources":
            hidden.append(hide_file(wide))

    try:
        result, error = _publish_s8_capturing(
            production_session, timestamp, progress_callback=_delete
        )
        assert result is not None and "disappeared" in str(result.error_message)
        _assert_s8_unpublished(production_session, timestamp, result, error)
    finally:
        for path in hidden:
            restore_hidden(wide, path)
        cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_seal_write_failure_is_failed_and_cleaned(production_session: Path) -> None:
    import behavioral_arbitration.runner as runner_mod

    timestamp = "20991227T121013"
    phases: list[str] = []
    real_write = runner_mod._write_json

    def _write(path: Path, payload: Any) -> None:
        if path.name == "run_meta.json" and str(payload["status"]).startswith("completed"):
            path.write_text("{", encoding="utf-8")
            raise OSError("disk full")
        real_write(path, payload)

    with patch.object(runner_mod, "_write_json", _write):
        result, error = _publish_s8_capturing(
            production_session,
            timestamp,
            progress_callback=lambda event: phases.append(str(event.phase)),
        )
    assert result is None and "could not be sealed: disk full" in str(error)
    assert "complete" not in phases
    _assert_s8_unpublished(production_session, timestamp, result, error)
    cleanup_run(s8_run_dir(production_session, timestamp))


def test_s8_companion_record_failure_keeps_sealed_result(
    production_session: Path,
) -> None:
    timestamp = "20991227T121014"
    with patch(
        "behavioral_arbitration.runner._write_processing_log",
        side_effect=OSError("log locked"),
    ):
        result = _publish(production_session, timestamp)
    try:
        assert result.success
        assert any("log locked" in warning for warning in result.warnings)
        assert s8_fresh_authoritative_eligible(result.run_dir)
    finally:
        cleanup_run(result.run_dir)


def test_s8_failed_callback_error_still_persists_failed_status(
    production_session: Path,
) -> None:
    wide = session_paths(production_session)["s7_focal_wide"]
    timestamp = "20991227T121015"

    def _progress(progress: Any) -> None:
        phase = getattr(progress, "phase", None)
        if phase == "revalidating_sources":
            same_size_preserved_mtime(wide)
        if phase == "failed":
            raise RuntimeError("failure callback failed")

    with restored(wide):
        result, error = _publish_s8_capturing(
            production_session, timestamp, progress_callback=_progress
        )
        assert error is None
        _assert_s8_unpublished(production_session, timestamp, result, error)
        cleanup_run(s8_run_dir(production_session, timestamp))
