"""Increment B.3: safe authoritative reuse and S9 validation optimization."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from tests.ui.test_increment_b1_authoritative_validation import (
    _LAB_SESSION,
    _S8_ID,
    _append_byte,
    _eligible_published,
    _lab_sentinels,
    _package_dir,
    _paths,
    _ready_controller,
    _restored,
    _rewrite_session_paths,
    _same_size_preserved_mtime,
)

from combined_features.runner import validate_s6_run_for_downstream
from project.file_digest import clear_digest_cache
from project.operation_validation import SourceConsistencyError
from project.validation_memo import clear_validation_memo
from project.validation_policy import (
    authoritative_validation_scope,
    current_authoritative_scope,
)
from results_packaging.contracts import IntakeError
from results_packaging.eligibility import validate_s8_source_for_packaging
from results_packaging.publication import run_results_packaging_publication
from results_packaging.runner import ResultsPackagingRequest, run_results_packaging_sprint2
from ui.controllers.results_packaging_controller import (
    PACKAGING_PENDING,
    PACKAGING_VALIDATED,
    ResultsPackagingController,
    ResultsPackagingUiError,
    ResultsPackagingUiSettings,
)


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = _lab_sentinels()
    dest = tmp_path_factory.mktemp("pq5_incb3_prod") / "session"
    shutil.copytree(_LAB_SESSION, dest)
    _rewrite_session_paths(dest, _LAB_SESSION)
    yield dest
    assert _lab_sentinels() == before


def _count_s6(session: Path) -> tuple[Any, dict[str, int]]:
    calls = {"n": 0}
    real = validate_s6_run_for_downstream

    def counted(path: Path | str) -> dict[str, Any]:
        calls["n"] += 1
        return real(path)

    return counted, calls


def test_repeated_identical_validation_reuses_inside_one_scope(
    production_session: Path,
) -> None:
    counted, calls = _count_s6(production_session)
    s8_dir = production_session / "behavioral_arbitration" / _S8_ID
    with patch(
        "combined_features.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ), patch(
        "behavioral_arbitration.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ), patch(
        "behavioral_inference.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ), authoritative_validation_scope():
        first = validate_s8_source_for_packaging(
            production_session, s8_run_dir=s8_dir
        )
        after_first = calls["n"]
        second = validate_s8_source_for_packaging(
            production_session, s8_run_dir=s8_dir
        )
    assert first.s8_eligible and second.s8_eligible
    assert after_first >= 1
    assert calls["n"] == after_first


def test_successive_authoritative_scopes_do_not_share_evidence(
    production_session: Path,
) -> None:
    counted, calls = _count_s6(production_session)
    s8_dir = production_session / "behavioral_arbitration" / _S8_ID
    with patch(
        "combined_features.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ), patch(
        "behavioral_arbitration.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ), patch(
        "behavioral_inference.runner.validate_s6_run_for_downstream",
        side_effect=counted,
    ):
        with authoritative_validation_scope():
            validate_s8_source_for_packaging(production_session, s8_run_dir=s8_dir)
        first = calls["n"]
        with authoritative_validation_scope():
            validate_s8_source_for_packaging(production_session, s8_run_dir=s8_dir)
    assert first >= 1
    assert calls["n"] >= first * 2


def test_concurrent_authoritative_validations_are_isolated(
    production_session: Path,
) -> None:
    s8_dir = production_session / "behavioral_arbitration" / _S8_ID
    errors: list[BaseException] = []
    results: list[bool] = []

    def worker() -> None:
        try:
            with authoritative_validation_scope():
                result = validate_s8_source_for_packaging(
                    production_session, s8_run_dir=s8_dir
                )
                results.append(bool(result.s8_eligible))
                assert current_authoritative_scope() is not None
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=180)
        assert not thread.is_alive()
    assert errors == []
    assert results == [True, True]


def test_concurrent_discovery_and_authoritative_validation(
    production_session: Path,
) -> None:
    clear_validation_memo()
    clear_digest_cache()
    errors: list[BaseException] = []
    listing_ok = {"value": False}

    def discover() -> None:
        try:
            controller = ResultsPackagingController()
            controller.prepare_session(production_session)
            identity = controller.begin_discovery()
            snapshot = controller.collect_discovery_snapshot(identity)
            listing_ok["value"] = bool(snapshot.s8_options)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=discover)
    worker.start()
    with authoritative_validation_scope():
        result = validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
        )
    worker.join(timeout=180)
    assert not worker.is_alive()
    assert errors == []
    assert listing_ok["value"] is True
    assert result.s8_eligible


def test_nested_fresh_publication_scope_revalidates(
    production_session: Path,
) -> None:
    seen: list[int] = []

    real = validate_s8_source_for_packaging

    def tracking(*args: Any, **kwargs: Any) -> Any:
        scope = current_authoritative_scope()
        seen.append(id(scope) if scope is not None else 0)
        return real(*args, **kwargs)

    request = ResultsPackagingRequest(
        session_root=production_session,
        s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
        timestamp="20991223T600001",
        build_package_tables=True,
    )
    with patch(
        "results_packaging.publication.validate_s8_source_for_packaging",
        side_effect=tracking,
    ):
        result = run_results_packaging_publication(request)
    try:
        assert result.success
        assert len(seen) >= 2
        assert seen[0] != 0
        assert seen[-1] != 0
        assert seen[0] != seen[-1]
    finally:
        published = _package_dir(production_session, "20991223T600001")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_scope_cleanup_on_validation_exception(production_session: Path) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        _append_byte(pred)
        with pytest.raises(IntakeError), authoritative_validation_scope():
            validate_s8_source_for_packaging(
                production_session,
                s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            )
        assert current_authoritative_scope() is None


def test_distinct_settings_are_not_reused(production_session: Path) -> None:
    from results_packaging.eligibility import _validate_s8_source_uncached

    s8_dir = production_session / "behavioral_arbitration" / _S8_ID
    calls = {"n": 0}
    real = _validate_s8_source_uncached

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return real(*args, **kwargs)

    with patch(
        "results_packaging.eligibility._validate_s8_source_uncached",
        side_effect=counted,
    ), authoritative_validation_scope():
        required = validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=s8_dir,
            require_prepared_video=True,
        )
        optional = validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=s8_dir,
            require_prepared_video=False,
        )
        required_again = validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=s8_dir,
            require_prepared_video=True,
        )
    assert required.s8_eligible and optional.s8_eligible and required_again.s8_eligible
    assert calls["n"] == 2


def test_cached_objects_are_protected_from_consumer_mutation(
    production_session: Path,
) -> None:
    s8_dir = production_session / "behavioral_arbitration" / _S8_ID
    with authoritative_validation_scope():
        first = validate_s8_source_for_packaging(
            production_session, s8_run_dir=s8_dir
        )
        original = first.unique_dense_times.iloc[0].copy()
        first.unique_dense_times.iloc[0] = -1
        if isinstance(first.downstream_validation, dict):
            first.downstream_validation["mutated"] = True
        second = validate_s8_source_for_packaging(
            production_session, s8_run_dir=s8_dir
        )
    pd.testing.assert_series_equal(second.unique_dense_times.iloc[0], original)
    assert "mutated" not in second.downstream_validation


def test_source_mutation_during_validation_fails_closed(
    production_session: Path,
) -> None:
    states = _paths(production_session)["s8_states"]
    from project.operation_validation import AuthoritativeEvidenceScope

    real_consume = AuthoritativeEvidenceScope.consume_snapshot

    def mutating_consume(self: Any, path: Path) -> Any:
        if Path(path).resolve() == states.resolve():
            _append_byte(states)
        return real_consume(self, path)

    with _restored(states), authoritative_validation_scope(), patch(
        "project.operation_validation.AuthoritativeEvidenceScope.consume_snapshot",
        mutating_consume,
    ), pytest.raises((IntakeError, SourceConsistencyError)):
        validate_s8_source_for_packaging(
            production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
        )


def test_source_mutation_between_execution_and_publication(
    production_session: Path,
) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        from results_packaging.runner import run_results_packaging_sprint2 as real

        def mutating(request: Any, *args: Any, **kwargs: Any) -> Any:
            pred.write_bytes(pred.read_bytes() + b"\x00")
            return real(request, *args, **kwargs)

        request = ResultsPackagingRequest(
            session_root=production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            timestamp="20991223T600002",
            build_package_tables=True,
        )
        with patch(
            "results_packaging.runner.run_results_packaging_sprint2",
            side_effect=mutating,
        ):
            try:
                result = run_results_packaging_publication(request)
            except Exception:
                result = None
        if result is not None:
            assert not result.success
        assert not _eligible_published(production_session, "20991223T600002")
        published = _package_dir(production_session, "20991223T600002")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_explicit_selection_ignores_unrelated_stale_sibling(
    production_session: Path,
) -> None:
    sibling = production_session / "behavioral_arbitration" / "behavioral_arbitration__corrupt_sibling"
    source = production_session / "behavioral_arbitration" / _S8_ID
    if sibling.exists():
        shutil.rmtree(sibling)
    shutil.copytree(source, sibling)
    try:
        meta_path = sibling / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["run_id"] = sibling.name
        meta["source_s7"]["predictions_sha256"] = "0" * 64
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        (sibling / "behavior_states.parquet").write_bytes(b"not-parquet")
        with authoritative_validation_scope():
            result = validate_s8_source_for_packaging(
                production_session,
                s8_run_dir=source,
            )
        assert result.s8_eligible
        assert result.s8_run_id == _S8_ID
        request = ResultsPackagingRequest(
            session_root=production_session,
            s8_run_dir=source,
            timestamp="20991223T600003",
            build_package_tables=True,
        )
        published = run_results_packaging_publication(request)
        try:
            assert published.success
            assert published.source_s8_run_id == _S8_ID
        finally:
            out = _package_dir(production_session, "20991223T600003")
            if out.exists():
                shutil.rmtree(out, ignore_errors=True)
    finally:
        if sibling.exists():
            shutil.rmtree(sibling, ignore_errors=True)


def test_direct_runner_and_headless_publication_reject_stale_s7(
    production_session: Path,
) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        _ready_controller(production_session, cold=False)
        _same_size_preserved_mtime(pred)
        request = ResultsPackagingRequest(
            session_root=production_session,
            s8_run_dir=production_session / "behavioral_arbitration" / _S8_ID,
            timestamp="20991223T600004",
            build_package_tables=True,
        )
        with pytest.raises(IntakeError):
            run_results_packaging_sprint2(request)
        with pytest.raises(IntakeError):
            run_results_packaging_publication(request)
        assert not _eligible_published(production_session, "20991223T600004")
        published = _package_dir(production_session, "20991223T600004")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_gui_listing_is_usable_before_confirmation(
    production_session: Path,
) -> None:
    clear_validation_memo()
    clear_digest_cache()
    controller = ResultsPackagingController()
    controller.prepare_session(production_session)
    identity = controller.begin_discovery()
    snapshot = controller.collect_discovery_snapshot(identity)
    assert controller.apply_discovery_snapshot(snapshot)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.packaging_validation == PACKAGING_PENDING
    assert not selected.s9_ready
    assert not controller.can_run_packaging()
    assert any(opt.run_id == _S8_ID for opt in controller.state.s8_options)
    controller.complete_selected_packaging_validation()
    confirmed = controller.selected_s8_source()
    assert confirmed is not None
    assert confirmed.packaging_validation == PACKAGING_VALIDATED
    assert controller.can_run_packaging()


def test_failed_confirmation_preserves_explicit_selection(
    production_session: Path,
) -> None:
    pose = _paths(production_session)["s4_pose"]
    with _restored(pose):
        controller = _ready_controller(production_session, cold=False)
        controller.select_s8_source(_S8_ID, manual=True)
        pose.write_bytes(b"not-a-parquet")
        controller.refresh_discovery()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == _S8_ID
        assert controller.state.s8_selection_manual
        assert not selected.s9_ready
        assert selected.reasons
        assert not controller.can_run_packaging()


def test_previous_confirmation_does_not_authorize_execution(
    production_session: Path,
) -> None:
    pred = _paths(production_session)["s7_pred"]
    with _restored(pred):
        controller = _ready_controller(production_session, cold=False)
        pred.write_bytes(pred.read_bytes() + b"\x00")
        identity = controller.begin_packaging_launch(timestamp="20991223T600005")
        with pytest.raises(ResultsPackagingUiError):
            controller.execute_packaging_launch(identity)
        assert not _eligible_published(production_session, "20991223T600005")
        controller.state.task_running = False
        published = _package_dir(production_session, "20991223T600005")
        if published.exists():
            shutil.rmtree(published, ignore_errors=True)


def test_settings_change_requires_fresh_confirmation(
    production_session: Path,
) -> None:
    controller = _ready_controller(production_session, cold=False)
    current = controller.state.working_settings
    updated = ResultsPackagingUiSettings(
        fps=current.fps,
        default_profile_id=current.default_profile_id,
        enable_review_emit_v1=current.enable_review_emit_v1,
        review_emit_v1=current.review_emit_v1,
        require_prepared_video=not current.require_prepared_video,
        hash_prepared_video=current.hash_prepared_video,
    )
    controller.update_settings(updated, validate=False)
    selected = controller.selected_s8_source()
    assert selected is not None
    assert selected.packaging_validation == PACKAGING_PENDING
    assert not controller.can_run_packaging()
    controller.complete_selected_packaging_validation()
    restored = controller.selected_s8_source()
    assert restored is not None
    controller.update_settings(current, validate=True)
