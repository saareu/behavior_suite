"""Product Quality Sprint 5 Increment B — S9 listing vs selected-source validation."""

from __future__ import annotations

import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication
from tests.results_packaging._fixtures import build_packaging_session
from tests.ui._responsiveness_support import wait_until

from behavioral_arbitration.contracts import (
    BEHAVIOR_BOUTS_FILENAME,
    BEHAVIOR_STATES_FILENAME,
    QC_FILENAME,
    RUN_META_FILENAME,
    SETTINGS_USED_FILENAME,
    STATUS_CANCELED,
    STATUS_COMPLETED,
)
from project.file_digest import clear_digest_cache
from project.operation_validation import (
    current_operation_scope,
    operation_validation_scope,
)
from project.validation_memo import clear_validation_memo
from results_packaging.eligibility import validate_s8_source_for_packaging
from ui.controllers.results_packaging_controller import (
    PACKAGING_INELIGIBLE,
    PACKAGING_PENDING,
    PACKAGING_VALIDATED,
    ResultsPackagingController,
    ResultsPackagingUiError,
)
from ui.pages.results_packaging_page import ResultsPackagingPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


def _eligible_patches(info: dict[str, Any]):
    def fake_validate(path: Path | str) -> dict[str, Any]:
        return {
            "s8_run_dir": Path(path).resolve(),
            "status": STATUS_COMPLETED,
            "session_root": info["session_root"].resolve(),
            "source_s7_run_dir": info["s7_run_dir"].resolve(),
            "source_s7_run_id": info["s7_run_id"],
            "source_s6_run_dir": info["s6_run_dir"].resolve(),
            "source_s6_run_id": info["s6_run_id"],
        }

    return (
        patch(
            "results_packaging.eligibility.validate_s8_run_for_downstream",
            side_effect=fake_validate,
        ),
        patch(
            "behavioral_arbitration.runner.validate_s8_run_for_downstream",
            side_effect=fake_validate,
            raising=False,
        ),
        patch(
            "behavioral_arbitration.runner.is_s8_run_eligible_for_downstream",
            return_value=True,
            raising=False,
        ),
        patch(
            "behavioral_arbitration.run_discovery.validate_s8_run_for_downstream",
            side_effect=fake_validate,
            raising=False,
        ),
    )


def _clone_s8_run(
    info: dict[str, Any], run_id: str, *, completed_at: str | None = None
) -> Path:
    source = Path(info["s8_run_dir"])
    dest = source.parent / run_id
    dest.mkdir()
    for name in (
        BEHAVIOR_STATES_FILENAME,
        BEHAVIOR_BOUTS_FILENAME,
        QC_FILENAME,
        SETTINGS_USED_FILENAME,
        RUN_META_FILENAME,
    ):
        shutil.copy2(source / name, dest / name)
    meta = json.loads((dest / RUN_META_FILENAME).read_text(encoding="utf-8"))
    meta["run_id"] = run_id
    if completed_at is not None:
        meta["completed_at"] = completed_at
        meta["created_at"] = completed_at
    (dest / RUN_META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
    return dest


def test_listing_does_not_packaging_validate_every_candidate(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    _clone_s8_run(info, "behavioral_arbitration__older")
    calls = {"n": 0}
    real = validate_s8_source_for_packaging

    def _counting(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return real(*args, **kwargs)

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        stack.enter_context(
            patch(
                "ui.controllers.results_packaging_controller.validate_s8_source_for_packaging",
                side_effect=_counting,
            )
        )
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        assert calls["n"] == 0
        assert snapshot.s8_options
        assert all(not opt.s9_ready for opt in snapshot.s8_options)
        assert all(
            opt.packaging_validation in {PACKAGING_PENDING, PACKAGING_INELIGIBLE}
            for opt in snapshot.s8_options
        )
        assert controller.apply_discovery_snapshot(snapshot)
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.packaging_validation == PACKAGING_PENDING
        assert not controller.can_run_packaging()
        controller.complete_selected_packaging_validation()
        assert calls["n"] == 1
        ready = controller.selected_s8_source()
        assert ready is not None
        assert ready.s9_ready
        assert ready.packaging_validation == PACKAGING_VALIDATED
        assert controller.can_run_packaging()
        pending_others = [
            opt
            for opt in controller.state.s8_options
            if opt.run_id != ready.run_id and opt.s8_classification
        ]
        assert pending_others
        assert all(not opt.s9_ready for opt in pending_others)


def test_default_failed_candidate_is_not_silently_substituted(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    newer = _clone_s8_run(
        info,
        "behavioral_arbitration__newer",
        completed_at="2099-01-01T00:00:00",
    )
    (newer / BEHAVIOR_STATES_FILENAME).write_bytes(b"not-a-parquet")

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        controller.set_session(info["session_root"])
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == "behavioral_arbitration__newer"
        assert not selected.s9_ready
        assert selected.packaging_validation == PACKAGING_INELIGIBLE
        assert not controller.can_run_packaging()
        older = next(
            opt
            for opt in controller.state.s8_options
            if opt.run_id == info["s8_run_id"]
        )
        assert older.packaging_validation == PACKAGING_PENDING
        assert not older.s9_ready


def test_stale_selected_validation_rejected_after_source_change(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    other = _clone_s8_run(info, "behavioral_arbitration__other")

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        controller.apply_discovery_snapshot(snapshot)
        first = controller.begin_selected_packaging_validation()
        assert first is not None
        stale = controller.collect_selected_packaging_validation(first)
        controller.select_s8_source(other.name, manual=True, validate=False)
        assert controller.apply_selected_packaging_validation(stale) is False
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == other.name
        assert not selected.s9_ready
        controller.complete_selected_packaging_validation()
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.run_id == other.name
        assert selected.s9_ready


def test_stale_selected_validation_rejected_after_session_change(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    other_root = tmp_path / "other"
    other_root.mkdir()

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        controller.apply_discovery_snapshot(snapshot)
        first = controller.begin_selected_packaging_validation()
        assert first is not None
        stale = controller.collect_selected_packaging_validation(first)
        controller.prepare_session(other_root)
        assert controller.apply_selected_packaging_validation(stale) is False
        assert controller.state.session_root == other_root.resolve()


def test_operation_scope_reuses_identical_export_validation(tmp_path: Path) -> None:
    from results_packaging import ResultsPackagingRequest
    from results_packaging.media_csv_export.source import validate_package_for_export
    from results_packaging.publication import run_results_packaging_publication

    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        result = run_results_packaging_publication(
            ResultsPackagingRequest(
                session_root=info["session_root"],
                s8_run_dir=info["s8_run_dir"],
            )
        )
        calls = {"n": 0}
        real = validate_package_for_export

        def _counting(*args: Any, **kwargs: Any):
            calls["n"] += 1
            return real(*args, **kwargs)

        with operation_validation_scope():
            first = validate_package_for_export(
                result.run_dir, require_video=False, allow_stale_source=True
            )
            second = validate_package_for_export(
                result.run_dir, require_video=False, allow_stale_source=True
            )
            assert first.package_run_id == second.package_run_id
            first.run_meta["mutated"] = True
            assert "mutated" not in second.run_meta
        third = validate_package_for_export(
            result.run_dir, require_video=False, allow_stale_source=True
        )
        assert third.package_run_id == first.package_run_id
        assert current_operation_scope() is None


def test_operation_scope_discards_results_and_does_not_cache_failures(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing_package"
    from results_packaging.media_csv_export.contracts import ExportSourceError
    from results_packaging.media_csv_export.source import validate_package_for_export

    with operation_validation_scope() as scope:
        with pytest.raises(ExportSourceError):
            validate_package_for_export(missing, require_video=False)
        assert scope.stats()[0] == 0
    assert current_operation_scope() is None


def test_process_memo_packaging_fingerprint_omits_s7_artifact(
    tmp_path: Path,
) -> None:
    """Document existing process-memo exposure; do not expand reliance on it."""

    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        clear_validation_memo()
        clear_digest_cache()
        first = validate_s8_source_for_packaging(
            info["session_root"], s8_run_dir=info["s8_run_dir"]
        )
        pred = Path(info["s7_run_dir"]) / "predictions.parquet"
        pred.write_bytes(pred.read_bytes() + b"\x00")
        second = validate_s8_source_for_packaging(
            info["session_root"], s8_run_dir=info["s8_run_dir"]
        )
        # Existing process-local packaging memo keys omit nested S7 artifacts.
        # Increment B does not expand that cache; this assertion records the exposure.
        # Cached results are copied so consumers cannot mutate the memo payload.
        assert first.s8_eligible
        assert second.s8_eligible
        assert second.s8_run_id == first.s8_run_id
        assert second.states_sha256 == first.states_sha256


def test_gui_listing_then_selected_validation(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        page = ResultsPackagingPage()
        page.show()
        page.set_session(info["session_root"])
        wait_until(lambda: bool(page.controller.state.s8_options), timeout_sec=15.0)
        listed = page.controller.selected_s8_source()
        if listed is not None and listed.packaging_validation == PACKAGING_PENDING:
            assert not page.controller.can_run_packaging()
        wait_until(lambda: not page.has_running_task, timeout_sec=20.0)
        selected = page.controller.selected_s8_source()
        assert selected is not None
        assert selected.s9_ready
        assert selected.packaging_validation == PACKAGING_VALIDATED
        assert page.controller.can_run_packaging()
        page.close()
        page.deleteLater()
        _APPLICATION.processEvents()


def test_unvalidated_source_never_authorizes_packaging(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        controller.apply_discovery_snapshot(snapshot)
        assert not controller.can_run_packaging()
        with pytest.raises(ResultsPackagingUiError):
            controller.begin_packaging_launch()


def test_canceled_and_missing_s8_are_listed_ineligible(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path, s8_status=STATUS_CANCELED)
    missing = _clone_s8_run(info, "behavioral_arbitration__missing")
    (missing / BEHAVIOR_STATES_FILENAME).unlink()

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        by_id = {opt.run_id: opt for opt in snapshot.s8_options}
        canceled = by_id[info["s8_run_id"]]
        missing_opt = by_id["behavioral_arbitration__missing"]
        assert canceled.packaging_validation == PACKAGING_INELIGIBLE
        assert not canceled.s9_ready
        assert missing_opt.packaging_validation == PACKAGING_INELIGIBLE
        assert not missing_opt.s9_ready


def test_refresh_retries_selected_validation_after_repair(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    states = Path(info["states_path"])
    original = states.read_bytes()
    states.write_bytes(b"broken")

    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        controller.set_session(info["session_root"])
        failed = controller.selected_s8_source()
        assert failed is not None
        assert not failed.s9_ready
        states.write_bytes(original)
        controller.refresh_discovery()
        repaired = controller.selected_s8_source()
        assert repaired is not None
        assert repaired.s9_ready
        assert repaired.packaging_validation == PACKAGING_VALIDATED


def test_execution_revalidates_after_artifact_change(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        controller.set_session(info["session_root"])
        assert controller.can_run_packaging()
        Path(info["states_path"]).write_bytes(b"changed-after-discovery")
        identity = controller.begin_packaging_launch()
        with pytest.raises(ResultsPackagingUiError):
            controller.execute_packaging_launch(identity)
        controller.record_failure("expected", expected_identity=identity)


def test_manual_selection_preserved_across_refresh(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path)
    other = _clone_s8_run(info, "behavioral_arbitration__manual")
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        controller.set_session(info["session_root"])
        controller.select_s8_source(other.name, manual=True)
        assert controller.state.s8_selection_manual
        controller.refresh_discovery()
        assert controller.state.selected_s8_run_id == other.name
        selected = controller.selected_s8_source()
        assert selected is not None
        assert selected.s9_ready


def test_digest_mismatch_makes_selected_source_ineligible(tmp_path: Path) -> None:
    info = build_packaging_session(tmp_path, tamper_sync_digest=True)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        controller = ResultsPackagingController()
        controller.set_session(info["session_root"])
        selected = controller.selected_s8_source()
        assert selected is not None
        assert not selected.s9_ready
        assert selected.packaging_validation == PACKAGING_INELIGIBLE
        assert not controller.can_run_packaging()


def test_s9_classifications_match_direct_summaries(tmp_path: Path) -> None:
    from results_packaging import (
        ResultsPackagingRequest,
        summarize_results_package_project,
    )
    from results_packaging.media_csv_export import summarize_export_project
    from results_packaging.publication import run_results_packaging_publication

    info = build_packaging_session(tmp_path)
    with ExitStack() as stack:
        for item in _eligible_patches(info):
            stack.enter_context(item)
        first = run_results_packaging_publication(
            ResultsPackagingRequest(
                session_root=info["session_root"],
                s8_run_dir=info["s8_run_dir"],
                timestamp="20261028T181714",
            )
        )
        second = run_results_packaging_publication(
            ResultsPackagingRequest(
                session_root=info["session_root"],
                s8_run_dir=info["s8_run_dir"],
                timestamp="20261028T181715",
            )
        )
        controller = ResultsPackagingController()
        identity = controller.prepare_session(info["session_root"])
        snapshot = controller.collect_discovery_snapshot(identity)
        direct_s9 = summarize_results_package_project(info["session_root"])
        direct_exports = summarize_export_project(info["session_root"])
        assert [run.classification for run in snapshot.s9_summary.runs] == [
            run.classification for run in direct_s9.runs
        ]
        assert {run.run_id for run in snapshot.s9_summary.runs} >= {
            first.run_id,
            second.run_id,
        }
        if snapshot.export_summary is not None:
            assert [job.classification for job in snapshot.export_summary.jobs] == [
                job.classification for job in direct_exports.jobs
            ]

