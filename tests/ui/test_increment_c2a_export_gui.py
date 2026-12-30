"""Increment C.2a: GUI export authorization without explicit Refresh."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication
from tests.results_packaging._increment_c2a_support import (
    S9_ID,
    copy_production_session,
    lab_export_sentinels,
    newly_successful_export,
    restored,
    session_export_paths,
    supersede_s3,
)
from tests.ui._responsiveness_support import wait_until
from tests.ui.test_increment_b_final_safety import _LAB_SESSION

from project.file_digest import clear_digest_cache
from project.validation_memo import clear_validation_memo
from results_packaging.media_csv_export.contracts import ExportSourceError
from ui.controllers.results_export_support import ExportUiSettings
from ui.controllers.results_packaging_controller import ResultsPackagingController
from ui.pages.results_packaging_page import ResultsPackagingPage

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APPLICATION = QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def production_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    if not _LAB_SESSION.is_dir():
        pytest.skip("E_full_session_integration fixture absent")
    before = lab_export_sentinels()
    dest = tmp_path_factory.mktemp("pq5_c2a_gui") / "session"
    copy_production_session(dest)
    yield dest
    assert lab_export_sentinels() == before


def _export_jobs(session: Path) -> set[str]:
    root = session / "results_exports"
    if not root.is_dir():
        return set()
    return {path.name for path in root.iterdir() if path.is_dir()}


def test_gui_csv_export_without_refresh_fails_closed_after_s3_supersession(
    production_session: Path,
) -> None:
    clear_digest_cache()
    clear_validation_memo()
    controller = ResultsPackagingController()
    controller.set_session(production_session)
    controller.select_s9_run(S9_ID)
    settings = ExportUiSettings(format_profile="package_bouts_automated")
    controller.update_export_settings(settings)
    assert controller.cannot_export_reason() is None
    before = _export_jobs(production_session)

    paths = session_export_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        identity = controller.begin_csv_export_launch(settings)
        with pytest.raises(ExportSourceError, match="not currently eligible"):
            controller.execute_csv_export_launch(identity)
        controller.state.task_running = False
        after = _export_jobs(production_session)
        for name in after - before:
            assert not newly_successful_export(
                production_session / "results_exports" / name
            )


_TIMEOUT = 600.0
_INELIGIBLE = "not currently eligible"


@pytest.fixture(scope="module")
def export_page(production_session: Path) -> Iterator[ResultsPackagingPage]:
    clear_digest_cache()
    clear_validation_memo()
    controller = ResultsPackagingController()
    controller.set_session(production_session)
    controller.select_s9_run(S9_ID)
    controller.update_export_settings(
        ExportUiSettings(format_profile="package_bouts_automated")
    )
    page = ResultsPackagingPage(controller)
    page.show()
    page.refresh_from_state()
    yield page
    wait_until(lambda: not page.has_running_task, _TIMEOUT)
    page.close()
    page.deleteLater()
    _APPLICATION.processEvents()


def _prepare_page(page: ResultsPackagingPage) -> None:
    clear_digest_cache()
    clear_validation_memo()
    controller = page.controller
    if controller.cannot_export_reason() is not None:
        page.refresh_button.click()
        wait_until(lambda: not page.has_running_task, _TIMEOUT)
    controller.select_s9_run(S9_ID)
    controller.update_export_settings(
        ExportUiSettings(format_profile="package_bouts_automated")
    )
    page.refresh_from_state()
    assert controller.cannot_export_reason() is None
    assert page.export_csv_button.isEnabled()


def _click_and_settle(
    page: ResultsPackagingPage, button: Any
) -> tuple[list[str], list[str]]:
    dialogs: list[str] = []
    unexpected: list[str] = []
    page.unexpected_error.connect(unexpected.append)
    try:
        with patch(
            "ui.pages.results_packaging_page.QMessageBox.warning",
            side_effect=lambda _parent, _title, text, *a, **k: dialogs.append(text),
        ):
            assert button.isEnabled()
            button.click()
            assert not button.isEnabled()
            wait_until(lambda: not page.has_running_task, _TIMEOUT)
    finally:
        page.unexpected_error.disconnect(unexpected.append)
    return dialogs, unexpected


def _assert_controls_restored(page: ResultsPackagingPage) -> None:
    state = page.controller.state
    assert not state.task_running
    assert state.active_export_identity is None
    assert not page.elapsed_timer.isActive()
    assert not page.progress.isVisible()
    for widget in (
        page.refresh_button,
        page.open_session_button,
        page.export_format_combo,
        page.export_selection_combo,
        page.runs_table,
        page.exports_table,
    ):
        assert widget.isEnabled()
    # Export stays available only while discovery still reports eligibility.
    assert page.export_csv_button.isEnabled() == page.controller.can_run_export()


@pytest.mark.parametrize("button_name", ["export_csv_button", "export_media_button"])
def test_gui_rejected_export_restores_controls_and_shows_reason(
    production_session: Path, export_page: ResultsPackagingPage, button_name: str
) -> None:
    _prepare_page(export_page)
    before = _export_jobs(production_session)
    paths = session_export_paths(production_session)
    with restored(paths["s3_meta"]):
        supersede_s3(paths["s3_meta"])
        dialogs, unexpected = _click_and_settle(
            export_page, getattr(export_page, button_name)
        )
        assert unexpected == []
        assert len(dialogs) == 1 and _INELIGIBLE in dialogs[0]
        assert _INELIGIBLE in export_page.stage_label.text()
        _assert_controls_restored(export_page)
    assert _export_jobs(production_session) == before


def test_gui_seal_failure_restores_controls_and_shows_reason(
    production_session: Path, export_page: ResultsPackagingPage
) -> None:
    from results_packaging.media_csv_export.csv_writer import write_automated_bout_csv

    _prepare_page(export_page)
    paths = session_export_paths(production_session)

    def _write_and_supersede(path: Path | str, table: Any) -> Path:
        written = write_automated_bout_csv(path, table)
        supersede_s3(paths["s3_meta"])
        return written

    with restored(paths["s3_meta"]):
        with patch(
            "results_packaging.media_csv_export.publication.write_automated_bout_csv",
            side_effect=_write_and_supersede,
        ):
            _dialogs, unexpected = _click_and_settle(
                export_page, export_page.export_csv_button
            )
        assert unexpected == []
        result = export_page.controller.state.last_csv_export_result
        assert result is not None and not result.success
        assert not newly_successful_export(result.job_dir)
        assert _INELIGIBLE in export_page.stage_label.text()
        _assert_controls_restored(export_page)
