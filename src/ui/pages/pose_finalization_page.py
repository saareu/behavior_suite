"""Subsystem 04 pose-finalization GUI: accepted S3 → final_pose.parquet."""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pose_finalization import STATUS_CANCELED, TARGET_FPS_DEFAULT
from pose_finalization.run_discovery import (
    ELIGIBLE_DOWNSTREAM,
    FAILED_OR_INCOMPLETE,
    MISSING_REQUIRED_ARTIFACTS,
    STALE_SOURCE,
)
from ui.controllers.pose_finalization_controller import (
    DiscoveryRequestIdentity,
    DiscoverySnapshot,
    FinalizationRequestIdentity,
    PoseFinalizationController,
    PoseFinalizationUiError,
    PoseFinalizationUiSettings,
)
from ui.tasks import (
    GuiTaskContext,
    GuiTaskKind,
    GuiTaskProgressEvent,
    GuiTaskRunner,
    TaskAlreadyRunningError,
    format_pipeline_progress,
    format_task_duration,
)
from ui.continuity.continue_handoff import CONTINUE_BUTTON_LABELS, continue_enabled
from ui.workspace.page_binding import request_shared_session


class PoseFinalizationPage(QWidget):
    """Compact S4 screen: session, accepted S3, Advanced Settings, QC summary."""

    status_message = Signal(str)
    unexpected_error = Signal(str)
    task_running_changed = Signal(bool)
    task_finished = Signal()
    continue_next_requested = Signal()

    def __init__(
        self,
        controller: PoseFinalizationController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller or PoseFinalizationController()
        self.task_runner = GuiTaskRunner(self)
        self.discovery_runner = GuiTaskRunner(self)
        self._started_at: float | None = None
        self._last_running_state: bool | None = None
        self._active_discovery_identity: DiscoveryRequestIdentity | None = None
        self._active_finalization_identity: FinalizationRequestIdentity | None = None
        self._finalization_cancel_requested = False
        self._build_ui()
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(500)
        self.elapsed_timer.timeout.connect(self._update_elapsed)
        self.refresh_from_state()

    @property
    def has_running_task(self) -> bool:
        return (
            self.task_runner.is_running
            or self.discovery_runner.is_running
            or self.controller.state.task_running
            or self.controller.state.discovery_running
        )

    def set_session(self, session_root: Path | str) -> None:
        """Open a project/session directory and refresh discovery in the background."""

        if self.controller.state.task_running or self.task_runner.is_running:
            QMessageBox.warning(
                self,
                "Cannot open session",
                "Cannot change S4 session while pose finalization is active.",
            )
            return
        try:
            identity = self.controller.prepare_session(session_root)
        except PoseFinalizationUiError as exc:
            QMessageBox.warning(self, "Cannot open session", str(exc))
            self.status_message.emit(str(exc))
            self.refresh_from_state()
            return
        self.refresh_from_state()
        self.status_message.emit(
            f"Opened session for S4: {session_root} (discovering in background…)"
        )
        self._start_discovery_task(identity)

    def refresh_from_state(self) -> None:
        """Push controller state into widgets without discarding defaults."""

        state = self.controller.state
        self.session_path.setText(str(state.session_root) if state.session_root else "")
        self._populate_s3_combo()
        self._populate_s4_table()
        self._sync_settings_widgets(state.settings)
        self._refresh_qc_panel()
        self._update_enabled()
        self._emit_running_changed()

    def _build_ui(self) -> None:
        title = QLabel("Subsystem 4 — Pose Finalization")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        scope = QLabel(
            "Finalize an explicitly accepted Subsystem 3 result into dense 120 Hz "
            "final_pose.parquet. No visual review or S4 acceptance step. "
            "Finalization can be canceled cooperatively before publication; canceled "
            "runs are kept for traceability and are not eligible for Subsystem 6."
        )
        scope.setWordWrap(True)

        session_group = QGroupBox("Session and accepted S3 source")
        session_form = QFormLayout(session_group)
        self.session_path = QLineEdit()
        self.session_browse_button = QPushButton("Browse…")
        self.session_browse_button.clicked.connect(self._browse_session)
        self.open_session_button = QPushButton("Open session")
        self.open_session_button.clicked.connect(self._open_typed_session)
        session_row = QHBoxLayout()
        session_row.addWidget(self.session_path, 1)
        session_row.addWidget(self.session_browse_button)
        session_row.addWidget(self.open_session_button)
        self.s3_combo = QComboBox()
        self.s3_combo.currentIndexChanged.connect(self._s3_selection_changed)
        self.s3_status_label = QLabel("Select a project/session.")
        self.s3_status_label.setWordWrap(True)
        self.s3_status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.refresh_button = QPushButton("Refresh discovery")
        self.refresh_button.clicked.connect(self._refresh_discovery)
        session_form.addRow("Session/project", session_row)
        session_form.addRow("Accepted S3 run", self.s3_combo)
        session_form.addRow("Eligibility", self.s3_status_label)
        session_form.addRow(self.refresh_button)

        advanced = QGroupBox("Advanced Settings")
        advanced.setCheckable(True)
        advanced.setChecked(False)
        advanced_form = QFormLayout(advanced)
        self.linear_max_spin = QSpinBox()
        self.linear_max_spin.setRange(0, 10_000)
        self.kalman_max_spin = QSpinBox()
        self.kalman_max_spin.setRange(0, 10_000)
        self.process_var_spin = QDoubleSpinBox()
        self.process_var_spin.setDecimals(4)
        self.process_var_spin.setRange(1e-6, 1e6)
        self.process_var_spin.setSingleStep(0.1)
        self.measurement_var_spin = QDoubleSpinBox()
        self.measurement_var_spin.setDecimals(4)
        self.measurement_var_spin.setRange(1e-6, 1e6)
        self.measurement_var_spin.setSingleStep(0.1)
        self.smooth_enabled = QCheckBox("Enable Savitzky–Golay smoothing")
        self.window_spin = QSpinBox()
        self.window_spin.setRange(3, 501)
        self.window_spin.setSingleStep(2)
        self.polyorder_spin = QSpinBox()
        self.polyorder_spin.setRange(0, 20)
        self.target_fps_label = QLabel(f"{TARGET_FPS_DEFAULT:g} Hz (fixed for MVP)")
        advanced_form.addRow("Linear maximum gap (frames)", self.linear_max_spin)
        advanced_form.addRow("Kalman maximum gap (frames)", self.kalman_max_spin)
        advanced_form.addRow("Kalman process variance", self.process_var_spin)
        advanced_form.addRow("Kalman measurement variance", self.measurement_var_spin)
        advanced_form.addRow(self.smooth_enabled)
        advanced_form.addRow("SavGol window (frames)", self.window_spin)
        advanced_form.addRow("SavGol polynomial order", self.polyorder_spin)
        advanced_form.addRow("Output sampling", self.target_fps_label)
        self._sync_settings_widgets(self.controller.state.settings)

        run_row = QHBoxLayout()
        self.run_button = QPushButton("Run Finalization")
        self.run_button.clicked.connect(self._run_finalization)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_finalization)
        self.cancel_button.setEnabled(False)
        self.open_output_button = QPushButton("Open S4 run folder")
        self.open_output_button.clicked.connect(self._open_output_folder)
        self.overlay_qc_button = QPushButton("Export QC Overlay Video…")
        self.overlay_qc_button.clicked.connect(self._open_overlay_qc_export)
        self.continue_next_button = QPushButton(CONTINUE_BUTTON_LABELS["s4"])
        self.continue_next_button.setToolTip(
            "Open Subsystem 5 with this session. Does not require a completed "
            "S4 run and never starts S5 extraction."
        )
        self.continue_next_button.clicked.connect(self._continue_to_next)
        run_row.addWidget(self.run_button)
        run_row.addWidget(self.cancel_button)
        run_row.addWidget(self.open_output_button)
        run_row.addWidget(self.overlay_qc_button)
        run_row.addWidget(self.continue_next_button)
        run_row.addStretch(1)

        status_group = QGroupBox("Processing status")
        status_layout = QVBoxLayout(status_group)
        self.stage_label = QLabel("Not started")
        self.stage_label.setWordWrap(True)
        self.elapsed_label = QLabel("Elapsed: —")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        status_layout.addWidget(self.stage_label)
        status_layout.addWidget(self.elapsed_label)
        status_layout.addWidget(self.progress)

        qc_group = QGroupBox("QC summary")
        qc_layout = QVBoxLayout(qc_group)
        self.qc_table = QTableWidget(0, 2)
        self.qc_table.setHorizontalHeaderLabels(("Metric", "Value"))
        self.qc_table.verticalHeader().setVisible(False)
        self.qc_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.qc_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.qc_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.qc_table.setMaximumHeight(180)
        qc_layout.addWidget(self.qc_table)

        runs_group = QGroupBox("Completed S4 runs (newest first)")
        runs_layout = QVBoxLayout(runs_group)
        self.runs_table = QTableWidget(0, 6)
        self.runs_table.setHorizontalHeaderLabels(
            ("Run ID", "Status", "Eligibility", "Source S3", "Warnings", "Output")
        )
        self.runs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.runs_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.runs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.runs_table.verticalHeader().setVisible(False)
        header = self.runs_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.runs_table.itemSelectionChanged.connect(self._s4_selection_changed)
        runs_layout.addWidget(self.runs_table)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(scope)
        layout.addWidget(session_group)
        layout.addWidget(advanced)
        layout.addLayout(run_row)
        layout.addWidget(status_group)
        layout.addWidget(qc_group)
        layout.addWidget(runs_group, 1)

    def _browse_session(self) -> None:
        start = self.session_path.text().strip()
        chosen = QFileDialog.getExistingDirectory(
            self, "Open project/session directory", start
        )
        if not chosen:
            return
        if request_shared_session(self, chosen):
            return
        self.set_session(chosen)

    def _open_typed_session(self) -> None:
        text = self.session_path.text().strip()
        if not text:
            QMessageBox.information(self, "Session required", "Enter a session path.")
            return
        if request_shared_session(self, text):
            return
        self.set_session(text)

    def _rediscover_after_task_outcome(self) -> None:
        """Refresh discovery off the GUI thread after cancel or failure."""

        if self.controller.state.session_root is None:
            return
        try:
            identity = self.controller.begin_discovery()
        except PoseFinalizationUiError as exc:
            self.status_message.emit(str(exc))
            return
        self._start_discovery_task(identity)

    def _refresh_discovery(self) -> None:
        if self.has_running_task:
            self.status_message.emit("Cannot refresh while finalization is running.")
            return
        try:
            identity = self.controller.begin_discovery()
        except PoseFinalizationUiError as exc:
            QMessageBox.warning(self, "Discovery failed", str(exc))
            self.status_message.emit(str(exc))
            return
        self.refresh_from_state()
        self.status_message.emit("S4 discovery started in background…")
        self._start_discovery_task(identity)

    def _start_discovery_task(self, identity: DiscoveryRequestIdentity) -> None:
        """Start discovery, or defer until the in-flight discovery worker exits."""

        self._active_discovery_identity = identity
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.stage_label.setText("Discovering S3/S4 artifacts…")
        self._update_enabled()
        self._emit_running_changed()

        if self.discovery_runner.is_running:
            # Generation already advanced; finished handler restarts for the latest id.
            return

        context = GuiTaskContext(
            task_id=uuid4().hex,
            task_kind=GuiTaskKind.POSE_FINALIZATION_DISCOVERY,
            project_dir=identity.session_root,
            raw_video_path=None,
            generation=identity.generation,
        )

        def _operation() -> DiscoverySnapshot:
            return self.controller.collect_discovery_snapshot(identity)

        try:
            self.discovery_runner.start(
                _operation,
                task_name="S4 discovery",
                context=context,
                on_success=lambda result: self._on_discovery_success(result, identity),
                on_error=lambda exc: self._on_discovery_error(exc, identity),
                on_finished=lambda: self._on_discovery_finished(identity),
            )
        except TaskAlreadyRunningError:
            # Another discovery is finishing; keep the latest identity pending.
            return

    def _on_discovery_success(
        self, result: object, identity: DiscoveryRequestIdentity
    ) -> None:
        if not isinstance(result, DiscoverySnapshot):
            self.unexpected_error.emit(
                f"Unexpected S4 discovery result type: {type(result)!r}"
            )
            return
        accepted = self.controller.apply_discovery_snapshot(result)
        if not accepted:
            self.status_message.emit(
                "Ignored stale S4 discovery result after session change."
            )
            return
        self.refresh_from_state()
        self.status_message.emit(
            f"S4 discovery complete for {identity.session_root.name}."
        )

    def _on_discovery_error(
        self, exc: BaseException, identity: DiscoveryRequestIdentity
    ) -> None:
        message = str(exc)
        accepted = self.controller.record_discovery_failure(
            message, expected_identity=identity
        )
        if not accepted:
            return
        self.refresh_from_state()
        if isinstance(exc, PoseFinalizationUiError):
            QMessageBox.warning(self, "Discovery failed", message)
            self.status_message.emit(f"S4 discovery failed: {message}")
        else:
            self.unexpected_error.emit(message)

    def _on_discovery_finished(self, identity: DiscoveryRequestIdentity) -> None:
        latest = self.controller.state.active_discovery_identity
        if (
            self.controller.state.discovery_running
            and latest is not None
            and latest.request_id != identity.request_id
        ):
            # Session changed while this worker ran; start discovery for the latest id.
            self._start_discovery_task(latest)
            return
        if (
            self._active_discovery_identity is not None
            and identity.request_id == self._active_discovery_identity.request_id
        ):
            self._active_discovery_identity = None
        if not self.controller.state.task_running and not self.discovery_runner.is_running:
            self.progress.setVisible(False)
            self._restore_stage_label()
        self._update_enabled()
        self._emit_running_changed()
        self.task_finished.emit()

    def _restore_stage_label(self) -> None:
        """Replace the transient "Discovering…" text with the last run status."""

        state = self.controller.state
        if state.run_stage == STATUS_CANCELED:
            self.stage_label.setText("Canceled")
        elif state.run_error:
            self.stage_label.setText(f"Failed: {state.run_error}")
        elif state.last_result is not None:
            self.stage_label.setText(f"Finished: {state.last_result.status}")
        else:
            self.stage_label.setText(state.run_stage)

    def _populate_s3_combo(self) -> None:
        self.s3_combo.blockSignals(True)
        self.s3_combo.clear()
        accepted = self.controller.state.accepted_s3_runs
        if not accepted:
            self.s3_combo.addItem("(none eligible)", None)
            reason = self.controller.cannot_run_reason()
            self.s3_status_label.setText(reason or "No accepted S3 run available.")
        else:
            for run in accepted:
                label = f"{run.run_id}  (accepted {run.accepted_at or '—'})"
                self.s3_combo.addItem(label, run.run_id)
            selected = self.controller.state.selected_s3_run_id
            if selected is not None:
                index = self.s3_combo.findData(selected)
                if index >= 0:
                    self.s3_combo.setCurrentIndex(index)
            current = self.controller.selected_accepted_s3()
            if current is not None:
                self.s3_status_label.setText(
                    f"Using accepted S3 run {current.run_id}. "
                    f"tracked_pose SHA256={current.tracked_pose_sha256[:12]}…"
                )
        self.s3_combo.blockSignals(False)

    def _populate_s4_table(self) -> None:
        summary = self.controller.state.summary
        runs = summary.runs if summary is not None else ()
        self.runs_table.setRowCount(len(runs))
        selected_id = self.controller.state.selected_s4_run_id
        selected_row = -1
        for row, run in enumerate(runs):
            values = (
                run.run_id,
                run.status or "—",
                _eligibility_label(run.classification),
                run.source_s3_run_id or "—",
                str(run.warning_count),
                str(run.final_pose_path) if run.final_pose_path else "—",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, run.run_id)
                self.runs_table.setItem(row, col, item)
            if run.run_id == selected_id:
                selected_row = row
        if selected_row >= 0:
            self.runs_table.selectRow(selected_row)

    def _sync_settings_widgets(self, settings: PoseFinalizationUiSettings) -> None:
        self.linear_max_spin.setValue(settings.linear_max_frames)
        self.kalman_max_spin.setValue(settings.kalman_max_frames)
        self.process_var_spin.setValue(settings.process_var)
        self.measurement_var_spin.setValue(settings.measurement_var)
        self.smooth_enabled.setChecked(settings.smooth_enabled)
        self.window_spin.setValue(settings.savgol_window_length)
        self.polyorder_spin.setValue(settings.savgol_polyorder)

    def _read_settings_from_widgets(self) -> PoseFinalizationUiSettings:
        return PoseFinalizationUiSettings(
            linear_max_frames=self.linear_max_spin.value(),
            kalman_max_frames=self.kalman_max_spin.value(),
            process_var=self.process_var_spin.value(),
            measurement_var=self.measurement_var_spin.value(),
            smooth_enabled=self.smooth_enabled.isChecked(),
            savgol_window_length=self.window_spin.value(),
            savgol_polyorder=self.polyorder_spin.value(),
            target_fps=TARGET_FPS_DEFAULT,
        )

    def _s3_selection_changed(self) -> None:
        if self.has_running_task:
            return
        run_id = self.s3_combo.currentData()
        try:
            self.controller.select_accepted_s3_run(run_id)
        except PoseFinalizationUiError as exc:
            self.s3_status_label.setText(str(exc))
            self.status_message.emit(str(exc))
            self._populate_s3_combo()
            self._update_enabled()
            return
        self.refresh_from_state()

    def _s4_selection_changed(self) -> None:
        items = self.runs_table.selectedItems()
        if not items:
            return
        run_id = items[0].data(Qt.ItemDataRole.UserRole)
        try:
            self.controller.select_s4_run(str(run_id) if run_id else None)
        except PoseFinalizationUiError as exc:
            self.status_message.emit(str(exc))
            return
        self._refresh_qc_panel()
        self._update_enabled()

    def _run_finalization(self) -> None:
        if not self._guard_idle("start pose finalization"):
            return
        try:
            settings = self._read_settings_from_widgets()
            self.controller.update_settings(settings)
            request, identity = self.controller.build_request()
        except PoseFinalizationUiError as exc:
            QMessageBox.warning(self, "Cannot run finalization", str(exc))
            self.status_message.emit(str(exc))
            self.refresh_from_state()
            return

        self._active_finalization_identity = identity
        self._finalization_cancel_requested = False
        self._started_at = time.perf_counter()
        self.stage_label.setText("Running pose finalization…")
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.elapsed_timer.start()
        self._update_enabled()
        self._emit_running_changed()
        self.status_message.emit(
            "Pose finalization started (Cancel stops after the next safe checkpoint)."
        )

        context = GuiTaskContext(
            task_id=uuid4().hex,
            task_kind=GuiTaskKind.POSE_FINALIZATION,
            project_dir=identity.session_root,
            raw_video_path=None,
            generation=0,
        )

        def _operation(report: object) -> object:
            return self.controller.execute_request(
                request,
                progress_callback=report,  # type: ignore[arg-type]
                cancellation_requested=context.is_cancellation_requested,
                publication_started=context.mark_publication_critical_section,
            )

        try:
            self.task_runner.start_progressive(
                _operation,
                task_name="pose finalization",
                context=context,
                on_progress=lambda event: self._on_run_progress(event, identity),
                on_success=lambda result: self._on_run_success(result, identity),
                on_error=lambda exc: self._on_run_error(exc, identity),
                on_finished=lambda: self._on_run_finished(identity),
            )
            self._update_enabled()
            self._emit_running_changed()
        except TaskAlreadyRunningError:
            self.controller.record_failure(
                "Pose finalization already running.",
                expected_identity=identity,
            )
            self._active_finalization_identity = None
            self._finalization_cancel_requested = False
            self.progress.setVisible(False)
            self.elapsed_timer.stop()
            self._update_enabled()
            self._emit_running_changed()
            QMessageBox.warning(
                self,
                "Task already running",
                "A pose finalization task is already active.",
            )

    def _cancel_finalization(self) -> None:
        """Request cooperative cancellation of the active scientific finalization."""

        if self._active_finalization_identity is None or not self.task_runner.is_running:
            return
        context = self.task_runner.active_context
        if context is not None and context.is_publication_critical_section():
            self.stage_label.setText(
                "Publication in progress — cancellation is no longer possible; "
                "waiting for the worker to finish."
            )
            self.status_message.emit(
                "S4 publication critical section already started; waiting for completion."
            )
            self._update_enabled()
            return
        if self._finalization_cancel_requested:
            return
        self.task_runner.request_cancellation()
        self._finalization_cancel_requested = True
        self.stage_label.setText(
            "Cancel requested — waiting for a safe processing checkpoint."
        )
        self.status_message.emit(
            "S4 cancel requested. Waiting for the worker to confirm termination."
        )
        self._update_enabled()

    def request_cooperative_shutdown(self) -> str:
        """Request cooperative cancel of scientific finalization for app close.

        Idempotent. Does not force-stop the QThread. If publication has already
        started, wait for the real completed/failed outcome.
        """

        if self._active_finalization_identity is None or not self.task_runner.is_running:
            return (
                "An S4 task is active. The window remains responsive and will close "
                "when the task finishes."
            )
        context = self.task_runner.active_context
        if context is not None and context.is_publication_critical_section():
            return (
                "S4 finalization is publishing artifacts (noninterruptible). "
                "The window remains open until publication finishes."
            )
        self.task_runner.request_cancellation()
        self._finalization_cancel_requested = True
        self.stage_label.setText(
            "Cancel requested — waiting for a safe processing checkpoint."
        )
        self._update_enabled()
        return (
            "S4 finalization cancel requested. The window remains responsive and will "
            "close after the worker confirms termination."
        )

    def _on_run_progress(
        self,
        event: object,
        identity: FinalizationRequestIdentity,
    ) -> None:
        if self._active_finalization_identity is None:
            return
        if identity.request_id != self._active_finalization_identity.request_id:
            return
        if not isinstance(event, GuiTaskProgressEvent):
            return
        if event.in_publication_critical_section:
            pass
        elif event.cancellation_requested or self._finalization_cancel_requested:
            self._finalization_cancel_requested = True
            self.stage_label.setText(
                "Cancel requested — waiting for a safe processing checkpoint."
            )
            self._update_enabled()
            return
        self.stage_label.setText(format_pipeline_progress(event))
        if (
            not event.is_indeterminate
            and event.total_units is not None
            and event.completed_units is not None
        ):
            self.progress.setRange(0, int(event.total_units))
            self.progress.setValue(int(event.completed_units))
        else:
            self.progress.setRange(0, 0)
        self._update_enabled()

    def _on_run_success(
        self, result: object, identity: FinalizationRequestIdentity
    ) -> None:
        from pose_finalization import PoseFinalizationResult

        if not isinstance(result, PoseFinalizationResult):
            self.unexpected_error.emit(f"Unexpected S4 result type: {type(result)!r}")
            return
        accepted = self.controller.record_success(
            result, expected_identity=identity
        )
        if not accepted:
            self.status_message.emit(
                "Discarded stale finalization result (session or source changed)."
            )
            self.refresh_from_state()
            return
        # Cancel requested after the publication gate does not rewrite success.
        self.stage_label.setText(f"Finished: {result.status}")
        self.refresh_from_state()
        warnings = f" ({len(result.warnings)} warnings)" if result.warnings else ""
        self.status_message.emit(
            f"S4 {result.status}{warnings}. Output: {result.final_pose_path}"
        )

    def _on_run_error(
        self, exc: BaseException, identity: FinalizationRequestIdentity
    ) -> None:
        from pose_finalization import (
            PoseFinalizationCancelledError,
            PoseFinalizationError,
        )

        canceled = isinstance(exc, PoseFinalizationCancelledError)
        message = str(exc)
        accepted = self.controller.record_failure(
            message, expected_identity=identity, canceled=canceled
        )
        if not accepted:
            self.status_message.emit(
                "Ignored stale finalization failure after session change."
            )
            return
        if canceled:
            self.stage_label.setText("Canceled")
        else:
            self.stage_label.setText(f"Failed: {message}")
        self._rediscover_after_task_outcome()
        self.refresh_from_state()

        if canceled:
            QMessageBox.information(
                self,
                "Pose finalization canceled",
                f"{message}\n\n"
                "A canceled run directory is retained only when cancellation "
                "occurred after run bootstrap. Canceled runs are not eligible "
                "for downstream Subsystem 6 use.",
            )
            self.status_message.emit(
                "S4 canceled. Run is not eligible downstream; a new run may be started."
            )
        elif isinstance(exc, (PoseFinalizationUiError, PoseFinalizationError)):
            QMessageBox.warning(self, "Pose finalization failed", message)
            self.status_message.emit(f"S4 failed: {message}")
        else:
            self.unexpected_error.emit(message)
            self.status_message.emit(f"S4 failed: {message}")

    def _on_run_finished(self, identity: FinalizationRequestIdentity) -> None:
        if (
            self._active_finalization_identity is not None
            and identity.request_id == self._active_finalization_identity.request_id
        ):
            self._active_finalization_identity = None
        self._finalization_cancel_requested = False
        self.controller.state.task_running = False
        self.progress.setVisible(False)
        self.elapsed_timer.stop()
        self._started_at = None
        self._update_enabled()
        self._emit_running_changed()
        self.task_finished.emit()

    def _open_output_folder(self) -> None:
        try:
            opened = self.controller.open_selected_s4_folder()
        except PoseFinalizationUiError as exc:
            QMessageBox.information(self, "No S4 output", str(exc))
            self.status_message.emit(str(exc))
            return
        if not opened:
            self.status_message.emit("Could not open the S4 run folder.")
        else:
            self.status_message.emit("Opened S4 run folder.")

    def _open_overlay_qc_export(self) -> None:
        from ui.controllers.overlay_qc_export_support import OverlayQcLaunchContext
        from ui.dialogs.overlay_qc_export_dialog import open_overlay_qc_export_dialog

        state = self.controller.state
        session = state.session_root
        if session is None:
            QMessageBox.warning(
                self, "No session", "Open a session before exporting QC overlay video."
            )
            return
        summary = state.project_summary
        s4_options: list[tuple[str, Path]] = []
        if summary is not None:
            for run in summary.eligible_runs:
                s4_options.append((run.run_id, run.run_dir))
        selected = self.controller.selected_s4_run()
        if (
            selected is not None
            and selected.classification == ELIGIBLE_DOWNSTREAM
            and all(run_id != selected.run_id for run_id, _ in s4_options)
        ):
            s4_options.insert(0, (selected.run_id, selected.run_dir))
        launch = OverlayQcLaunchContext(
            session_root=Path(session),
            export_family="s4_pose",
            s4_run_dir=None if selected is None else selected.run_dir,
            s4_run_id=None if selected is None else selected.run_id,
            lock_family=True,
            s4_options=tuple(s4_options),
            preferred_prepared_start=0,
            preferred_prepared_end=29,
        )
        open_overlay_qc_export_dialog(self, launch=launch)
        self.status_message.emit("QC overlay export dialog closed.")

    def _refresh_qc_panel(self) -> None:
        rows = self.controller.qc_display_rows()
        self.qc_table.setRowCount(len(rows))
        for index, (name, value) in enumerate(rows):
            self.qc_table.setItem(index, 0, QTableWidgetItem(name))
            self.qc_table.setItem(index, 1, QTableWidgetItem(value))
        if not rows:
            state = self.controller.state
            if state.discovery_running and not state.task_running:
                self.stage_label.setText("Discovering S3/S4 artifacts…")
            elif state.run_stage == STATUS_CANCELED:
                self.stage_label.setText("Canceled")
            elif state.run_error:
                self.stage_label.setText(f"Failed: {state.run_error}")
            else:
                self.stage_label.setText(state.run_stage)

    def _update_elapsed(self) -> None:
        if self._started_at is None:
            self.elapsed_label.setText("Elapsed: —")
            return
        elapsed = time.perf_counter() - self._started_at
        self.elapsed_label.setText(f"Elapsed: {format_task_duration(elapsed)}")

    def _update_enabled(self) -> None:
        busy = self.has_running_task
        finalization_busy = (
            self.controller.state.task_running or self.task_runner.is_running
        )
        # Session changes may supersede in-flight discovery; block only finalization.
        self.session_browse_button.setEnabled(not finalization_busy)
        self.open_session_button.setEnabled(not finalization_busy)
        self.refresh_button.setEnabled(not busy)
        self.s3_combo.setEnabled(not busy)
        self.linear_max_spin.setEnabled(not busy)
        self.kalman_max_spin.setEnabled(not busy)
        self.process_var_spin.setEnabled(not busy)
        self.measurement_var_spin.setEnabled(not busy)
        self.smooth_enabled.setEnabled(not busy)
        self.window_spin.setEnabled(not busy)
        self.polyorder_spin.setEnabled(not busy)
        can_run = self.controller.can_run_finalization() and not busy
        self.run_button.setEnabled(can_run)
        has_output = (
            self.controller.selected_s4_run() is not None
            or self.controller.state.last_result is not None
        )
        self.open_output_button.setEnabled(has_output and not busy)
        self.continue_next_button.setEnabled(
            continue_enabled(
                session_root=self.controller.state.session_root,
                page_busy=busy,
            )
        )
        context = self.task_runner.active_context
        finalization_active = (
            self._active_finalization_identity is not None
            and self.task_runner.is_running
        )
        in_publication = bool(
            context is not None and context.is_publication_critical_section()
        )
        cancel_requested = bool(
            self._finalization_cancel_requested
            or (context is not None and context.is_cancellation_requested())
        )
        self.cancel_button.setEnabled(
            finalization_active and not cancel_requested and not in_publication
        )

    def _continue_to_next(self) -> None:
        if not self._guard_idle("continue to Subsystem 5"):
            return
        if self.controller.state.session_root is None:
            self.status_message.emit(
                "Bind a session before continuing to Subsystem 5."
            )
            return
        self.continue_next_requested.emit()

    def _guard_idle(self, action: str) -> bool:
        if self.has_running_task:
            self.status_message.emit(f"Cannot {action} while a task is active.")
            return False
        return True

    def _emit_running_changed(self) -> None:
        running = self.has_running_task
        if running != self._last_running_state:
            self._last_running_state = running
            self.task_running_changed.emit(running)


def _eligibility_label(classification: str) -> str:
    mapping = {
        ELIGIBLE_DOWNSTREAM: "eligible",
        STALE_SOURCE: "stale (S3 superseded/invalid)",
        FAILED_OR_INCOMPLETE: "failed/incomplete",
        MISSING_REQUIRED_ARTIFACTS: "missing artifacts",
    }
    return mapping.get(classification, classification)
