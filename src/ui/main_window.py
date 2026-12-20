"""Main Behavior Suite desktop window with subsystem-level navigation."""

from __future__ import annotations

import contextlib
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.controllers.behavioral_arbitration_controller import (
    BehavioralArbitrationController,
)
from ui.controllers.behavioral_inference_controller import BehavioralInferenceController
from ui.continuity.continue_handoff import session_root_for_continue
from ui.continuity.resume_context import (
    ContinuityResumeContext,
    normalize_s10_workspace,
    resolve_s10_workspace_for_reopen,
)
from ui.continuity.resume_store import ContinuityResumeStore
from ui.controllers.behavioral_review_controller import (
    VIEW_MODE_TIMELINE,
    BehavioralReviewController,
    BehavioralReviewUiError,
)
from ui.controllers.blob_features_controller import BlobFeaturesController
from ui.controllers.combined_features_controller import CombinedFeaturesController
from ui.controllers.pose_finalization_controller import PoseFinalizationController
from ui.controllers.pose_inference_controller import (
    PoseInferenceController,
    S3PoseInput,
)
from ui.controllers.preprocess_setup_controller import PreprocessSetupController
from ui.controllers.results_packaging_controller import ResultsPackagingController
from ui.controllers.tracking_review_controller import TrackingReviewController
from ui.pages.behavioral_arbitration_page import BehavioralArbitrationPage
from ui.pages.behavioral_inference_page import BehavioralInferencePage
from ui.pages.behavioral_review_page import BehavioralReviewPage
from ui.pages.blob_features_page import BlobFeaturesPage
from ui.pages.combined_features_page import CombinedFeaturesPage
from ui.pages.pose_finalization_page import PoseFinalizationPage
from ui.pages.pose_inference_page import PoseInferencePage
from ui.pages.results_packaging_page import ResultsPackagingPage
from ui.pages.tracking_review_page import TrackingReviewPage
from ui.preprocess_wizard import PreprocessWizard
from ui.workspace.page_binding import (
    bind_workspace_session_opener,
    controller_session_root,
    same_session_root,
)
from ui.workspace.selector_bar import WorkspaceSelectorBar
from ui.workspace.shell_controller import WorkspaceShellController
from workspace.context import WorkspaceContext
from workspace.errors import (
    WorkspaceError,
    WorkspaceNavigationBlocked,
    WorkspaceValidationError,
)
from workspace.policy import ContextChangeRequest

GROUP_DATA_PREPARATION = "data_preparation"
GROUP_FEATURE_PROCESSING = "feature_processing"
GROUP_BEHAVIORAL_INFERENCE = "behavioral_inference"
GROUP_RESULTS_REVIEW = "results_review"


class _CurrentPageStackedWidget(QStackedWidget):
    """Stacked pages whose hidden siblings must not inflate shell minimum size."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.currentChanged.connect(self._on_current_changed)

    def _on_current_changed(self, _index: int) -> None:
        self.updateGeometry()

    def sizeHint(self):  # noqa: N802
        current = self.currentWidget()
        if current is not None:
            return current.sizeHint()
        return super().sizeHint()

    def minimumSizeHint(self):  # noqa: N802
        current = self.currentWidget()
        if current is not None:
            return current.minimumSizeHint()
        return super().minimumSizeHint()


class MainWindow(QMainWindow):
    """Application shell preserving one session across subsystem screens.

    Application groups reuse the existing ``QStackedWidget`` and page
    instances:

    * Group 1 — Data Preparation: S1–S4
    * Group 2 — Feature Processing: S5–S6
    * Group 3 — Behavioral Inference: S7–S8
    * Group 4 — Behavioral Results & Review: S9 packaging + S10 behavioral review
    """

    def __init__(
        self,
        controller: PreprocessSetupController,
        pose_controller: PoseInferenceController | None = None,
        review_controller: TrackingReviewController | None = None,
        finalization_controller: PoseFinalizationController | None = None,
        blob_features_controller: BlobFeaturesController | None = None,
        combined_features_controller: CombinedFeaturesController | None = None,
        behavioral_inference_controller: BehavioralInferenceController | None = None,
        behavioral_arbitration_controller: BehavioralArbitrationController | None = None,
        results_packaging_controller: ResultsPackagingController | None = None,
        behavioral_review_controller: BehavioralReviewController | None = None,
    ) -> None:
        super().__init__()
        self.controller = controller
        self.pose_controller = pose_controller or PoseInferenceController(
            settings=QSettings("BehaviorSuite", "BehaviorSuite")
        )
        self.review_controller = review_controller or TrackingReviewController()
        self.finalization_controller = (
            finalization_controller or PoseFinalizationController()
        )
        self.blob_features_controller = (
            blob_features_controller or BlobFeaturesController()
        )
        self.combined_features_controller = (
            combined_features_controller or CombinedFeaturesController()
        )
        self.behavioral_inference_controller = (
            behavioral_inference_controller
            or BehavioralInferenceController(
                settings=QSettings("BehaviorSuite", "BehaviorSuite")
            )
        )
        self.behavioral_arbitration_controller = (
            behavioral_arbitration_controller or BehavioralArbitrationController()
        )
        self.results_packaging_controller = (
            results_packaging_controller or ResultsPackagingController()
        )
        self.behavioral_review_controller = (
            behavioral_review_controller or BehavioralReviewController()
        )
        self.setWindowTitle("behavior_suite")
        self.resize(1260, 900)
        self._session_root: Path | None = controller.state.project_dir
        self._shutdown_requested = False
        self._close_after_pose_task = False
        self._close_after_s4_task = False
        self._close_after_s5_task = False
        self._close_after_s6_task = False
        self._close_after_s7_task = False
        self._close_after_s8_task = False
        self._close_after_s9_task = False
        self._close_after_s10_task = False
        self._close_after_s3_task = False
        self._active_group = GROUP_DATA_PREPARATION
        self._last_feature_page: str = "s5"
        self._last_behavior_page: str = "s7"
        self._last_results_page: str = "s9"
        self._syncing_workspace_session = False
        self._propagating_workspace_pages = False

        # D0-D1/D2: one shared WorkspaceContext for the shell (not per-page).
        # W4(c): recent list is loaded remember-only; nothing is auto-activated.
        # Continuity resume is a separate QSettings payload (also remember-only).
        self.workspace = WorkspaceContext()
        shell_settings = QSettings("BehaviorSuite", "BehaviorSuite")
        self.workspace_controller = WorkspaceShellController(
            self.workspace,
            settings=shell_settings,
            nav_probe=self._workspace_nav_probe,
            parent=self,
        )
        self._continuity_store = ContinuityResumeStore(shell_settings)
        self._reopening_last_session = False
        self.workspace_selector = WorkspaceSelectorBar(self.workspace_controller)

        self.wizard = PreprocessWizard(controller)
        self.pose_page = PoseInferencePage(self.pose_controller)
        self.review_page = TrackingReviewPage(self.review_controller)
        self.finalization_page = PoseFinalizationPage(self.finalization_controller)
        self.blob_features_page = BlobFeaturesPage(self.blob_features_controller)
        self.combined_features_page = CombinedFeaturesPage(
            self.combined_features_controller
        )
        self.behavioral_inference_page = BehavioralInferencePage(
            self.behavioral_inference_controller
        )
        self.behavioral_arbitration_page = BehavioralArbitrationPage(
            self.behavioral_arbitration_controller
        )
        self.results_packaging_page = ResultsPackagingPage(
            self.results_packaging_controller
        )
        self.behavioral_review_page = BehavioralReviewPage(
            self.behavioral_review_controller
        )
        self.s3_shell = self._build_s3_shell()
        self.s4_shell = self._build_s4_shell()
        self.pages = _CurrentPageStackedWidget()
        self.pages.addWidget(self.wizard)
        self.pages.addWidget(self.pose_page)
        self.pages.addWidget(self.s3_shell)
        self.pages.addWidget(self.s4_shell)
        self.pages.addWidget(self.blob_features_page)
        self.pages.addWidget(self.combined_features_page)
        self.pages.addWidget(self.behavioral_inference_page)
        self.pages.addWidget(self.behavioral_arbitration_page)
        self.pages.addWidget(self.results_packaging_page)
        self.pages.addWidget(self.behavioral_review_page)

        self.group_data_button = QPushButton("Group 1 — Data Preparation")
        self.group_feature_button = QPushButton("Group 2 — Feature Processing")
        self.group_behavior_button = QPushButton("Group 3 — Behavioral Inference")
        self.group_results_button = QPushButton(
            "Group 4 — Behavioral Results & Review"
        )
        self.group_data_button.setCheckable(True)
        self.group_feature_button.setCheckable(True)
        self.group_behavior_button.setCheckable(True)
        self.group_results_button.setCheckable(True)
        self.group_data_button.setChecked(True)
        self._group_buttons = QButtonGroup(self)
        self._group_buttons.setExclusive(True)
        self._group_buttons.addButton(self.group_data_button)
        self._group_buttons.addButton(self.group_feature_button)
        self._group_buttons.addButton(self.group_behavior_button)
        self._group_buttons.addButton(self.group_results_button)
        self.group_data_button.clicked.connect(
            lambda: self.set_application_group(GROUP_DATA_PREPARATION)
        )
        self.group_feature_button.clicked.connect(
            lambda: self.set_application_group(GROUP_FEATURE_PROCESSING)
        )
        self.group_behavior_button.clicked.connect(
            lambda: self.set_application_group(GROUP_BEHAVIORAL_INFERENCE)
        )
        self.group_results_button.clicked.connect(
            lambda: self.set_application_group(GROUP_RESULTS_REVIEW)
        )

        self.s1_button = QPushButton("Subsystem 1 — Preprocess")
        self.s2_button = QPushButton("Subsystem 2 — Pose Inference")
        self.s3_button = QPushButton("Subsystem 3 — Tracking Review")
        self.s4_button = QPushButton("Subsystem 4 — Pose Finalization")
        self.s5_button = QPushButton("Subsystem 5 — Video Features")
        self.s6_button = QPushButton("Subsystem 6 — Combined Features")
        self.s6_button.setToolTip(
            "Combine currently eligible S4 final pose with eligible S5 blob "
            "features. Does not run model inference."
        )
        self.s7_button = QPushButton("Subsystem 7 — Behavioral Inference")
        self.s7_button.setToolTip(
            "Score eligible S6 features with dyadic and focal detectors. "
            "Does not run S8 arbitration or bout generation."
        )
        self.s8_button = QPushButton("Subsystem 8 — Behavioral Arbitration")
        self.s8_button.setToolTip(
            "Arbitrate eligible S7 predictions with linked S6 features into "
            "exclusive ethogram labels and bouts. Does not train models or edit bouts."
        )
        self.s9_button = QPushButton("Subsystem 9 — Results Packaging & Export")
        self.s9_button.setToolTip(
            "Package eligible S8 outputs into an immutable analysis package. "
            "Does not host ethogram/video review or bout editing (S10)."
        )
        self.s10_button = QPushButton("Subsystem 10 — Behavioral Review & Editing")
        self.s10_button.setToolTip(
            "Inspect eligible S9 packages with synchronized video/ethogram, "
            "optionally correct and publish additive reviewed runs. Does not "
            "re-package S9 or re-arbitrate S8."
        )
        self.s1_button.clicked.connect(self.show_subsystem_1)
        self.s2_button.clicked.connect(self.open_pose_inference)
        self.s3_button.clicked.connect(self.open_tracking_review)
        self.s4_button.clicked.connect(self.open_pose_finalization)
        self.s5_button.clicked.connect(self.open_blob_features)
        self.s6_button.clicked.connect(self.open_combined_features)
        self.s7_button.clicked.connect(self.open_behavioral_inference)
        self.s8_button.clicked.connect(self.open_behavioral_arbitration)
        self.s9_button.clicked.connect(self.open_results_packaging)
        self.s10_button.clicked.connect(self.open_behavioral_review)

        group_row = QHBoxLayout()
        group_row.addWidget(self.group_data_button)
        group_row.addWidget(self.group_feature_button)
        group_row.addWidget(self.group_behavior_button)
        group_row.addWidget(self.group_results_button)
        group_row.addStretch(1)

        navigation = QHBoxLayout()
        navigation.addWidget(self.s1_button)
        navigation.addWidget(self.s2_button)
        navigation.addWidget(self.s3_button)
        navigation.addWidget(self.s4_button)
        navigation.addWidget(self.s5_button)
        navigation.addWidget(self.s6_button)
        navigation.addWidget(self.s7_button)
        navigation.addWidget(self.s8_button)
        navigation.addWidget(self.s9_button)
        navigation.addWidget(self.s10_button)
        navigation.addStretch(1)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.workspace_selector)
        layout.addLayout(group_row)
        layout.addLayout(navigation)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self.wizard.unexpected_error.connect(self._show_unexpected_error)
        self.wizard.session_changed.connect(self._remember_session)
        self.wizard.preprocessing_completed.connect(self._s1_completed)
        self.workspace_controller.status_message.connect(self.statusBar().showMessage)
        self.workspace_controller.workspace_changed.connect(self._on_workspace_changed)
        self.workspace_controller.error_message.connect(self._on_workspace_error)
        self.workspace_selector.reopen_last_requested.connect(self.reopen_last_session)
        self.pose_page.back_to_s1_requested.connect(self.show_subsystem_1)
        self.pose_page.s3_handoff_requested.connect(self._show_s3_from_s2)
        self.pose_page.unexpected_error.connect(self._show_unexpected_error)
        self.pose_page.status_message.connect(self.statusBar().showMessage)
        self.pose_page.task_running_changed.connect(self._pose_task_running_changed)
        self.pose_page.task_finished.connect(self._pose_task_finished)
        self.review_page.unexpected_error.connect(self._show_unexpected_error)
        self.review_page.status_message.connect(self.statusBar().showMessage)
        self.review_page.accepted.connect(self._s3_accepted)
        self.review_page.task_running_changed.connect(self._s3_task_running_changed)
        self.review_page.task_finished.connect(self._s3_task_finished)
        self.finalization_page.unexpected_error.connect(self._show_unexpected_error)
        self.finalization_page.status_message.connect(self.statusBar().showMessage)
        self.finalization_page.task_running_changed.connect(
            self._s4_task_running_changed
        )
        self.finalization_page.task_finished.connect(self._s4_task_finished)
        self.finalization_page.continue_next_requested.connect(self._continue_s4_to_s5)
        self.blob_features_page.unexpected_error.connect(self._show_unexpected_error)
        self.blob_features_page.status_message.connect(self.statusBar().showMessage)
        self.blob_features_page.task_running_changed.connect(
            self._s5_task_running_changed
        )
        self.blob_features_page.task_finished.connect(self._s5_task_finished)
        self.blob_features_page.continue_next_requested.connect(self._continue_s5_to_s6)
        self.combined_features_page.unexpected_error.connect(self._show_unexpected_error)
        self.combined_features_page.status_message.connect(self.statusBar().showMessage)
        self.combined_features_page.task_running_changed.connect(
            self._s6_task_running_changed
        )
        self.combined_features_page.task_finished.connect(self._s6_task_finished)
        self.combined_features_page.continue_next_requested.connect(
            self._continue_s6_to_s7
        )
        self.behavioral_inference_page.unexpected_error.connect(
            self._show_unexpected_error
        )
        self.behavioral_inference_page.status_message.connect(
            self.statusBar().showMessage
        )
        self.behavioral_inference_page.task_running_changed.connect(
            self._s7_task_running_changed
        )
        self.behavioral_inference_page.task_finished.connect(self._s7_task_finished)
        self.behavioral_inference_page.continue_next_requested.connect(
            self._continue_s7_to_s8
        )
        self.behavioral_arbitration_page.unexpected_error.connect(
            self._show_unexpected_error
        )
        self.behavioral_arbitration_page.status_message.connect(
            self.statusBar().showMessage
        )
        self.behavioral_arbitration_page.task_running_changed.connect(
            self._s8_task_running_changed
        )
        self.behavioral_arbitration_page.task_finished.connect(self._s8_task_finished)
        self.behavioral_arbitration_page.continue_next_requested.connect(
            self._continue_s8_to_s9
        )
        self.results_packaging_page.unexpected_error.connect(
            self._show_unexpected_error
        )
        self.results_packaging_page.status_message.connect(self.statusBar().showMessage)
        self.results_packaging_page.task_running_changed.connect(
            self._s9_task_running_changed
        )
        self.results_packaging_page.task_finished.connect(self._s9_task_finished)
        self.results_packaging_page.continue_next_requested.connect(
            self._continue_s9_to_s10
        )
        self.behavioral_review_page.unexpected_error.connect(
            self._show_unexpected_error
        )
        self.behavioral_review_page.status_message.connect(self.statusBar().showMessage)
        self.behavioral_review_page.task_running_changed.connect(
            self._s10_task_running_changed
        )
        self.behavioral_review_page.task_finished.connect(self._s10_task_finished)
        self.behavioral_review_page.view_mode_changed.connect(
            self._on_s10_view_mode_changed
        )
        self._bind_page_workspace_openers()
        self._apply_group_visibility()
        # Dual-write initial S1 project dir into workspace when present (no science).
        if self._session_root is not None:
            self.workspace_controller.sync_from_legacy_path(
                self._session_root,
                require_preprocess=False,
            )
        self._refresh_continuity_summary()
        self.statusBar().showMessage(
            "Select a workspace above, open a project in S1, or browse a session "
            "in S2–S10. Recent sessions are remember-only (not auto-opened)."
        )

    def _build_s3_shell(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        header = QHBoxLayout()
        title = QLabel("Subsystem 3 — Tracking Review")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.open_s3_button = QPushButton("Open project/session…")
        self.open_s3_button.clicked.connect(self._browse_s3_project)
        self.s3_back_button = QPushButton("Back to Pose Inference")
        self.s3_back_button.clicked.connect(self.open_pose_inference)
        self.s3_continue_s4_button = QPushButton("Continue to Pose Finalization")
        self.s3_continue_s4_button.clicked.connect(self.open_pose_finalization)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.open_s3_button)
        header.addWidget(self.s3_back_button)
        header.addWidget(self.s3_continue_s4_button)
        self.s3_message = QLabel(
            "Open a project/session directory (containing preprocess/, "
            "pose_inference/, and tracking_correction/). Completed S3 runs are "
            "discovered automatically; when several exist, choose one in the run "
            "selector. The resolved S3 output path is shown for provenance. "
            "After explicit acceptance, continue to Subsystem 4 for dense "
            "finalization. Advanced CLI: python -m tracking_correction review "
            "--s3-run <run_dir>"
        )
        self.s3_message.setWordWrap(True)
        self.s3_message.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addLayout(header)
        layout.addWidget(self.s3_message)
        layout.addWidget(self.review_page, 1)
        return page

    def _build_s4_shell(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        header = QHBoxLayout()
        title = QLabel("Subsystem 4 — Pose Finalization")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.open_s4_button = QPushButton("Open project/session…")
        self.open_s4_button.clicked.connect(self._browse_s4_project)
        self.s4_back_button = QPushButton("Back to Tracking Review")
        self.s4_back_button.clicked.connect(self.open_tracking_review)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.open_s4_button)
        header.addWidget(self.s4_back_button)
        self.s4_message = QLabel(
            "Open a project/session with an accepted Subsystem 3 result. "
            "S4 automatically selects the latest eligible accepted S3 run, "
            "builds dense 120 Hz pose from authoritative S1 timing, and writes "
            "final_pose.parquet. There is no S4 visual review or acceptance step."
        )
        self.s4_message.setWordWrap(True)
        self.s4_message.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addLayout(header)
        layout.addWidget(self.s4_message)
        layout.addWidget(self.finalization_page, 1)
        return page

    def show_startup_error(self, message: str) -> None:
        """Show a non-fatal startup configuration error in the S1 wizard."""

        self.wizard.show_initial_error(message)
        self.statusBar().showMessage("Startup configuration requires attention.")

    def set_application_group(self, group: str) -> None:
        """Switch among Data Preparation, Feature Processing, Behavioral Inference, Results."""

        if self._hard_navigation_blocked():
            # Restore checked state to the active group (S2/S4 hard lock).
            self.group_data_button.setChecked(
                self._active_group == GROUP_DATA_PREPARATION
            )
            self.group_feature_button.setChecked(
                self._active_group == GROUP_FEATURE_PROCESSING
            )
            self.group_behavior_button.setChecked(
                self._active_group == GROUP_BEHAVIORAL_INFERENCE
            )
            self.group_results_button.setChecked(
                self._active_group == GROUP_RESULTS_REVIEW
            )
            return
        if group not in (
            GROUP_DATA_PREPARATION,
            GROUP_FEATURE_PROCESSING,
            GROUP_BEHAVIORAL_INFERENCE,
            GROUP_RESULTS_REVIEW,
        ):
            return
        if group == self._active_group:
            self._apply_group_visibility()
            return
        self._active_group = group
        self.group_data_button.setChecked(group == GROUP_DATA_PREPARATION)
        self.group_feature_button.setChecked(group == GROUP_FEATURE_PROCESSING)
        self.group_behavior_button.setChecked(group == GROUP_BEHAVIORAL_INFERENCE)
        self.group_results_button.setChecked(group == GROUP_RESULTS_REVIEW)
        self._apply_group_visibility()
        if group == GROUP_DATA_PREPARATION:
            # Stay on current data-prep page if already there; otherwise S1.
            if self.pages.currentWidget() not in (
                self.wizard,
                self.pose_page,
                self.s3_shell,
                self.s4_shell,
            ):
                self.show_subsystem_1()
            else:
                self._update_navigation()
            message = "Data Preparation (S1–S4)"
            background: list[str] = []
            if self.blob_features_page.has_running_task:
                background.append("S5")
            if self.combined_features_page.has_running_task:
                background.append("S6")
            if self.behavioral_inference_page.has_running_task:
                background.append("S7")
            if self.behavioral_arbitration_page.has_running_task:
                background.append("S8")
            if self.results_packaging_page.has_running_task:
                background.append("S9")
            if self.behavioral_review_page.has_running_task:
                background.append("S10")
            if background:
                message = (
                    f"{message} — {'/'.join(background)} task continues in the "
                    "background; return to the relevant group for progress."
                )
            self.statusBar().showMessage(message)
        elif group == GROUP_FEATURE_PROCESSING:
            if self._last_feature_page == "s6":
                self.open_combined_features()
            else:
                self.open_blob_features()
            message = "Feature Processing (S5–S6)"
            behavior_bg: list[str] = []
            if self.behavioral_inference_page.has_running_task:
                behavior_bg.append("S7")
            if self.behavioral_arbitration_page.has_running_task:
                behavior_bg.append("S8")
            if self.results_packaging_page.has_running_task:
                behavior_bg.append("S9")
            if self.behavioral_review_page.has_running_task:
                behavior_bg.append("S10")
            if behavior_bg:
                message = (
                    f"{message} — {'/'.join(behavior_bg)} task continues in the "
                    "background; return to the relevant group for progress."
                )
            self.statusBar().showMessage(message)
        elif group == GROUP_BEHAVIORAL_INFERENCE:
            if self._last_behavior_page == "s8":
                self.open_behavioral_arbitration()
                message = "Behavioral Inference (S8)"
            else:
                self.open_behavioral_inference()
                message = "Behavioral Inference (S7)"
            background = []
            if self.blob_features_page.has_running_task:
                background.append("S5")
            if self.combined_features_page.has_running_task:
                background.append("S6")
            if self.results_packaging_page.has_running_task:
                background.append("S9")
            if self.behavioral_review_page.has_running_task:
                background.append("S10")
            if background:
                message = (
                    f"{message} — {'/'.join(background)} task continues in the "
                    "background; return to the relevant group for progress."
                )
            self.statusBar().showMessage(message)
        else:
            if self._last_results_page == "s10":
                self.open_behavioral_review()
                message = "Behavioral Results & Review (S10)"
            else:
                self.open_results_packaging()
                message = "Behavioral Results & Review (S9)"
            background = []
            if self.blob_features_page.has_running_task:
                background.append("S5")
            if self.combined_features_page.has_running_task:
                background.append("S6")
            if self.behavioral_inference_page.has_running_task:
                background.append("S7")
            if self.behavioral_arbitration_page.has_running_task:
                background.append("S8")
            if background:
                message = (
                    f"{message} — {'/'.join(background)} task continues in the "
                    "background; return to the relevant group for progress."
                )
            self.statusBar().showMessage(message)

    def show_subsystem_1(self) -> None:
        """Return to S1 without discarding session or S2 selection state."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_DATA_PREPARATION)
        self.pages.setCurrentWidget(self.wizard)
        self._update_navigation()
        self._record_continuity_navigation("s1")

    def open_pose_inference(self, session_root: object = None) -> None:
        """Open S2 from normal navigation or an explicit same-session handoff."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_DATA_PREPARATION)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.pose_page,
            subsystem="S2",
            busy=self.pose_page.has_running_task,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.pose_page)
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 2 pose inference")
        self._record_continuity_navigation("s2")

    def open_tracking_review(self) -> None:
        """Show the S3 review workspace."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_DATA_PREPARATION)
        self._apply_shared_root_to_s3(force_bind=True)
        self.pages.setCurrentWidget(self.s3_shell)
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 3 tracking review")
        self._record_continuity_navigation("s3")

    def open_pose_finalization(self, session_root: object = None) -> None:
        """Show the S4 finalization workspace for the current or provided session."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_DATA_PREPARATION)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.finalization_page,
            subsystem="S4",
            busy=self.finalization_page.has_running_task,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.s4_shell)
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 4 pose finalization")
        self._record_continuity_navigation("s4")

    def open_blob_features(self, session_root: object = None) -> None:
        """Show S5 video / blob feature workspace (Feature Processing group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_FEATURE_PROCESSING)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.blob_features_page,
            subsystem="S5",
            busy=self.blob_features_page.has_running_task,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.blob_features_page)
        self._last_feature_page = "s5"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 5 video / blob feature extraction")
        self._record_continuity_navigation("s5")

    def open_combined_features(self, session_root: object = None) -> None:
        """Show S6 combined-feature workspace (Feature Processing group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_FEATURE_PROCESSING)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.combined_features_page,
            subsystem="S6",
            busy=self.combined_features_page.has_running_task,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.combined_features_page)
        self._last_feature_page = "s6"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 6 combined pose & video features")
        self._record_continuity_navigation("s6")

    def open_behavioral_inference(self, session_root: object = None) -> None:
        """Show S7 behavioral-inference workspace (Behavioral Inference group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_BEHAVIORAL_INFERENCE)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.behavioral_inference_page,
            subsystem="S7",
            busy=self.behavioral_inference_page.controller.state.task_running,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.behavioral_inference_page)
        self._last_behavior_page = "s7"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 7 behavioral inference")
        self._record_continuity_navigation("s7")

    def open_behavioral_arbitration(self, session_root: object = None) -> None:
        """Show S8 behavioral-arbitration workspace (Behavioral Inference group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_BEHAVIORAL_INFERENCE)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.behavioral_arbitration_page,
            subsystem="S8",
            busy=self.behavioral_arbitration_page.controller.state.task_running,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.behavioral_arbitration_page)
        self._last_behavior_page = "s8"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 8 behavioral arbitration")
        self._record_continuity_navigation("s8")

    def open_results_packaging(self, session_root: object = None) -> None:
        """Show S9 results-packaging workspace (Behavioral Results & Review group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_RESULTS_REVIEW)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.results_packaging_page,
            subsystem="S9",
            busy=self.results_packaging_page.controller.state.task_running,
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.results_packaging_page)
        self._last_results_page = "s9"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 9 results packaging & export")
        self._record_continuity_navigation("s9")

    def open_behavioral_review(self, session_root: object = None) -> None:
        """Show S10 behavioral-review workspace (Behavioral Results & Review group)."""

        if self._hard_navigation_blocked():
            return
        self._ensure_group(GROUP_RESULTS_REVIEW)
        if isinstance(session_root, Path | str) and str(session_root).strip():
            self._remember_session(session_root)
        self._apply_shared_root_to_page(
            self.behavioral_review_page,
            subsystem="S10",
            busy=(
                self.behavioral_review_page.controller.state.task_running
                or self.behavioral_review_controller.has_blocking_mutation()
            ),
            force_bind=True,
        )
        self.pages.setCurrentWidget(self.behavioral_review_page)
        self._last_results_page = "s10"
        self._update_navigation()
        self.statusBar().showMessage("Subsystem 10 behavioral review & editing")
        self._record_continuity_navigation("s10")

    def _ensure_group(self, group: str) -> None:
        if self._active_group == group:
            self._apply_group_visibility()
            return
        self._active_group = group
        self.group_data_button.setChecked(group == GROUP_DATA_PREPARATION)
        self.group_feature_button.setChecked(group == GROUP_FEATURE_PROCESSING)
        self.group_behavior_button.setChecked(group == GROUP_BEHAVIORAL_INFERENCE)
        self.group_results_button.setChecked(group == GROUP_RESULTS_REVIEW)
        self._apply_group_visibility()

    def _apply_group_visibility(self) -> None:
        data = self._active_group == GROUP_DATA_PREPARATION
        feature = self._active_group == GROUP_FEATURE_PROCESSING
        behavior = self._active_group == GROUP_BEHAVIORAL_INFERENCE
        results = self._active_group == GROUP_RESULTS_REVIEW
        self.s1_button.setVisible(data)
        self.s2_button.setVisible(data)
        self.s3_button.setVisible(data)
        self.s4_button.setVisible(data)
        self.s5_button.setVisible(feature)
        self.s6_button.setVisible(feature)
        self.s7_button.setVisible(behavior)
        self.s8_button.setVisible(behavior)
        self.s9_button.setVisible(results)
        self.s10_button.setVisible(results)

    def _bind_page_workspace_openers(self) -> None:
        """Route S2/S4–S10 Browse/Open through the shared workspace controller."""

        opener = self._open_session_from_page_browse
        for page in (
            self.pose_page,
            self.finalization_page,
            self.blob_features_page,
            self.combined_features_page,
            self.behavioral_inference_page,
            self.behavioral_arbitration_page,
            self.results_packaging_page,
            self.behavioral_review_page,
        ):
            bind_workspace_session_opener(page, opener)

    def _open_session_from_page_browse(self, path: Path | str) -> None:
        """Page Browse/Open write-back into ``MainWindow.workspace`` (authoritative)."""

        try:
            self.workspace_controller.open_session_path(
                path,
                require_preprocess=False,
                persist=False,
                remember=True,
            )
        except WorkspaceNavigationBlocked as exc:
            QMessageBox.warning(self, "Cannot change workspace", str(exc))
            self.statusBar().showMessage(str(exc))
        except WorkspaceError as exc:
            QMessageBox.warning(self, "Cannot open session", str(exc))
            self.statusBar().showMessage(str(exc))

    def _remember_session(self, session_root: object) -> None:
        if isinstance(session_root, Path | str) and str(session_root).strip():
            path = Path(session_root).expanduser().resolve(strict=False)
            self._session_root = path
            if not self._syncing_workspace_session:
                # Keep shared WorkspaceContext aligned with shell/S1/S3 browse paths.
                self.workspace_controller.sync_from_legacy_path(
                    path,
                    require_preprocess=False,
                )

    def _workspace_nav_probe(self) -> tuple[bool, bool, bool]:
        """Return (hard_locked, soft_task_running, has_open_s10_draft)."""

        hard_locked = (
            self.pose_page.has_running_task or self.finalization_page.has_running_task
        )
        soft_running = any(
            (
                self.review_page.has_running_task,
                self.blob_features_page.has_running_task,
                self.combined_features_page.has_running_task,
                self.behavioral_inference_page.has_running_task,
                self.behavioral_arbitration_page.has_running_task,
                self.results_packaging_page.has_running_task,
                self.behavioral_review_page.has_running_task,
                self.behavioral_review_controller.has_blocking_mutation(),
            )
        )
        review_state = self.behavioral_review_controller.state
        has_draft = bool(
            getattr(review_state, "draft_open", False)
            or getattr(review_state, "editing_session", None) is not None
        )
        return hard_locked, soft_running, has_draft

    def _on_workspace_changed(self, snap: object) -> None:
        """Mirror discovery root and propagate to bound S1–S10 page controllers.

        Same-root updates refresh UI only (preserve ``selected_*_run_id`` / open
        S10 drafts). Different-root updates invalidate stale session-scoped GUI
        state via ``set_session`` / S3 project reopen. Active scientific jobs keep
        their original source identity; busy pages are skipped with a status note.
        """

        discovery = getattr(snap, "discovery_root", None)
        prior = self._session_root
        review_state = self.behavioral_review_controller.state
        had_open_draft = bool(
            getattr(review_state, "draft_open", False)
            or getattr(review_state, "editing_session", None) is not None
        )
        self._syncing_workspace_session = True
        try:
            if isinstance(discovery, Path):
                self._session_root = discovery
            elif (
                discovery is None
                and self.workspace.project_id is None
                and self.workspace.session_id is None
            ):
                self._session_root = None
            self.behavioral_review_controller.set_workspace_discovery_root(
                self._session_root
            )
            if (
                had_open_draft
                and prior is not None
                and self._session_root != prior
            ):
                try:
                    self.behavioral_review_controller.close_session(release_lock=True)
                except BehavioralReviewUiError as exc:
                    QMessageBox.warning(
                        self,
                        "Cannot release S10 draft",
                        str(exc),
                    )
                    self.statusBar().showMessage(str(exc))
                else:
                    self.statusBar().showMessage(
                        "Workspace changed; S10 draft lock released. "
                        "Re-open the review against the new analysis target "
                        "to continue (journal preserved on disk)."
                    )
            if not self._propagating_workspace_pages:
                self._propagating_workspace_pages = True
                try:
                    self._sync_bound_pages_to_discovery_root(self._session_root)
                finally:
                    self._propagating_workspace_pages = False
        finally:
            self._syncing_workspace_session = False
        self.statusBar().showMessage(self.workspace_controller.status_line())
        # Persist Continuity only after a successful bind (never on failed open).
        if not self._reopening_last_session and self.workspace.analysis_target is not None:
            self._record_continuity_after_successful_bind()

    def _current_continuity_subsystem(self) -> str:
        """Map the visible page to a Continuity subsystem id."""

        current = self.pages.currentWidget()
        if current is self.wizard:
            return "s1"
        if current is self.pose_page:
            return "s2"
        if current is self.s3_shell or current is self.review_page:
            return "s3"
        if current is self.s4_shell or current is self.finalization_page:
            return "s4"
        if current is self.blob_features_page:
            return "s5"
        if current is self.combined_features_page:
            return "s6"
        if current is self.behavioral_inference_page:
            return "s7"
        if current is self.behavioral_arbitration_page:
            return "s8"
        if current is self.results_packaging_page:
            return "s9"
        if current is self.behavioral_review_page:
            return "s10"
        return "s1"

    def _refresh_continuity_summary(self) -> None:
        saved = self._continuity_store.load()
        summary = saved.compact_summary() if saved is not None else None
        self.workspace_selector.set_continuity_summary(summary)

    def _record_continuity_navigation(self, subsystem: str) -> None:
        """Write Continuity after a successful subsystem open (identity + page)."""

        if self._reopening_last_session:
            return
        entry = self.workspace.remember_current()
        if entry is None:
            return
        previous = self._continuity_store.load()
        s10_workspace = None
        if subsystem == "s10":
            s10_workspace = normalize_s10_workspace(
                self.behavioral_review_controller.state.view_mode
            )
        context = ContinuityResumeContext.from_recent_entry(
            entry,
            last_subsystem=subsystem,
            s10_workspace=s10_workspace,
            previous=previous,
        )
        self._continuity_store.save(context)
        self._refresh_continuity_summary()

    def _record_continuity_after_successful_bind(self) -> None:
        """Update Continuity identity after bind; never mix foreign navigation state."""

        entry = self.workspace.remember_current()
        if entry is None:
            return
        previous = self._continuity_store.load()
        if previous is not None and previous.same_session_as(entry):
            subsystem = previous.last_subsystem
            s10_workspace = previous.s10_workspace
        else:
            subsystem = self._current_continuity_subsystem()
            s10_workspace = None
            if subsystem == "s10":
                s10_workspace = normalize_s10_workspace(
                    self.behavioral_review_controller.state.view_mode
                )
        context = ContinuityResumeContext.from_recent_entry(
            entry,
            last_subsystem=subsystem,
            s10_workspace=s10_workspace,
            previous=previous if previous is not None and previous.same_session_as(entry) else None,
        )
        self._continuity_store.save(context)
        self._refresh_continuity_summary()

    def _on_s10_view_mode_changed(self, mode: str) -> None:
        """Persist layout-only S10 workspace when Continuity session still matches."""

        if self._reopening_last_session:
            return
        normalized = normalize_s10_workspace(mode)
        if normalized is None:
            return
        entry = self.workspace.remember_current()
        if entry is None:
            return
        previous = self._continuity_store.load()
        if previous is not None and not previous.same_session_as(entry):
            # Do not attach this session's view mode onto another session's record.
            return
        context = ContinuityResumeContext.from_recent_entry(
            entry,
            last_subsystem="s10",
            s10_workspace=normalized,
            previous=previous,
        )
        self._continuity_store.save(context)
        self._refresh_continuity_summary()

    def reopen_last_session(self) -> None:
        """Explicit Continuity reopen: restore session + subsystem; never science."""

        if self._hard_navigation_blocked():
            QMessageBox.information(
                self,
                "Workspace switch blocked",
                "Cannot reopen the last session while Subsystem 2 or 4 is busy.",
            )
            return

        saved = self._continuity_store.load()
        if saved is None:
            QMessageBox.information(
                self,
                "No Continuity resume",
                "No valid last-session Continuity record is available. "
                "Use Browse… or Open recent to recover.",
            )
            return

        prior_root = self.workspace.discovery_root
        prior_session_id = self.workspace.session_id
        prior_page = self.pages.currentWidget()
        prior_group = self._active_group
        prior_view_mode = self.behavioral_review_controller.state.view_mode

        entry = saved.to_recent_entry()
        proposal = self.workspace.propose_restore(entry, require_paths_ok=True)
        if proposal is None:
            QMessageBox.warning(
                self,
                "Cannot reopen last session",
                f"Saved Continuity session is missing or incomplete:\n"
                f"{saved.session_root}\n\n"
                "Use Browse… or Open recent to recover. Continuity was not applied.",
            )
            return

        self._reopening_last_session = True
        reopen_succeeded = False
        try:
            try:
                self.workspace_controller.activate_recent(entry)
            except WorkspaceNavigationBlocked as exc:
                QMessageBox.information(self, "Workspace switch blocked", str(exc))
                return
            except WorkspaceValidationError as exc:
                QMessageBox.warning(self, "Cannot reopen last session", str(exc))
                self._restore_workspace_after_failed_reopen(
                    prior_root=prior_root,
                    prior_session_id=prior_session_id,
                    prior_page=prior_page,
                    prior_group=prior_group,
                    prior_view_mode=prior_view_mode,
                )
                return
            except WorkspaceError as exc:
                QMessageBox.warning(self, "Cannot reopen last session", str(exc))
                self._restore_workspace_after_failed_reopen(
                    prior_root=prior_root,
                    prior_session_id=prior_session_id,
                    prior_page=prior_page,
                    prior_group=prior_group,
                    prior_view_mode=prior_view_mode,
                )
                return

            try:
                root = self.workspace.discovery_root or saved.discovery_root
                self._open_continuity_subsystem(saved.last_subsystem, root)
                if saved.last_subsystem == "s10":
                    mode = resolve_s10_workspace_for_reopen(saved.s10_workspace)
                    try:
                        self.behavioral_review_controller.set_view_mode(mode)
                    except BehavioralReviewUiError:
                        self.behavioral_review_controller.set_view_mode(
                            VIEW_MODE_TIMELINE
                        )
                    self.behavioral_review_page.refresh_from_state()
            except Exception as exc:  # noqa: BLE001 - reopen must fail closed
                QMessageBox.warning(self, "Cannot reopen last session", str(exc))
                self._restore_workspace_after_failed_reopen(
                    prior_root=prior_root,
                    prior_session_id=prior_session_id,
                    prior_page=prior_page,
                    prior_group=prior_group,
                    prior_view_mode=prior_view_mode,
                )
                return

            self.statusBar().showMessage(
                f"Reopened last session into {saved.last_subsystem.upper()} "
                f"({saved.display_name})."
            )
            reopen_succeeded = True
        finally:
            self._reopening_last_session = False
            # Persist only after a successful reopen pairing.
            if reopen_succeeded and self.workspace.analysis_target is not None:
                self._record_continuity_navigation(saved.last_subsystem)

    def _open_continuity_subsystem(self, subsystem: str, root: Path) -> None:
        """Open a Continuity destination through existing MainWindow open methods."""

        if subsystem == "s1":
            self._remember_session(root)
            self.show_subsystem_1()
            return
        if subsystem == "s2":
            self.open_pose_inference(root)
            return
        if subsystem == "s3":
            self._remember_session(root)
            self.open_tracking_review()
            return
        if subsystem == "s4":
            self.open_pose_finalization(root)
            return
        if subsystem == "s5":
            self.open_blob_features(root)
            return
        if subsystem == "s6":
            self.open_combined_features(root)
            return
        if subsystem == "s7":
            self.open_behavioral_inference(root)
            return
        if subsystem == "s8":
            self.open_behavioral_arbitration(root)
            return
        if subsystem == "s9":
            self.open_results_packaging(root)
            return
        if subsystem == "s10":
            self.open_behavioral_review(root)
            return
        # Unsupported / unexpected payload already filtered at load; land safely.
        self.open_pose_finalization(root)

    def _restore_workspace_after_failed_reopen(
        self,
        *,
        prior_root: Path | None,
        prior_session_id: str | None,
        prior_page: QWidget | None,
        prior_group: str,
        prior_view_mode: str,
    ) -> None:
        """Restore the pre-reopen workspace after a partial Continuity activate.

        Page discovery often soft-locks immediately after ``activate_recent``;
        recovery therefore bypasses soft-nav while still respecting hard locks.
        Continuity persistence remains untouched (caller keeps
        ``_reopening_last_session`` set through this path).
        """

        if prior_root is None and prior_session_id is None:
            return
        if (
            self.workspace.discovery_root == prior_root
            and self.workspace.session_id == prior_session_id
        ):
            return

        restored = False
        if prior_root is not None and prior_root.is_dir():
            hard_locked, _soft, has_draft = self._workspace_nav_probe()
            if hard_locked:
                self.statusBar().showMessage(
                    "Reopen failed; could not restore the previous workspace "
                    "while a hard-locked task is running."
                )
            else:
                try:
                    # Soft-nav bypass is scoped to reopen recovery only.
                    self.workspace.open_session_path(
                        prior_root,
                        require_preprocess=False,
                        register_ephemeral=True,
                        persist=False,
                        request=ContextChangeRequest(
                            kind="session",
                            hard_locked=False,
                            page_task_running=False,
                            has_open_s10_draft=has_draft,
                        ),
                    )
                    restored = (
                        self.workspace.discovery_root == prior_root
                        or (
                            prior_session_id is not None
                            and self.workspace.session_id == prior_session_id
                        )
                    )
                except WorkspaceError as exc:
                    self.statusBar().showMessage(
                        "Reopen failed; could not restore the previous "
                        f"workspace: {exc}"
                    )

        if prior_group:
            self._ensure_group(prior_group)
        if prior_page is not None:
            self.pages.setCurrentWidget(prior_page)
        # Soft-busy discovery from the aborted activate can skip ordinary page
        # sync; force the restored root onto the prior visible page.
        if restored and prior_root is not None:
            self._session_root = prior_root
            bind_page = prior_page
            if bind_page is self.s4_shell:
                bind_page = self.finalization_page
            if bind_page is self.s3_shell or bind_page is self.review_page:
                with contextlib.suppress(Exception):
                    self.review_page.open_project(prior_root)
            elif bind_page is not None and hasattr(bind_page, "set_session"):
                with contextlib.suppress(Exception):
                    bind_page.set_session(prior_root)  # type: ignore[attr-defined]
                    if hasattr(bind_page, "refresh_from_state"):
                        bind_page.refresh_from_state()  # type: ignore[attr-defined]
        mode = normalize_s10_workspace(prior_view_mode) or VIEW_MODE_TIMELINE
        with contextlib.suppress(BehavioralReviewUiError):
            self.behavioral_review_controller.set_view_mode(mode)
            self.behavioral_review_page.refresh_from_state()
        self._update_navigation()
        if restored:
            self.statusBar().showMessage(
                "Reopen failed; previous workspace selection was preserved."
            )

    def _sync_bound_pages_to_discovery_root(self, root: Path | None) -> None:
        """Invalidate or refresh previously bound pages for the shared target."""

        if root is None:
            return
        current = self.pages.currentWidget()
        page_specs: list[tuple[object, str, bool, bool]] = [
            (
                self.pose_page,
                "S2",
                self.pose_page.has_running_task,
                current is self.pose_page,
            ),
            (
                self.finalization_page,
                "S4",
                self.finalization_page.has_running_task,
                current is self.s4_shell or current is self.finalization_page,
            ),
            (
                self.blob_features_page,
                "S5",
                self.blob_features_page.has_running_task,
                current is self.blob_features_page,
            ),
            (
                self.combined_features_page,
                "S6",
                self.combined_features_page.has_running_task,
                current is self.combined_features_page,
            ),
            (
                self.behavioral_inference_page,
                "S7",
                self.behavioral_inference_page.controller.state.task_running,
                current is self.behavioral_inference_page,
            ),
            (
                self.behavioral_arbitration_page,
                "S8",
                self.behavioral_arbitration_page.controller.state.task_running,
                current is self.behavioral_arbitration_page,
            ),
            (
                self.results_packaging_page,
                "S9",
                self.results_packaging_page.controller.state.task_running,
                current is self.results_packaging_page,
            ),
            (
                self.behavioral_review_page,
                "S10",
                (
                    self.behavioral_review_page.controller.state.task_running
                    or self.behavioral_review_controller.has_blocking_mutation()
                ),
                current is self.behavioral_review_page,
            ),
        ]
        for page, name, busy, is_current in page_specs:
            self._apply_shared_root_to_page(
                page,
                subsystem=name,
                busy=busy,
                force_bind=is_current,
            )
        self._apply_shared_root_to_s3(
            force_bind=current is self.s3_shell or current is self.review_page
        )

    def _apply_shared_root_to_page(
        self,
        page: object,
        *,
        subsystem: str,
        busy: bool,
        force_bind: bool,
    ) -> None:
        """Apply ``_session_root`` to one page with same-root / busy guards."""

        root = self._session_root
        if root is None:
            if hasattr(page, "refresh_from_state"):
                page.refresh_from_state()  # type: ignore[attr-defined]
            return
        controller = getattr(page, "controller", None)
        current = controller_session_root(controller) if controller is not None else None
        if same_session_root(current, root):
            page.refresh_from_state()  # type: ignore[attr-defined]
            return
        if current is None and not force_bind:
            # Never-opened pages bind lazily when navigated to (force_bind).
            return
        if busy:
            self.statusBar().showMessage(
                f"Cannot change the {subsystem} session while a task is active."
            )
            if hasattr(page, "refresh_from_state"):
                page.refresh_from_state()  # type: ignore[attr-defined]
            return
        page.set_session(root)  # type: ignore[attr-defined]

    def _apply_shared_root_to_s3(self, *, force_bind: bool) -> None:
        """Keep S3 project discovery aligned with the shared analysis target."""

        root = self._session_root
        if root is None:
            return
        current = controller_session_root(self.review_controller)
        if same_session_root(current, root):
            return
        if current is None and not force_bind:
            return
        if self._hard_navigation_blocked():
            return
        self.review_page.open_project(root)

    def _on_workspace_error(self, title: str, detail: str) -> None:
        QMessageBox.warning(self, title, detail)

    def _s1_completed(self, session_root: object) -> None:
        """Continue directly to S2 after success without starting inference."""

        self.open_pose_inference(session_root)

    def _continue_session_root(self, page: object) -> Path | None:
        """Resolve the session root for a session-only Continue handoff."""

        controller = getattr(page, "controller", None)
        state = getattr(controller, "state", None)
        root = session_root_for_continue(getattr(state, "session_root", None))
        if root is not None:
            return root
        return session_root_for_continue(self._session_root)

    def _continue_s4_to_s5(self) -> None:
        """Navigate S4→S5 with shared session only; never starts S5 science."""

        if self.finalization_page.has_running_task or self._hard_navigation_blocked():
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 4 is busy."
            )
            return
        root = self._continue_session_root(self.finalization_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 5."
            )
            return
        self.open_blob_features(root)

    def _continue_s5_to_s6(self) -> None:
        """Navigate S5→S6 with shared session only; never starts S6 science."""

        if self.blob_features_page.has_running_task or self._hard_navigation_blocked():
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 5 is busy."
            )
            return
        root = self._continue_session_root(self.blob_features_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 6."
            )
            return
        self.open_combined_features(root)

    def _continue_s6_to_s7(self) -> None:
        """Navigate S6→S7 with shared session only; never starts S7 science."""

        if (
            self.combined_features_page.has_running_task
            or self._hard_navigation_blocked()
        ):
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 6 is busy."
            )
            return
        root = self._continue_session_root(self.combined_features_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 7."
            )
            return
        self.open_behavioral_inference(root)

    def _continue_s7_to_s8(self) -> None:
        """Navigate S7→S8 with shared session only; never starts S8 science."""

        if (
            self.behavioral_inference_page.has_running_task
            or self._hard_navigation_blocked()
        ):
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 7 is busy."
            )
            return
        root = self._continue_session_root(self.behavioral_inference_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 8."
            )
            return
        self.open_behavioral_arbitration(root)

    def _continue_s8_to_s9(self) -> None:
        """Navigate S8→S9 with shared session only; never starts S9 science."""

        if (
            self.behavioral_arbitration_page.has_running_task
            or self._hard_navigation_blocked()
        ):
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 8 is busy."
            )
            return
        root = self._continue_session_root(self.behavioral_arbitration_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 9."
            )
            return
        self.open_results_packaging(root)

    def _continue_s9_to_s10(self) -> None:
        """Navigate S9→S10 Timeline with shared session; never opens a draft."""

        if (
            self.results_packaging_page.has_running_task
            or self._hard_navigation_blocked()
        ):
            self.statusBar().showMessage(
                "Cannot continue while Subsystem 9 is busy."
            )
            return
        root = self._continue_session_root(self.results_packaging_page)
        if root is None:
            self.statusBar().showMessage(
                "Bind a session before continuing to Subsystem 10."
            )
            return
        self.open_behavioral_review(root)
        # Increment A: always land in Detailed Timeline (layout only).
        try:
            self.behavioral_review_controller.set_view_mode(VIEW_MODE_TIMELINE)
        except BehavioralReviewUiError as exc:
            self.statusBar().showMessage(str(exc))
        else:
            self.behavioral_review_page.refresh_from_state()
            self._record_continuity_navigation("s10")

    def _show_s3_from_s2(self, handoff: object) -> None:
        if self._hard_navigation_blocked():
            return
        if not isinstance(handoff, S3PoseInput):
            self._show_unexpected_error("Unexpected Subsystem 3 handoff type.")
            return
        self._session_root = handoff.session_root
        s3_run = handoff.existing_s3_run_dir
        if s3_run is None:
            self.s3_message.setText(
                "S2 handoff received, but no completed Subsystem 3 run is available yet.\n\n"
                f"Project: {handoff.session_root}\n"
                f"S2 run: {handoff.selected_run_dir}"
            )
            self.open_tracking_review()
            return
        self.s3_message.setText(
            "Opened Subsystem 3 from the selected S2 run.\n\n"
            f"Project: {handoff.session_root}\n"
            f"S2 run: {handoff.selected_run_dir}\n"
            f"S3 run: {s3_run}\n"
            f"Mode: {handoff.inference_mode or 'unknown'}\n"
            f"QC: {handoff.qc_outcome or 'unknown'}"
        )
        self.open_tracking_review()
        self.review_page.open_run(s3_run)

    def _s3_accepted(self, result: object) -> None:
        """Keep session context after S3 acceptance for an optional S4 handoff."""

        session = getattr(result, "session_root", None)
        if isinstance(session, Path | str) and str(session).strip():
            self._remember_session(session)
        elif self.review_controller.session is not None:
            self._remember_session(self.review_controller.session.session_root)
        tracked = getattr(result, "tracked_pose_path", None)
        self.s3_message.setText(
            "Tracking accepted. Continue to Subsystem 4 to finalize dense pose, "
            "or keep reviewing.\n\n"
            f"Project: {self._session_root}\n"
            f"Accepted pose: {tracked or 'tracked_pose.parquet'}"
        )
        self.statusBar().showMessage(
            "S3 accepted. Subsystem 4 can now discover this accepted run."
        )

    def _browse_s3_project(self) -> None:
        if self._hard_navigation_blocked():
            return
        start = str(self._session_root) if self._session_root is not None else ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Open project/session directory", start
        )
        if not chosen:
            return
        root = Path(chosen)
        self._remember_session(root)
        self.review_page.open_path(root)

    def _browse_s4_project(self) -> None:
        if self._hard_navigation_blocked():
            return
        start = str(self._session_root) if self._session_root is not None else ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Open project/session directory", start
        )
        if not chosen:
            return
        root = Path(chosen)
        self._remember_session(root)
        self.finalization_page.set_session(root)

    def _hard_navigation_blocked(self) -> bool:
        """Return True when S2/S4 tasks require a full navigation lock.

        S5/S6/S7/S8/S9/S10 tasks intentionally do **not** hard-block group or
        S1–S4 navigation. Users may leave Feature Processing / Behavioral
        Inference / Results & Review and return while work continues.
        Source-mutating actions stay page-locked.
        """

        if self.pose_page.has_running_task:
            self.statusBar().showMessage(
                "Navigation is disabled while a Subsystem 2 task is active."
            )
            return True
        if self.finalization_page.has_running_task:
            self.statusBar().showMessage(
                "Navigation is disabled while pose finalization is running."
            )
            return True
        return False

    def _navigation_blocked(self) -> bool:
        """Backward-compatible alias for the S2/S4 hard navigation lock."""

        return self._hard_navigation_blocked()

    def _update_navigation(self) -> None:
        # S2/S4 keep a full lock. S5–S10 tasks leave group and page navigation open.
        hard_lock = (
            self.pose_page.has_running_task or self.finalization_page.has_running_task
        )
        self.group_data_button.setEnabled(not hard_lock)
        self.group_feature_button.setEnabled(not hard_lock)
        self.group_behavior_button.setEnabled(not hard_lock)
        self.group_results_button.setEnabled(not hard_lock)
        self.s1_button.setEnabled(not hard_lock)
        self.s2_button.setEnabled(not hard_lock)
        self.s3_button.setEnabled(not hard_lock)
        self.s4_button.setEnabled(not hard_lock)
        self.s5_button.setEnabled(not hard_lock)
        self.s6_button.setEnabled(not hard_lock)
        self.s7_button.setEnabled(not hard_lock)
        self.s8_button.setEnabled(not hard_lock)
        self.s9_button.setEnabled(not hard_lock)
        self.s10_button.setEnabled(not hard_lock)
        self.s3_back_button.setEnabled(not hard_lock)
        self.open_s3_button.setEnabled(not hard_lock)
        self.s3_continue_s4_button.setEnabled(not hard_lock)
        self.s4_back_button.setEnabled(not hard_lock)
        self.open_s4_button.setEnabled(not hard_lock)

    def _pose_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _pose_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_pose_task:
            self._close_after_pose_task = False
            self.close()

    def _s3_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s3_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s3_task:
            self._close_after_s3_task = False
            self.close()

    def _s4_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s4_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s4_task:
            self._close_after_s4_task = False
            self.close()

    def _s5_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s5_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s5_task:
            self._close_after_s5_task = False
            self.close()

    def _s6_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s6_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s6_task:
            self._close_after_s6_task = False
            self.close()

    def _s7_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s7_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s7_task:
            self._close_after_s7_task = False
            self.close()

    def _s8_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s8_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s8_task:
            self._close_after_s8_task = False
            self.close()

    def _s9_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s9_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s9_task:
            self._close_after_s9_task = False
            self.close()

    def _s10_task_running_changed(self, _running: bool) -> None:
        self._update_navigation()

    def _s10_task_finished(self) -> None:
        self._update_navigation()
        if self._close_after_s10_task:
            self._close_after_s10_task = False
            self.close()

    def _show_unexpected_error(self, message: str) -> None:
        QMessageBox.critical(
            self,
            "Unexpected Error",
            "An unexpected error occurred. Detailed information was preserved "
            f"for future logging.\n\n{message}",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        """Wait for non-cancellable S2/S3/S9/S10 work; cooperatively cancel S1/S4/S5/S6/S7/S8."""

        # Abandon in-flight workspace discovery; never write a partial catalog.
        self.workspace_controller.cancel_background_scan(reason="window closing")
        self.workspace_controller.discard_pending_registration()
        self.workspace_controller.discard_pending_rebind()

        if self.pose_page.has_running_task:
            event.ignore()
            self._close_after_pose_task = True
            self.statusBar().showMessage(
                "A Subsystem 2 task is active and has no safe cancellation hook. "
                "The window remains responsive and will close when the task finishes."
            )
            return
        if self.review_page.has_running_task:
            event.ignore()
            self._close_after_s3_task = True
            self.statusBar().showMessage(
                "S3 open or frame decode is active and has no safe cancellation hook. "
                "The window remains responsive and will close when that work "
                "finishes. A stalled NAS seek may delay shutdown until OpenCV returns."
            )
            return
        if self.finalization_page.has_running_task:
            event.ignore()
            self._close_after_s4_task = True
            message = self.finalization_page.request_cooperative_shutdown()
            self.statusBar().showMessage(message)
            return
        if self.blob_features_page.has_running_task:
            event.ignore()
            self._close_after_s5_task = True
            message = self.blob_features_page.request_cooperative_shutdown()
            self.statusBar().showMessage(message)
            return
        if self.combined_features_page.has_running_task:
            event.ignore()
            self._close_after_s6_task = True
            message = self.combined_features_page.request_cooperative_shutdown()
            self.statusBar().showMessage(message)
            return
        if self.behavioral_inference_page.has_running_task:
            event.ignore()
            self._close_after_s7_task = True
            message = self.behavioral_inference_page.request_cooperative_shutdown()
            self.statusBar().showMessage(message)
            return
        if self.behavioral_arbitration_page.has_running_task:
            event.ignore()
            self._close_after_s8_task = True
            message = self.behavioral_arbitration_page.request_cooperative_shutdown()
            self.statusBar().showMessage(message)
            return
        if self.results_packaging_page.has_running_task:
            event.ignore()
            self._close_after_s9_task = True
            self.statusBar().showMessage(
                "An S9 task is active and has no safe cancellation hook. "
                "The window remains responsive and will close when the task finishes. "
                "Partial packaging artifacts are never published as completed."
            )
            return
        if self.behavioral_review_page.has_running_task:
            event.ignore()
            self._close_after_s10_task = True
            self.statusBar().showMessage(
                "An S10 task is active and has no safe cancellation hook. "
                "The window remains responsive and will close when the task finishes. "
                "Working drafts remain recoverable; partial publishes are never eligible."
            )
            return
        if self.wizard.has_running_tasks():
            if not self._shutdown_requested:
                self._shutdown_requested = True
                self.wizard.request_task_cancellation()
                self.statusBar().showMessage(
                    "Cancelling background preprocessing work before closing…"
                )
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        # Persistent S3 decoder thread is not stopped by QWidget parenting alone.
        # A soft 5 s wait must not be mistaken for completion: keep ownership and
        # defer close until the worker thread actually stops.
        if not self.review_page.shutdown_frame_decoder():
            event.ignore()
            self._close_after_s3_task = True
            self.statusBar().showMessage(
                "S3 decoder shutdown is waiting for an in-flight OpenCV seek. "
                "The window remains open until the worker releases VideoCapture "
                "on its owning thread."
            )
            return
        super().closeEvent(event)
