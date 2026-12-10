"""Read-only animated label gallery for S10 Bulk Review (Sprint 2)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from behavioral_review.bulk_gallery import (
    BulkGalleryCardBinding,
    BulkGalleryPresentation,
    display_label_for_behavior,
)
from behavioral_review.contracts import BULK_GALLERY_DEFAULT_COLUMNS
from ui.widgets.bout_gallery_view import _PreviewPane
from ui.widgets.video_frame_view import fit_image_target_rect


class BulkGalleryCardWidget(QFrame):
    """One immutable bulk-task card (presentation only; no decision controls)."""

    clicked = Signal(str)
    expand_requested = Signal(str)
    hover_changed = Signal(str, bool)

    def __init__(
        self,
        binding: BulkGalleryCardBinding,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.card_id = binding.card_id
        self.task_id_encoded = binding.task_id_encoded
        self._mapping_error = binding.mapping_error
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setStyleSheet(
            "BulkGalleryCardWidget { border: 2px solid #455a64; background: #263238; }"
            "BulkGalleryCardWidget[selected='true'] { border-color: #ffeb3b; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.preview = _PreviewPane()
        layout.addWidget(self.preview, 1)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #ef9a9a; font-size: 11px;")
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        self.id_label = QLabel(binding.display_id)
        self.id_label.setStyleSheet("font-weight: 600; color: #eceff1;")
        layout.addWidget(self.id_label)
        task = binding.task
        self.meta_label = QLabel(
            f"focal {task.focal_id} → {task.partner_id}\n"
            f"start {binding.start_time_sec:.3f}s · "
            f"dur {task.bout_duration_sec:.3f}s"
        )
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet("color: #b0bec5; font-size: 11px;")
        layout.addWidget(self.meta_label)
        expand = QPushButton("Expand")
        expand.setToolTip("Open expanded clip inspection (read-only).")
        expand.clicked.connect(lambda: self.expand_requested.emit(self.card_id))
        layout.addWidget(expand)
        if binding.mapping_error:
            self.set_mapping_error(binding.mapping_error)
        self.setToolTip(
            f"Task {binding.task_id_encoded}\n"
            "Click to select · Expand for larger inspection."
        )
        self._selected = False

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.setProperty("selected", "true" if self._selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def set_preview_frame(self, frame: np.ndarray | None) -> None:
        if self._mapping_error:
            return
        self.preview.set_frame(frame)

    def set_mapping_error(self, message: str | None) -> None:
        self._mapping_error = message
        if message:
            self.error_label.setText(f"Preview unavailable: {message}")
            self.error_label.setVisible(True)
            self.preview.set_frame(None)
        else:
            self.error_label.clear()
            self.error_label.setVisible(False)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.card_id)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.expand_requested.emit(self.card_id)
        super().mouseDoubleClickEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.hover_changed.emit(self.card_id, True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.hover_changed.emit(self.card_id, False)
        super().leaveEvent(event)


class BulkExpandedPreviewDialog(QDialog):
    """Read-only enlarged clip inspection for one immutable bulk task."""

    def __init__(
        self,
        binding: BulkGalleryCardBinding,
        parent: QWidget | None = None,
        *,
        preview_pad_sec: float | None = None,
        preview_clip_duration_sec: float | None = None,
    ) -> None:
        super().__init__(parent)
        self.card_id = binding.card_id
        self.setWindowTitle(
            f"Bulk inspect · {binding.display_id} · "
            f"{display_label_for_behavior(binding.task.behavior_name)}"
        )
        self.resize(720, 540)
        layout = QVBoxLayout(self)
        self.preview = _LargePreviewPane()
        layout.addWidget(self.preview, 1)
        # Minimal bout-versus-context indicator: scientific bout duration is
        # distinct from padded preview clip duration (no overlay framework).
        timing_lines = [
            f"id {binding.display_id}",
            f"task {binding.task_id_encoded}",
            f"focal {binding.task.focal_id} → {binding.task.partner_id}",
            (
                f"bout {binding.start_time_sec:.3f}s · "
                f"bout duration {binding.task.bout_duration_sec:.3f}s "
                f"({binding.task.bout_duration_frames} samples)"
            ),
        ]
        if preview_clip_duration_sec is not None:
            pad = (
                f" (±{float(preview_pad_sec):.1f}s pad)"
                if preview_pad_sec is not None
                else ""
            )
            timing_lines.append(
                f"preview clip {float(preview_clip_duration_sec):.3f}s{pad} "
                "(padded context; not scientific bout length)"
            )
        meta = QLabel("\n".join(timing_lines))
        meta.setWordWrap(True)
        layout.addWidget(meta)
        if binding.mapping_error:
            err = QLabel(f"Preview unavailable: {binding.mapping_error}")
            err.setStyleSheet("color: #c62828;")
            layout.addWidget(err)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_btn is not None:
            close_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

    def set_preview_frame(self, frame: np.ndarray | None) -> None:
        self.preview.set_frame(frame)


class _LargePreviewPane(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame: np.ndarray | None = None
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self._frame = None
        else:
            array = np.asarray(frame)
            if array.ndim != 3 or array.shape[2] != 3 or array.size == 0:
                self._frame = None
            else:
                self._frame = np.ascontiguousarray(array, dtype=np.uint8)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#121212"))
        if self._frame is None:
            painter.setPen(QColor("#757575"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "…")
            return
        height, width = self._frame.shape[:2]
        target = fit_image_target_rect((width, height), (self.width(), self.height()))
        image = QImage(
            self._frame.data,
            width,
            height,
            int(self._frame.strides[0]),
            QImage.Format.Format_BGR888,
        )
        painter.drawImage(target, image)


class BulkLabelGalleryView(QWidget):
    """Scrollable bulk-label gallery with density + expand + hover signals."""

    card_selected = Signal(str)
    expand_requested = Signal(str)
    hover_card_changed = Signal(object)  # card_id | None
    visible_cards_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cards: dict[str, BulkGalleryCardWidget] = {}
        self._bindings: dict[str, BulkGalleryCardBinding] = {}
        self._selected_card_id: str | None = None
        self._columns = int(BULK_GALLERY_DEFAULT_COLUMNS)
        self._hovered_card_id: str | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel("Bulk Review gallery not loaded.")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #90a4ae;")
        root.addWidget(self.status_label)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.verticalScrollBar().valueChanged.connect(self._emit_visible)
        self.content = QWidget()
        self.content.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum
        )
        self.grid_host = QVBoxLayout(self.content)
        self.grid_host.setContentsMargins(4, 4, 4, 4)
        self.grid_host.setSpacing(8)
        self.scroll.setWidget(self.content)
        root.addWidget(self.scroll, 1)

    @property
    def columns(self) -> int:
        return self._columns

    def set_columns(self, columns: int) -> None:
        value = max(1, min(8, int(columns)))
        if value == self._columns:
            return
        self._columns = value
        if self._bindings:
            # Rebuild layout only; preserve bindings/selection.
            selected = self._selected_card_id
            presentation_bindings = tuple(
                self._bindings[cid] for cid in self._cards if cid in self._bindings
            )
            # Prefer stable order from current widgets insertion order.
            ordered = tuple(self._bindings[cid] for cid in self._cards)
            self._rebuild_cards(ordered if ordered else presentation_bindings)
            if selected:
                self.set_selected_card(selected)
            QTimer.singleShot(0, self._emit_visible)

    def set_presentation(
        self,
        presentation: BulkGalleryPresentation | None,
        *,
        selected_card_id: str | None = None,
    ) -> None:
        while self.grid_host.count():
            item = self.grid_host.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cards.clear()
        self._bindings.clear()
        self._selected_card_id = selected_card_id
        self._hovered_card_id = None
        if presentation is None:
            self.content.setMinimumHeight(0)
            self.summary_label.setText("Bulk Review gallery not loaded.")
            self.status_label.setText("")
            self.visible_cards_changed.emit(())
            return

        label = presentation.behavior_name
        display = display_label_for_behavior(label) if label else "(none)"
        self.summary_label.setText(
            f"Bulk Review · {display} · "
            f"{presentation.displayed_task_count} shown / "
            f"{presentation.label_task_count} in label · "
            f"inventory {presentation.inventory.n_tasks} tasks"
        )
        if presentation.empty_reason:
            self.status_label.setText(self._empty_message(presentation))
        elif presentation.mapping_errors:
            self.status_label.setText(
                f"{len(presentation.mapping_errors)} clip mapping warning(s); "
                "tasks remain listed."
            )
        else:
            self.status_label.setText("Read-only inspection · no scientific edits.")

        self._rebuild_cards(presentation.bindings)
        if (
            self._selected_card_id is not None
            and self._selected_card_id not in self._cards
        ):
            self._selected_card_id = None
        if self._selected_card_id is not None:
            self._cards[self._selected_card_id].set_selected(True)
        self._refresh_content_geometry()
        QTimer.singleShot(0, self._emit_visible)

    def apply_preview_frame(self, card_id: str, frame: np.ndarray | None) -> None:
        widget = self._cards.get(card_id)
        if widget is None:
            return
        if not isValid(widget):
            self._cards.pop(card_id, None)
            return
        try:
            widget.set_preview_frame(frame)
        except RuntimeError:
            self._cards.pop(card_id, None)

    def set_selected_card(self, card_id: str | None) -> None:
        if self._selected_card_id and self._selected_card_id in self._cards:
            self._cards[self._selected_card_id].set_selected(False)
        if card_id and card_id in self._cards:
            self._selected_card_id = card_id
            self._cards[card_id].set_selected(True)
        else:
            self._selected_card_id = None

    def selected_card_id(self) -> str | None:
        return self._selected_card_id

    def hovered_card_id(self) -> str | None:
        return self._hovered_card_id

    def visible_card_ids(self) -> tuple[str, ...]:
        visible: list[str] = []
        viewport = self.scroll.viewport().rect()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return ()
        for card_id, widget in self._cards.items():
            if not isValid(widget):
                continue
            if widget.width() < 32 or widget.height() < 64:
                continue
            top_left = widget.mapTo(self.scroll.viewport(), widget.rect().topLeft())
            bottom_right = widget.mapTo(
                self.scroll.viewport(), widget.rect().bottomRight()
            )
            card_rect = widget.rect()
            card_rect.moveTopLeft(top_left)
            card_rect.setBottomRight(bottom_right)
            if card_rect.intersects(viewport):
                visible.append(card_id)
        return tuple(visible)

    def binding_for_card(self, card_id: str) -> BulkGalleryCardBinding | None:
        return self._bindings.get(card_id)

    def _rebuild_cards(self, bindings: tuple[BulkGalleryCardBinding, ...]) -> None:
        while self.grid_host.count():
            item = self.grid_host.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cards.clear()
        self._bindings = {b.card_id: b for b in bindings}
        wrap = QWidget()
        grid = QGridLayout(wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        for i, binding in enumerate(bindings):
            widget = BulkGalleryCardWidget(binding)
            widget.clicked.connect(self._on_card_clicked)
            widget.expand_requested.connect(self.expand_requested.emit)
            widget.hover_changed.connect(self._on_hover_changed)
            self._cards[binding.card_id] = widget
            grid.addWidget(widget, i // self._columns, i % self._columns)
        self.grid_host.addWidget(wrap)
        self.grid_host.addStretch(1)
        self._refresh_content_geometry()

    def _on_card_clicked(self, card_id: str) -> None:
        self.set_selected_card(card_id)
        self.card_selected.emit(card_id)

    def _on_hover_changed(self, card_id: str, entered: bool) -> None:
        if entered:
            self._hovered_card_id = card_id
            self.hover_card_changed.emit(card_id)
        else:
            if self._hovered_card_id == card_id:
                self._hovered_card_id = None
                self.hover_card_changed.emit(None)

    def _emit_visible(self, *_args: object) -> None:
        self.visible_cards_changed.emit(self.visible_card_ids())

    def _refresh_content_geometry(self) -> None:
        layout = self.content.layout()
        if layout is None:
            return
        viewport_w = max(1, int(self.scroll.viewport().width()))
        self.content.setMinimumWidth(viewport_w)
        layout.activate()
        self.content.adjustSize()
        hint_h = max(
            int(layout.sizeHint().height()),
            int(layout.totalMinimumSize().height()),
            int(self.content.sizeHint().height()),
            int(self.content.height()),
        )
        if hint_h < 64 and self._cards:
            rows = (len(self._cards) + self._columns - 1) // self._columns
            hint_h = max(hint_h, rows * 160 + max(1, len(self._cards)) * 8)
        self.content.setMinimumHeight(max(1, hint_h))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._cards:
            self._refresh_content_geometry()
        self._emit_visible()

    @staticmethod
    def _empty_message(presentation: BulkGalleryPresentation) -> str:
        reason = presentation.empty_reason
        if reason == "no_reviewable_behavior":
            return "No reviewable exclusive behaviors in this source inventory."
        if reason == "label_not_in_inventory":
            return f"Behavior {presentation.behavior_name!r} is not in the inventory."
        if reason == "no_tasks_matching_filter":
            return "No tasks match the current focal filter."
        if reason == "unsupported_clip_mapping":
            return "Clip mapping unavailable for the displayed tasks."
        return "No bulk gallery tasks to display."
