"""Paged feedback review UI; event interpretation lives in clipfinder.feedback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from clipfinder.feedback import EVENT_TYPES, LABEL_MAPPING, export_feedback_labels, summarize_feedback
from clipfinder.storage import ClipStorage

PAGE_SIZE = 200
HEADERS = ("Video", "Clip", "Event", "Date", "Rating", "Derived label")


class FeedbackTableModel(QAbstractTableModel):
    """Fetch feedback in bounded pages so large histories do not populate the view at once."""

    def __init__(self, storage: ClipStorage, parent=None) -> None:
        super().__init__(parent)
        self.storage = storage
        self.video_id: str | None = None
        self.event_type: str | None = None
        self._events: list[dict[str, Any]] = []
        self._total = 0
        self.reload()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._events)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._events):
            return None
        event = self._events[index.row()]
        snapshot = event.get("snapshot") or {}
        if role == Qt.ItemDataRole.UserRole:
            return event
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        values = (
            event["video_id"], snapshot.get("title") or event["clip_id"], event["event_type"],
            event["created_at"], event.get("rating") or "",
            LABEL_MAPPING.get(str(event["event_type"]), ""),
        )
        return values[index.column()]

    def canFetchMore(self, parent: QModelIndex = QModelIndex()) -> bool:
        return not parent.isValid() and len(self._events) < self._total

    def fetchMore(self, parent: QModelIndex = QModelIndex()) -> None:
        if parent.isValid() or not self.canFetchMore():
            return
        events = self.storage.list_feedback(
            video_id=self.video_id, event_type=self.event_type, limit=PAGE_SIZE, offset=len(self._events),
        )
        if not events:
            self._total = len(self._events)
            return
        first = len(self._events)
        self.beginInsertRows(QModelIndex(), first, first + len(events) - 1)
        self._events.extend(events)
        self.endInsertRows()

    def set_filters(self, video_id: str | None, event_type: str | None) -> None:
        self.video_id, self.event_type = video_id, event_type
        self.reload()

    def reload(self) -> None:
        self.beginResetModel()
        self._events = []
        self._total = self.storage.count_feedback(video_id=self.video_id, event_type=self.event_type)
        self.endResetModel()
        self.fetchMore()


class FeedbackPanel(QWidget):
    """Review, filter, summarize, delete, and export local feedback events."""

    def __init__(self, storage: ClipStorage, parent=None) -> None:
        super().__init__(parent)
        self.storage = storage
        self.model = FeedbackTableModel(storage, self)
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.video_filter = QComboBox()
        self.video_filter.addItem("All videos", None)
        for video_id in storage.feedback_video_ids():
            self.video_filter.addItem(video_id, video_id)
        self.event_filter = QComboBox()
        self.event_filter.addItem("All event types", None)
        for event_type in EVENT_TYPES:
            self.event_filter.addItem(event_type, event_type)
        self.delete_selected_button = QPushButton("Delete selected events")
        self.delete_video_button = QPushButton("Delete all for video")
        self.delete_all_button = QPushButton("Delete all feedback")
        self.export_button = QPushButton("Export labels…")
        for widget in (self.video_filter, self.event_filter, self.delete_selected_button,
                       self.delete_video_button, self.delete_all_button, self.export_button):
            filters.addWidget(widget)
        layout.addLayout(filters)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setSortingEnabled(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.video_filter.currentIndexChanged.connect(self._filters_changed)
        self.event_filter.currentIndexChanged.connect(self._filters_changed)
        self.delete_selected_button.clicked.connect(self._delete_selected)
        self.delete_video_button.clicked.connect(self._delete_video)
        self.delete_all_button.clicked.connect(self._delete_all)
        self.export_button.clicked.connect(self._export_labels)
        self._update_summary()

    def refresh(self) -> None:
        selected_video = self.video_filter.currentData()
        selected_type = self.event_filter.currentData()
        self.video_filter.blockSignals(True)
        known_videos = self.storage.feedback_video_ids()
        self.video_filter.clear()
        self.video_filter.addItem("All videos", None)
        for video_id in known_videos:
            self.video_filter.addItem(video_id, video_id)
        index = self.video_filter.findData(selected_video)
        self.video_filter.setCurrentIndex(max(0, index))
        self.video_filter.blockSignals(False)
        self.model.set_filters(self.video_filter.currentData(), selected_type)
        self._update_summary()

    def _filters_changed(self, *_args) -> None:
        self.model.set_filters(self.video_filter.currentData(), self.event_filter.currentData())
        self._update_summary()

    def _update_summary(self) -> None:
        all_events = self.storage.list_feedback()
        selected_video = self.video_filter.currentData()
        selected_events = [event for event in all_events if event["video_id"] == selected_video] if selected_video else all_events
        all_summary = summarize_feedback(all_events)
        selected_summary = summarize_feedback(selected_events)
        self.summary.setText("\n".join((
            self._summary_block(f"Selected video: {selected_video or 'All videos'}", selected_summary),
            self._summary_block("All feedback", all_summary),
        )))

    @classmethod
    def _summary_block(cls, label: str, summary: dict[str, Any]) -> str:
        counts = ", ".join(
            f"{event_type}: {count}" for event_type, count in summary["event_counts"].items()
        )
        agreement = " | ".join(
            f"Top {top_n}: {cls._agreement_text(summary['ranking_agreement'][f'top_{top_n}'])}"
            for top_n in (3, 5, 10)
        )
        warning = " | Fewer than 20 rated clips; treat agreement as a small-sample signal." if summary["small_sample_warning"] else ""
        return (
            f"{label} | videos with positive labels: {summary['videos_with_positive_label']}\n"
            f"{counts}\nRated clips: {summary['rated_clips']} | {agreement}{warning}"
        )

    @staticmethod
    def _agreement_text(values: dict[str, Any]) -> str:
        share = values["share_good"]
        return f"{share:.0%} good (n={values['sample_size']})" if share is not None else f"no rated clips (n={values['sample_size']})"

    def _confirm(self, title: str, question: str) -> bool:
        return QMessageBox.question(
            self, title, question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def _delete_selected(self) -> None:
        ids = [int(self.model.data(index, Qt.ItemDataRole.UserRole)["id"]) for index in self.table.selectionModel().selectedRows()]
        if ids and self._confirm("Delete feedback events", f"Delete {len(ids)} selected feedback event(s)?"):
            self.storage.delete_feedback(ids)
            self.refresh()

    def _delete_video(self) -> None:
        video_id = self.video_filter.currentData()
        if video_id and self._confirm("Delete video feedback", f"Delete all feedback for '{video_id}'?"):
            self.storage.delete_feedback(video_id=video_id)
            self.refresh()

    def _delete_all(self) -> None:
        if self._confirm("Delete all feedback", "Permanently delete all feedback events?"):
            self.storage.delete_feedback()
            self.refresh()

    def _export_labels(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export feedback labels", "feedback-labels.json", "JSON (*.json)")
        if not path:
            return
        report = export_feedback_labels(self.storage, Path(path))
        QMessageBox.information(
            self, "Feedback labels exported",
            f"Wrote {report['moments_written']} moment(s) for {report['videos_written']} video(s).\n"
            f"Rejected/skipped details: {report['sidecar_path']}",
        )