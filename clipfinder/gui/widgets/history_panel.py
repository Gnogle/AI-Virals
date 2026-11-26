"""History browser backed by per-video stored JSON files."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget


class HistoryPanel(QWidget):
    """List prior analyses with date and clip count."""

    videoSelected = Signal(str)
    deleteRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.items = QListWidget()
        self.delete_button = QPushButton("Delete entry")
        self.delete_button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.items)
        layout.addWidget(self.delete_button)
        self.items.itemDoubleClicked.connect(self._activate)
        self.items.currentItemChanged.connect(lambda current, _previous: self.delete_button.setEnabled(current is not None))
        self.delete_button.clicked.connect(self._request_delete)

    def set_history(self, entries: list[dict[str, object]]) -> None:
        self.items.clear()
        for entry in entries:
            analyzed_at = entry["analyzed_at"]
            date_text = analyzed_at.strftime("%b %d, %Y") if isinstance(analyzed_at, datetime) else str(analyzed_at)
            item = QListWidgetItem(
                f"{entry['title']}\n{date_text}  ·  {entry['clip_count']} clips"
            )
            item.setData(Qt.ItemDataRole.UserRole, str(entry["video_id"]))
            item.setToolTip(str(entry.get("source_url") or entry["video_id"]))
            self.items.addItem(item)

    def _activate(self, item: QListWidgetItem) -> None:
        self.videoSelected.emit(str(item.data(Qt.ItemDataRole.UserRole)))

    def _request_delete(self) -> None:
        item = self.items.currentItem()
        if item is not None:
            self.deleteRequested.emit(str(item.data(Qt.ItemDataRole.UserRole)))