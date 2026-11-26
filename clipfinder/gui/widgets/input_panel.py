"""Source input field with local-file and URL drag/drop support."""

from __future__ import annotations

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QLineEdit


class SourceLineEdit(QLineEdit):
    """Accept dropped media files and HTTP(S) links."""

    sourceDropped = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setPlaceholderText("Paste a video URL or drop a media file here")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return super().dropEvent(event)
        value = urls[0].toLocalFile() or urls[0].toString()
        self.setText(value)
        self.sourceDropped.emit(value)
        event.acceptProposedAction()