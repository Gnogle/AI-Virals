"""Video preview, playback controls, clip range editing, and transcript focus."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from clipfinder.audio import validate_video_file

from clipfinder.models import Clip, Transcript


class ThumbnailLabel(QLabel):
    """Display a preview image without distorting its aspect ratio."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._source_pixmap = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #111; color: white;")

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = pixmap
        self._rescale()

    @property
    def has_source_pixmap(self) -> bool:
        return not self._source_pixmap.isNull()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source_pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
            self.clear()
            return
        self.setPixmap(self._source_pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))


class ClipTimeline(QWidget):
    """Timeline with draggable in/out handles and click-to-seek support."""

    rangeChanged = Signal(float, float)
    rangeCommitted = Signal(float, float)
    positionRequested = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(32)
        self.setMouseTracking(True)
        self.duration = 1.0
        self.start = 0.0
        self.end = 1.0
        self.position = 0.0
        self._dragging: str | None = None

    def set_range(self, start: float, end: float, duration: float) -> None:
        self.duration = max(0.01, duration)
        self.start = max(0.0, min(start, self.duration))
        self.end = max(self.start, min(end, self.duration))
        self.update()

    def set_position(self, position: float) -> None:
        self.position = max(0.0, min(position, self.duration))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right = 10.0, max(11.0, self.width() - 10.0)
        y = self.height() / 2
        to_x = lambda time: left + (right - left) * time / self.duration
        painter.setPen(QPen(self.palette().mid().color(), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(left, y), QPointF(right, y))
        painter.setPen(QPen(self.palette().highlight().color(), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(to_x(self.start), y), QPointF(to_x(self.end), y))
        painter.setPen(QPen(self.palette().text().color(), 2))
        for handle in (self.start, self.end):
            x = to_x(handle)
            painter.drawLine(QPointF(x, y - 10), QPointF(x, y + 10))
        painter.setPen(QPen(QColor("#e76f51"), 2))
        cursor_x = to_x(self.position)
        painter.drawLine(QPointF(cursor_x, 2), QPointF(cursor_x, self.height() - 2))

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        requested = self._time_at(event.position().x())
        distances = {"start": abs(requested - self.start), "end": abs(requested - self.end)}
        self._dragging = min(distances, key=distances.get) if min(distances.values()) < self.duration * 0.08 else None
        if self._dragging is None:
            self.positionRequested.emit(requested)
        else:
            self._move_handle(requested)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._move_handle(self._time_at(event.position().x()))

    def mouseReleaseEvent(self, _event) -> None:
        if self._dragging:
            self.rangeCommitted.emit(self.start, self.end)
        self._dragging = None

    def _time_at(self, x: float) -> float:
        ratio = max(0.0, min(1.0, (x - 10) / max(1, self.width() - 20)))
        return ratio * self.duration

    def _move_handle(self, value: float) -> None:
        if self._dragging == "start":
            self.start = min(value, self.end - 0.01)
        elif self._dragging == "end":
            self.end = max(value, self.start + 0.01)
        self.start = max(0.0, self.start)
        self.end = min(self.duration, self.end)
        self.rangeChanged.emit(self.start, self.end)
        self.update()


class PlayerPanel(QWidget):
    """Play the selected source range and highlight transcript words by time."""

    downloadVideoRequested = Signal(bool)
    rangeChanged = Signal(float, float)
    rangeCommitted = Signal(float, float)
    timestampOpened = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.video_widget = QVideoWidget(self)
        self.player.setVideoOutput(self.video_widget)
        self.preview_surface = QWidget(self)
        preview_stack = QStackedLayout(self.preview_surface)
        self.preview_stack = preview_stack
        preview_stack.setStackingMode(QStackedLayout.StackingMode.StackOne)
        preview_stack.addWidget(self.video_widget)
        self.thumbnail_view = ThumbnailLabel(self.preview_surface)
        preview_stack.addWidget(self.thumbnail_view)
        self.preview_status = QLabel("No video loaded. Download a video to preview clips.", self.preview_surface)
        self.preview_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_status.setWordWrap(True)
        self.preview_status.setStyleSheet(
            "background: rgba(20, 24, 28, 125); color: white; padding: 12px;"
        )
        self.preview_status.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        preview_stack.addWidget(self.preview_status)
        self._thumbnail_manager = QNetworkAccessManager(self)
        self._thumbnail_request_id = 0
        self.current_clip: Clip | None = None
        self.transcript: Transcript | None = None
        self._duration = 0.0
        self._has_video_frame = False
        self._show_thumbnail_or_status("No video loaded. Download a video to preview clips.")

        layout = QVBoxLayout(self)
        self.video_widget.setMinimumHeight(190)
        self.preview_surface.setMinimumHeight(190)
        layout.addWidget(self.preview_surface, 3)
        self.frame_strip_content = QWidget()
        self.frame_strip_layout = QHBoxLayout(self.frame_strip_content)
        self.frame_strip_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_strip = QScrollArea()
        self.frame_strip.setWidgetResizable(True)
        self.frame_strip.setFixedHeight(82)
        self.frame_strip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.frame_strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.frame_strip.setWidget(self.frame_strip_content)
        self.frame_strip.hide()
        layout.addWidget(self.frame_strip)
        self._visual_frames: list[tuple[float, Path]] = []
        controls = QHBoxLayout()
        self.play_button = QPushButton("Play clip")
        self.play_button.setEnabled(False)
        self.download_button = QPushButton("Download video for preview")
        self.browser_button = QPushButton("Open in browser")
        self.position_label = QLabel("00:00:00.000")
        controls.addWidget(self.play_button)
        controls.addWidget(self.position_label)
        controls.addStretch(1)
        controls.addWidget(self.download_button)
        controls.addWidget(self.browser_button)
        layout.addLayout(controls)
        self.timeline = ClipTimeline()
        layout.addWidget(self.timeline)
        self.transcript_view = QPlainTextEdit()
        self.transcript_view.setReadOnly(True)
        self.transcript_view.setMaximumHeight(100)
        self.transcript_view.setPlaceholderText("Transcript appears here when available")
        layout.addWidget(self.transcript_view, 1)

        self.play_button.clicked.connect(self.toggle_play)
        self.download_button.clicked.connect(lambda: self.downloadVideoRequested.emit(False))
        self.browser_button.clicked.connect(self._open_browser)
        self.timeline.positionRequested.connect(lambda seconds: self.player.setPosition(round(seconds * 1000)))
        self.timeline.rangeChanged.connect(self._range_changed)
        self.timeline.rangeCommitted.connect(self.rangeCommitted)
        self.player.positionChanged.connect(self._position_changed)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.hasVideoChanged.connect(self._video_availability_changed)
        self.player.videoSink().videoFrameChanged.connect(self._video_frame_changed)
        self.player.mediaStatusChanged.connect(self._media_status_changed)
        self.player.errorOccurred.connect(self._player_error)

    def set_source(self, source: Path | str | None) -> None:
        if source and Path(source).is_file():
            source_path = Path(source).resolve()
            try:
                validate_video_file(source_path)
            except (OSError, RuntimeError) as error:
                self.player.setSource(QUrl())
                self._has_video_frame = False
                self._show_preview_status(str(error))
                self.play_button.setEnabled(self.current_clip is not None)
                self.download_button.hide()
                return
            self._has_video_frame = False
            if self._thumbnail_available():
                self.preview_stack.setCurrentWidget(self.thumbnail_view)
            else:
                self._show_preview_status("Loading video preview…")
            self.play_button.setEnabled(True)
            self.player.setSource(QUrl.fromLocalFile(str(source_path)))
            self.download_button.hide()
        else:
            self.player.setSource(QUrl())
            self._has_video_frame = False
            self._show_thumbnail_or_status("No video loaded. Download a video to preview clips.")
            self.play_button.setEnabled(self.current_clip is not None)
            self.download_button.show()

    def set_thumbnail(self, source: Path | str | None) -> None:
        """Show a local thumbnail or asynchronously fetch a remote image URL."""
        self._thumbnail_request_id += 1
        request_id = self._thumbnail_request_id
        self.thumbnail_view.set_source_pixmap(QPixmap())
        if not source:
            return
        value = str(source)
        if QUrl(value).scheme().lower() in {"http", "https"}:
            reply = self._thumbnail_manager.get(QNetworkRequest(QUrl(value)))

            def image_ready() -> None:
                if request_id == self._thumbnail_request_id:
                    pixmap = QPixmap()
                    pixmap.loadFromData(bytes(reply.readAll()))
                    self.thumbnail_view.set_source_pixmap(pixmap)
                    self._thumbnail_updated()
                reply.deleteLater()

            reply.finished.connect(image_ready)
            return
        pixmap = QPixmap(value)
        if not pixmap.isNull():
            self.thumbnail_view.set_source_pixmap(pixmap)
            self._thumbnail_updated()

    def _thumbnail_available(self) -> bool:
        return self.thumbnail_view.has_source_pixmap

    def _thumbnail_updated(self) -> None:
        if not self._has_video_frame:
            self.preview_stack.setCurrentWidget(
                self.thumbnail_view if self._thumbnail_available() else self.preview_status,
            )

    def _show_preview_status(self, message: str) -> None:
        self.preview_status.setText(message)
        self.preview_stack.setCurrentWidget(self.preview_status)

    def _show_thumbnail_or_status(self, message: str) -> None:
        if self._thumbnail_available():
            self.preview_stack.setCurrentWidget(self.thumbnail_view)
        else:
            self._show_preview_status(message)

    def _video_availability_changed(self, has_video: bool) -> None:
        if not has_video:
            self._media_status_changed(self.player.mediaStatus())

    def _video_frame_changed(self, frame) -> None:
        if frame.isValid():
            self._has_video_frame = True
            self.preview_stack.setCurrentWidget(self.video_widget)

    def _media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if (
            status in {QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia}
            and self.player.source().isValid()
            and not self.player.hasVideo()
        ):
            self._show_thumbnail_or_status(
                "This media has no video stream; audio playback may still be available."
            )

    def _player_error(self, _error, message: str) -> None:
        self._show_preview_status(f"Could not load video preview: {message or 'unknown media error'}")

    def set_clip(self, clip: Clip | None, transcript: Transcript | None = None) -> None:
        self.current_clip = clip
        self.transcript = transcript
        self.play_button.setEnabled(clip is not None)
        if not self.player.source().isValid():
            self._has_video_frame = False
            self._show_thumbnail_or_status("No video loaded. Download a video to preview clips.")
        if transcript:
            self.transcript_view.setPlainText("\n".join(segment.text.strip() for segment in transcript.segments))
        else:
            self.transcript_view.clear()
        if clip:
            duration = max(self._duration, clip.end_seconds, 1)
            self.timeline.set_range(clip.start_seconds, clip.end_seconds, duration)
            self.player.setPosition(round(clip.start_seconds * 1000))
        else:
            self.timeline.set_range(0, 0, max(self._duration, 1))
        self._refresh_frame_strip()

    def set_visual_frames(self, frames: list[tuple[float, Path]]) -> None:
        """Set retained analyzed frames used by the selected clip's thumbnail strip."""
        self._visual_frames = frames
        self._refresh_frame_strip()

    def _refresh_frame_strip(self) -> None:
        while self.frame_strip_layout.count():
            item = self.frame_strip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if self.current_clip is None:
            self.frame_strip.hide()
            return
        matching = [
            (timestamp, path) for timestamp, path in self._visual_frames
            if self.current_clip.start_seconds <= timestamp <= self.current_clip.end_seconds and path.is_file()
        ]
        for timestamp, path in matching:
            label = QLabel()
            label.setFixedSize(104, 64)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pixmap = QPixmap(str(path))
            label.setPixmap(pixmap.scaled(
                label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            ))
            label.setToolTip(f"{timestamp:.3f}s")
            self.frame_strip_layout.addWidget(label)
        self.frame_strip.setVisible(bool(matching))

    def update_clip_range(self, clip: Clip) -> None:
        """Refresh the selected clip bounds without moving playback position."""
        self.current_clip = clip
        self.timeline.set_range(clip.start_seconds, clip.end_seconds, max(self._duration, clip.end_seconds, 1))

    def toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.play_button.setText("Play clip")
        elif self.current_clip:
            if not self.player.source().isValid():
                self.downloadVideoRequested.emit(True)
                return
            if self.player.position() < self.current_clip.start_seconds * 1000 or self.player.position() >= self.current_clip.end_seconds * 1000:
                self.player.setPosition(round(self.current_clip.start_seconds * 1000))
            self.player.play()
            self.play_button.setText("Pause")

    def _duration_changed(self, milliseconds: int) -> None:
        self._duration = milliseconds / 1000
        if self.current_clip:
            self.timeline.set_range(self.current_clip.start_seconds, self.current_clip.end_seconds, max(self._duration, 1))

    def _position_changed(self, milliseconds: int) -> None:
        seconds = milliseconds / 1000
        self.timeline.set_position(seconds)
        hours, remainder = divmod(milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole, millis = divmod(remainder, 1000)
        self.position_label.setText(f"{hours:02d}:{minutes:02d}:{whole:02d}.{millis:03d}")
        if self.current_clip and seconds >= self.current_clip.end_seconds:
            self.player.stop()
            self.play_button.setText("Play clip")
        self._highlight_transcript(seconds)

    def _range_changed(self, start: float, end: float) -> None:
        self.rangeChanged.emit(start, end)

    def _highlight_transcript(self, position: float) -> None:
        if not self.transcript:
            return
        cursor = self.transcript_view.textCursor()
        offset = 0
        for segment in self.transcript.segments:
            line = segment.text.strip()
            if segment.words:
                for word in segment.words:
                    if word.start <= position <= word.end:
                        text_before = "\n".join(item.text.strip() for item in self.transcript.segments[:self.transcript.segments.index(segment)])
                        offset = len(text_before) + (1 if text_before else 0) + max(0, line.find(word.text.strip()))
                        cursor.setPosition(offset)
                        cursor.setPosition(offset + len(word.text.strip()), cursor.MoveMode.KeepAnchor)
                        self.transcript_view.setTextCursor(cursor)
                        return

    def _open_browser(self) -> None:
        if self.current_clip and self.current_clip.url_with_timestamp:
            self.timestampOpened.emit(self.current_clip.url_with_timestamp)