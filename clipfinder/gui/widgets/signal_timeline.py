"""Compact, cache-backed signal overview beneath the media player."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from clipfinder.models import SignalTrack, SignalValue

TRACK_LABELS = {
    "youtube_heatmap": "Viewer heatmap",
    "chat_rate": "Chat rate",
    "chat_reaction_share": "Chat reactions",
    "loudness": "Loudness surge",
    "speech_rate": "Speech-rate surge",
    "laughter": "Laughter",
    "applause_cheer": "Applause / cheer",
    "dead_air": "Dead air",
}


def downsample_track(track: SignalTrack, max_points: int = 3000) -> SignalTrack:
    """Bound drawing work while preserving each merged block's time extent."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    values = track.values
    if len(values) <= max_points:
        return track
    stride = math.ceil(len(values) / max_points)
    reduced: list[SignalValue] = []
    for offset in range(0, len(values), stride):
        group = values[offset:offset + stride]
        peak = max(group, key=lambda value: value.value)
        reduced.append(SignalValue(
            start_seconds=min(value.start_seconds for value in group),
            end_seconds=max(value.end_seconds for value in group),
            value=peak.value,
            native_bucket_sec=max(value.native_bucket_sec for value in group),
            native_start_seconds=min(
                value.native_start_seconds if value.native_start_seconds is not None else value.start_seconds
                for value in group
            ),
            native_end_seconds=max(
                value.native_end_seconds if value.native_end_seconds is not None else value.end_seconds
                for value in group
            ),
        ))
    return track.model_copy(update={"values": reduced})


class _SignalCanvas(QWidget):
    seekRequested = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(100)
        self.setMouseTracking(True)
        self.tracks: list[SignalTrack] = []
        self.duration = 1.0
        self.view_start = 0.0
        self.view_end = 1.0
        self.clip_start = 0.0
        self.clip_end = 0.0
        self.position = 0.0

    def set_tracks(self, tracks: list[SignalTrack], duration: float) -> None:
        self.tracks = tracks
        self.duration = max(0.01, duration)
        self.view_start = 0.0
        self.view_end = self.duration
        self.setMinimumHeight(max(100, len(tracks) * 22 + 8))
        self.update()

    def set_clip(self, start: float, end: float) -> None:
        self.clip_start, self.clip_end = start, end
        self.update()

    def zoom_to(self, start: float, end: float, context: float) -> None:
        self.view_start = max(0.0, start - context)
        self.view_end = min(self.duration, end + context)
        if self.view_end <= self.view_start:
            self.view_start, self.view_end = 0.0, self.duration
        self.update()

    def show_whole_video(self) -> None:
        self.view_start, self.view_end = 0.0, self.duration
        self.update()

    def set_position(self, seconds: float) -> None:
        self.position = max(0.0, min(seconds, self.duration))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        label_width = 132
        left = float(label_width)
        plot_width = max(1.0, self.width() - left - 4)
        span = max(0.001, self.view_end - self.view_start)
        row_height = max(16.0, (self.height() - 4) / max(1, len(self.tracks)))
        positive = QColor("#2a9d8f") if self.palette().window().color().lightness() < 128 else QColor("#237a70")
        negative = QColor("#d96b5f")
        muted = self.palette().mid().color()
        for row, track in enumerate(self.tracks):
            y = 2 + row * row_height
            label = TRACK_LABELS.get(track.name, track.name.replace("_", " ").title())
            painter.setPen(self.palette().text().color() if track.available else muted)
            painter.drawText(2, int(y), label_width - 8, int(row_height), Qt.AlignmentFlag.AlignVCenter, label)
            painter.fillRect(int(left), int(y + 2), int(plot_width), max(1, int(row_height - 4)), self.palette().alternateBase())
            if not track.available:
                painter.fillRect(int(left), int(y + 2), int(plot_width), max(1, int(row_height - 4)), muted)
                continue
            for value in track.values:
                native_start = value.native_start_seconds if value.native_start_seconds is not None else value.start_seconds
                native_end = value.native_end_seconds if value.native_end_seconds is not None else value.end_seconds
                if native_end <= self.view_start or native_start >= self.view_end:
                    continue
                start = max(native_start, self.view_start)
                end = min(native_end, self.view_end)
                x1 = left + (start - self.view_start) / span * plot_width
                x2 = left + (end - self.view_start) / span * plot_width
                width = max(1, round(x2 - x1))
                height = max(1, round((row_height - 4) * value.value))
                color = negative if track.name == "dead_air" else positive
                block_y = y + 2 if track.name == "dead_air" else y + row_height - 2 - height
                painter.fillRect(round(x1), round(block_y), width, height, color)

        range_x1 = left + (self.clip_start - self.view_start) / span * plot_width
        range_x2 = left + (self.clip_end - self.view_start) / span * plot_width
        painter.setPen(QPen(self.palette().highlight().color(), 1, Qt.PenStyle.DashLine))
        painter.drawRect(round(range_x1), 1, max(1, round(range_x2 - range_x1)), self.height() - 3)
        if self.view_start <= self.position <= self.view_end:
            x = left + (self.position - self.view_start) / span * plot_width
            painter.setPen(QPen(QColor("#e76f51"), 2))
            painter.drawLine(round(x), 0, round(x), self.height())

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.position().x() < 132:
            return super().mousePressEvent(event)
        ratio = (event.position().x() - 132) / max(1, self.width() - 136)
        self.seekRequested.emit(self.view_start + max(0.0, min(1.0, ratio)) * (self.view_end - self.view_start))

    def mouseMoveEvent(self, event) -> None:
        if self.tracks:
            row_height = max(16.0, (self.height() - 4) / len(self.tracks))
            row = max(0, min(len(self.tracks) - 1, int((event.position().y() - 2) / row_height)))
            track = self.tracks[row]
            if not track.available:
                self.setToolTip(f"{TRACK_LABELS.get(track.name, track.name)}: {track.reason or 'Unavailable'}")
                return
        x = max(132.0, min(float(self.width() - 4), event.position().x()))
        seconds = self.view_start + (x - 132) / max(1, self.width() - 136) * (self.view_end - self.view_start)
        self.setToolTip(f"{seconds:0.3f}s")


class SignalTimeline(QWidget):
    """Paint available signal tracks and expose clip framing and player seeking."""

    seekRequested = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Signal timeline"))
        controls.addWidget(QLabel("Context (s)"))
        self.context_seconds = QSpinBox()
        self.context_seconds.setRange(0, 3600)
        self.context_seconds.setValue(30)
        controls.addWidget(self.context_seconds)
        self.whole_video_button = QPushButton("Show whole video")
        controls.addWidget(self.whole_video_button)
        controls.addStretch(1)
        self.legend = QLabel(
            '<span style="color: #237a70">Positive activity</span>  |  '
            '<span style="color: #d96b5f">Dead air (negative)</span>'
        )
        controls.addWidget(self.legend)
        root.addLayout(controls)
        self.canvas = _SignalCanvas(self)
        root.addWidget(self.canvas)
        self._clip = (0.0, 0.0)
        self.canvas.seekRequested.connect(self.seekRequested)
        self.whole_video_button.clicked.connect(self.canvas.show_whole_video)
        self.context_seconds.valueChanged.connect(lambda _value: self.zoom_to_clip())
        self.hide()

    def set_tracks(self, tracks: list[SignalTrack], duration: float) -> None:
        if not tracks:
            self.canvas.set_tracks([], duration)
            self.setToolTip("")
            self.hide()
            return
        self.canvas.set_tracks(tracks, duration)
        self.setToolTip("\n".join(
            f"{TRACK_LABELS.get(track.name, track.name)}: {track.reason or 'unavailable'}"
            for track in tracks if not track.available
        ))
        self.show()
        self.zoom_to_clip()

    def set_clip(self, start: float, end: float) -> None:
        self._clip = (start, end)
        self.canvas.set_clip(start, end)
        self.zoom_to_clip()

    def set_position(self, seconds: float) -> None:
        self.canvas.set_position(seconds)

    def zoom_to_clip(self) -> None:
        self.canvas.zoom_to(*self._clip, self.context_seconds.value())