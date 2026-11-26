"""Stage status, overall progress, ETA, and live log panel."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

STAGES = ("download", "audio", "transcribe", "analyze", "merge", "visual", "trends", "signals", "rank", "store")


class ProgressPanel(QWidget):
    """Show stages, weighted aggregate progress, elapsed time, and transcription ETA."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        self.overall = QProgressBar()
        self.overall.setRange(0, 100)
        self.overall.setFormat("%p%")
        root.addWidget(self.overall)
        grid = QGridLayout()
        self.stage_labels: dict[str, QLabel] = {}
        self.stage_names: dict[str, QLabel] = {}
        for row, stage in enumerate(STAGES):
            name = QLabel(stage.title())
            status = QLabel("Pending")
            self.stage_names[stage] = name
            self.stage_labels[stage] = status
            if stage in {"visual", "trends", "signals"}:
                name.hide()
                status.hide()
            grid.addWidget(name, row // 4, (row % 4) * 2)
            grid.addWidget(status, row // 4, (row % 4) * 2 + 1)
        root.addLayout(grid)
        self.signal_provider_status = QLabel()
        self.signal_provider_status.setWordWrap(True)
        self.signal_provider_status.hide()
        root.addWidget(self.signal_provider_status)
        self.warning_banner = QLabel()
        self.warning_banner.setWordWrap(True)
        self.warning_banner.setVisible(False)
        self.warning_toggle = QToolButton()
        self.warning_toggle.setText("Show analysis warnings")
        self.warning_toggle.setCheckable(True)
        self.warning_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.warning_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.warning_toggle.setVisible(False)
        self.warning_details = QPlainTextEdit()
        self.warning_details.setReadOnly(True)
        self.warning_details.setMaximumHeight(110)
        self.warning_details.setVisible(False)
        root.addWidget(self.warning_banner)
        root.addWidget(self.warning_toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        root.addWidget(self.warning_details)
        self.warning_toggle.toggled.connect(self.warning_details.setVisible)
        self.warning_toggle.toggled.connect(
            lambda checked: self.warning_toggle.setText(
                "Hide analysis warnings" if checked else "Show analysis warnings"
            )
        )
        self.elapsed = QLabel("Elapsed 00:00")
        self.total_duration = QLabel("Total analysis time --")
        self.eta = QLabel("Transcription ETA --")
        self.visual_eta = QLabel("Visual ETA --")
        self.visual_eta.hide()
        root.addWidget(self.elapsed)
        root.addWidget(self.total_duration)
        root.addWidget(self.eta)
        root.addWidget(self.visual_eta)
        self.log_toggle = QPushButton("Show log")
        self.log_toggle.setCheckable(True)
        root.addWidget(self.log_toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setVisible(False)
        root.addWidget(self.log_view)
        self.log_toggle.toggled.connect(self.log_view.setVisible)
        self.log_toggle.toggled.connect(lambda checked: self.log_toggle.setText("Hide log" if checked else "Show log"))
        self._stage_percent = {stage: 0 for stage in STAGES}
        self._visual_enabled = False
        self._trends_enabled = False
        self._started_at = 0.0
        self._transcribe_started = 0.0
        self._visual_started = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_elapsed)

    def begin(
        self,
        visual_enabled: bool = False,
        trends_enabled: bool = False,
        signals_enabled: bool = False,
    ) -> None:
        """Reset stage state and start the elapsed timer."""
        self._stage_percent = {stage: 0 for stage in STAGES}
        self._visual_enabled = visual_enabled
        self._trends_enabled = trends_enabled
        self._signals_enabled = signals_enabled
        self.stage_names["visual"].setVisible(visual_enabled)
        self.stage_labels["visual"].setVisible(visual_enabled)
        self.stage_names["trends"].setVisible(trends_enabled)
        self.stage_labels["trends"].setVisible(trends_enabled)
        self.stage_names["signals"].setVisible(signals_enabled)
        self.stage_labels["signals"].setVisible(signals_enabled)
        self.signal_provider_status.setVisible(signals_enabled)
        self._signal_providers = {name: "Pending" for name in ("viewer", "audio", "sound events")}
        self._render_signal_provider_status()
        self.visual_eta.setVisible(visual_enabled)
        self.set_warnings([])
        self._started_at = time.monotonic()
        self._transcribe_started = 0.0
        self._visual_started = 0.0
        self.log_view.clear()
        for label in self.stage_labels.values():
            label.setText("Pending")
        self.overall.setValue(0)
        self.total_duration.setText("Total analysis time --")
        self.eta.setText("Transcription ETA --")
        self._timer.start(1000)
        self._update_elapsed()

    def update_stage(self, stage: str, percent: int, message: str) -> None:
        """Update one stage status and the aggregate progress value."""
        if stage not in self.stage_labels:
            return
        percent = max(0, min(100, percent))
        if stage == "transcribe" and percent and not self._transcribe_started:
            self._transcribe_started = time.monotonic()
        if stage == "visual" and percent and not self._visual_started:
            self._visual_started = time.monotonic()
        self._stage_percent[stage] = max(self._stage_percent[stage], percent)
        skipped_with_warning = stage == "trends" and "skipped after warning" in message.casefold()
        status = (
            "Skipped with warning" if skipped_with_warning
            else "Done" if percent == 100
            else ("Running" if percent > 0 or message else "Pending")
        )
        self.stage_labels[stage].setText(status if not message else f"{status}: {message}")
        if stage == "signals":
            lowered = message.casefold()
            if any(token in lowered for token in ("youtube_heatmap", "youtube_chat_replay", "chat_import", "heatmap", "chat replay")):
                provider = "viewer"
            elif any(token in lowered for token in ("yamnet", "sound_events", "laughter", "applause")):
                provider = "sound events"
            elif any(token in lowered for token in ("loudness", "dead_air", "speech_rate", "audio")):
                provider = "audio"
            elif "prefilter" in lowered:
                provider = None
            else:
                provider = None
            if provider:
                self._signal_providers[provider] = "Done" if percent == 100 else "Running"
            self._render_signal_provider_status()
        visible_stages = [
            name for name in STAGES
            if (name != "visual" or self._visual_enabled)
            and (name != "trends" or self._trends_enabled)
            and (name != "signals" or self._signals_enabled)
        ]
        self.overall.setValue(round(sum(self._stage_percent[name] for name in visible_stages) / len(visible_stages)))
        if stage == "transcribe" and 0 < percent < 100 and self._transcribe_started:
            elapsed = time.monotonic() - self._transcribe_started
            remaining = elapsed * (100 - percent) / percent
            self.eta.setText(f"Transcription ETA {self._format_duration(remaining)}")
        elif stage == "transcribe" and percent >= 100:
            self.eta.setText("Transcription complete")
        if stage == "visual" and 0 < percent < 100 and self._visual_started:
            elapsed = time.monotonic() - self._visual_started
            remaining = elapsed * (100 - percent) / percent
            self.visual_eta.setText(f"Visual ETA {self._format_duration(remaining)}")
        elif stage == "visual" and percent >= 100:
            self.visual_eta.setText("Visual analysis complete")

    def append_log(self, message: str) -> None:
        """Append a worker log line safely through the receiving Qt signal."""
        self.log_view.appendPlainText(message)

    def _render_signal_provider_status(self) -> None:
        values = getattr(self, "_signal_providers", {})
        self.signal_provider_status.setText("Signals: " + " | ".join(
            f"{name.title()}: {values.get(name, 'Pending')}" for name in ("viewer", "audio", "sound events")
        ))

    def set_warnings(self, warnings: list[object]) -> None:
        """Show stage-tagged warnings and legacy warning strings."""
        cleaned: list[str] = []
        tagged = False
        for item in warnings:
            if isinstance(item, dict):
                tagged = True
                message = str(item.get("message", "")).strip()
                if message:
                    stage = str(item.get("stage", "analysis")).strip().title()
                    level = str(item.get("level", "warning")).strip().upper()
                    cleaned.append(f"{stage} [{level}]: {message}")
            elif str(item).strip():
                cleaned.append(str(item))
        has_warnings = bool(cleaned)
        has_warning_level = any(
            isinstance(item, dict) and str(item.get("level", "warning")) == "warning"
            for item in warnings
        )
        self.warning_banner.setText(
            (
                (
                    f"Analysis completed with {len(cleaned)} warning(s); unavailable stages were skipped where applicable."
                    if has_warning_level else
                    f"Optional data unavailable in {len(cleaned)} stage(s); analysis continued."
                ) if tagged else
                f"Analysis completed with {len(cleaned)} warning(s)."
            )
            if has_warnings else ""
        )
        severity = "warning" if has_warning_level or not tagged else "info"
        self.warning_banner.setProperty("severity", severity)
        self.warning_banner.setStyleSheet(
            "QLabel { background-color: #fff3cd; color: #664d03; border-left: 4px solid #d99b00; padding: 6px; }"
            if severity == "warning" else
            "QLabel { background-color: #e8f4fb; color: #17445e; border-left: 4px solid #3182a8; padding: 6px; }"
        )
        self.warning_details.setPlainText("\n".join(cleaned))
        self.warning_banner.setVisible(has_warnings)
        self.warning_toggle.setVisible(has_warnings)
        if not has_warnings:
            self.warning_toggle.setChecked(False)

    def stop(self) -> None:
        """Stop elapsed-time updates and retain the completed run duration."""
        self._timer.stop()
        if self._started_at:
            elapsed = time.monotonic() - self._started_at
            formatted = self._format_duration(elapsed)
            self.elapsed.setText(f"Elapsed {formatted}")
            self.total_duration.setText(f"Total analysis time {formatted}")
            self._started_at = 0.0

    def _update_elapsed(self) -> None:
        if self._started_at:
            self.elapsed.setText(f"Elapsed {self._format_duration(time.monotonic() - self._started_at)}")

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"