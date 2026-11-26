"""Main Clip Finder desktop window."""

from __future__ import annotations

import json
import logging
import os
import sys
from copy import deepcopy
from time import monotonic
from pathlib import Path
from threading import Event
from typing import Any
from urllib.parse import urlparse

from PySide6.QtCore import QSignalBlocker, QSettings, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressDialog,
    QPlainTextEdit,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from clipfinder.gui.models.clips_model import ClipsTableModel, format_edit_time, parse_edit_time
from clipfinder import __version__
from clipfinder.gui.widgets.history_panel import HistoryPanel
from clipfinder.gui.widgets.feedback_panel import FeedbackPanel
from clipfinder.gui.widgets.input_panel import SourceLineEdit
from clipfinder.gui.widgets.progress_panel import ProgressPanel
from clipfinder.gui.widgets.player_panel import PlayerPanel
from clipfinder.gui.widgets.signal_timeline import SignalTimeline
from clipfinder.gui.workers import AnalysisWorker
from clipfinder.models import Clip, SignalTrack, SourceMetadata, Transcript
from clipfinder.storage import ClipStorage

LOGGER = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Coordinate the UI and background workers while keeping pipeline work off-thread."""

    auxiliaryResult = Signal(object, object)
    auxiliaryProgress = Signal(object, int, str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Clip Finder {__version__}")
        self.resize(1240, 820)
        self.settings = QSettings()
        self.output_dir = Path(str(self.settings.value("output_dir", "output")))
        self._thread: QThread | None = None
        self._worker: AnalysisWorker | None = None
        self._cancel_event: Event | None = None
        self._close_when_done = False
        self._metadata: SourceMetadata | None = None
        self._config: dict[str, Any] = {}
        self._aux_threads: list[tuple[QThread, Any]] = []
        self._update_check_running = False
        self._preview_download_active = False
        self._timeline_drag_active = False
        self._timeline_drag_original: tuple[str, float, float] | None = None
        self._pending_retimes: dict[str, tuple[float, float]] = {}
        self.auxiliaryResult.connect(self._dispatch_auxiliary_result, Qt.ConnectionType.QueuedConnection)
        self.auxiliaryProgress.connect(self._dispatch_auxiliary_progress, Qt.ConnectionType.QueuedConnection)
        self.model = ClipsTableModel()
        self._build_ui()
        self.model.clipsChanged.connect(self._persist_current)
        self.model.dataChanged.connect(self._clip_edited)
        self.model.boundsEdited.connect(self._retime_cell_committed)
        self._retime_timer = QTimer(self)
        self._retime_timer.setSingleShot(True)
        self._retime_timer.setInterval(750)
        self._retime_timer.timeout.connect(self._flush_retime_events)
        if not self.settings.contains("feedback_notice_seen"):
            self.statusBar().showMessage(
                "Feedback is stored locally in the clip database; review, export, or delete it in the Feedback tab. Nothing is sent.",
                12000,
            )
            self.settings.setValue("feedback_notice_seen", True)
        self._refresh_history()
        geometry = self.settings.value("window_geometry")
        if geometry:
            self.restoreGeometry(geometry)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        header = QHBoxLayout()
        title = QLabel("CLIP FINDER")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        header.addWidget(title)
        header.addStretch(1)
        self.update_button = QPushButton("Check for updates")
        self.update_button.setToolTip("Check whether a newer Clip Finder version is available")
        header.addWidget(self.update_button)
        self.settings_button = QPushButton("Settings…")
        header.addWidget(self.settings_button)
        root.addLayout(header)

        from clipfinder.config import load_config

        saved_config = load_config()
        self._config = deepcopy(saved_config)
        saved_visual = saved_config.get("visual_analysis", {})
        saved_trends = saved_config.get("trends", {})
        saved_signals = saved_config.get("signals", {})
        input_row = QHBoxLayout()
        self.source = SourceLineEdit()
        self.browse_button = QPushButton("Browse…")
        self.probe_signals_button = QPushButton("Check signals for this URL")
        self.probe_signals_button.setToolTip("Check viewer-signal metadata only; this does not download media.")
        self.probe_signals_button.setVisible(bool(saved_signals.get("enabled", False)))
        self.analyze_button = QPushButton("Analyze")
        self.visual_checkbox = QCheckBox("AI video analysis")
        self.visual_checkbox.setToolTip("Analyze sampled video frames with a vision model; this downloads video for URL sources.")
        self.visual_checkbox.setChecked(bool(saved_visual.get("enabled", False)))
        self.trends_checkbox = QCheckBox("Trend-aware ranking")
        self.trends_checkbox.setToolTip(
            "Looks up popularity of short key phrases from your best candidate clips and applies a small, capped ranking boost. Off by default."
        )
        self.trends_checkbox.setChecked(bool(saved_trends.get("enabled", False)))
        self.signals_checkbox = QCheckBox("Use viewer and audio signals")
        self.signals_checkbox.setToolTip(
            "Uses replay heatmaps and chat activity where the platform provides them, plus audio loudness, speech rate, and optional laughter/applause detection, as hints and a small capped ranking boost. Off by default."
        )
        self.signals_checkbox.setChecked(bool(saved_signals.get("enabled", False)))
        input_row.addWidget(self.source, 1)
        input_row.addWidget(self.browse_button)
        input_row.addWidget(self.visual_checkbox)
        input_row.addWidget(self.trends_checkbox)
        input_row.addWidget(self.signals_checkbox)
        input_row.addWidget(self.probe_signals_button)
        input_row.addWidget(self.analyze_button)
        root.addLayout(input_row)
        self.context_edit = QPlainTextEdit()
        self.context_edit.setPlaceholderText(
            "Optional context for the AI: who is speaking, the topic, or which moments to prioritize"
        )
        self.context_edit.setMaximumHeight(68)
        root.addWidget(self.context_edit)
        self.progress_panel = ProgressPanel()
        root.addWidget(self.progress_panel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        history_container = QWidget()
        history_layout = QVBoxLayout(history_container)
        history_layout.addWidget(QLabel("History"))
        self.history = HistoryPanel()
        history_layout.addWidget(self.history)
        splitter.addWidget(history_container)

        result_container = QWidget()
        result_layout = QVBoxLayout(result_container)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Moments"))
        toolbar.addStretch(1)
        self.add_button = QPushButton("Add clip")
        self.delete_button = QPushButton("Delete")
        self.rate_good_button = QPushButton("👍")
        self.rate_good_button.setToolTip("Rate selected clips as good (Alt+Shift+G)")
        self.rate_good_button.setAccessibleName("Rate good")
        self.rate_bad_button = QPushButton("👎")
        self.rate_bad_button.setToolTip("Rate selected clips as bad (Alt+Shift+B)")
        self.rate_bad_button.setAccessibleName("Rate bad")
        self.clear_rating_button = QPushButton("Clear rating")
        self.clear_rating_button.setToolTip("Remove the selected clips' current feedback rating")
        self.log_feedback_checkbox = QCheckBox("Log feedback")
        self.log_feedback_checkbox.setChecked(bool(self.settings.value("log_feedback", True, type=bool)))
        self.log_feedback_checkbox.setToolTip("Store feedback events locally in this clip database")
        self.copy_button = QPushButton("Copy link")
        self.export_selected_button = QPushButton("Export selected")
        self.export_all_button = QPushButton("Export all")
        self.export_data_button = QPushButton("Export data…")
        for button in (
            self.add_button, self.delete_button, self.rate_good_button, self.rate_bad_button,
            self.clear_rating_button,
            self.log_feedback_checkbox, self.copy_button, self.export_selected_button,
            self.export_all_button, self.export_data_button,
        ):
            toolbar.addWidget(button)
        result_layout.addLayout(toolbar)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(2, 220)
        self.table.setColumnWidth(6, 300)
        result_layout.addWidget(self.table, 1)
        self.visual_details = QPlainTextEdit()
        self.visual_details.setReadOnly(True)
        self.visual_details.setMaximumHeight(150)
        self.visual_details.setPlaceholderText("Visual observations and trend evidence for the selected clip")
        result_layout.addWidget(self.visual_details)
        self.player = PlayerPanel()
        result_layout.addWidget(self.player, 1)
        self.signal_timeline = SignalTimeline()
        result_layout.addWidget(self.signal_timeline)
        splitter.addWidget(result_container)
        splitter.setSizes([250, 950])
        self.tabs = QTabWidget()
        self.tabs.addTab(splitter, "Results")
        self.feedback_panel = FeedbackPanel(ClipStorage(self.output_dir))
        self.tabs.addTab(self.feedback_panel, "Feedback")
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        self.browse_button.clicked.connect(self._browse)
        self.analyze_button.clicked.connect(self._toggle_analysis)
        self.probe_signals_button.clicked.connect(self._probe_signals_for_url)
        self.signals_checkbox.toggled.connect(self.probe_signals_button.setVisible)
        self.trends_checkbox.toggled.connect(self._trend_run_control_changed)
        self.source.returnPressed.connect(self._start_analysis)
        self.history.videoSelected.connect(self._load_history)
        self.history.deleteRequested.connect(self._delete_history_entry)
        self.table.selectionModel().currentChanged.connect(self._selection_changed)
        self.delete_button.clicked.connect(self._delete_selected)
        self.rate_good_button.clicked.connect(lambda: self._rate_selected("good"))
        self.rate_bad_button.clicked.connect(lambda: self._rate_selected("bad"))
        self.clear_rating_button.clicked.connect(self._clear_selected_ratings)
        self.log_feedback_checkbox.toggled.connect(self._set_feedback_enabled)
        self.add_button.clicked.connect(self._add_manual_clip)
        self.copy_button.clicked.connect(self._copy_link)
        self.export_data_button.clicked.connect(self._export_data)
        self.export_selected_button.clicked.connect(self._export_selected_video)
        self.export_all_button.clicked.connect(self._export_all_video)
        self.settings_button.clicked.connect(self._open_settings)
        self.update_button.clicked.connect(self._check_for_updates)
        self.player.downloadVideoRequested.connect(self._download_video_for_preview)
        self.player.rangeChanged.connect(self._timeline_range_changed)
        self.player.rangeCommitted.connect(self._timeline_range_committed)
        self.player.timestampOpened.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.model.clipsChanged.connect(self._update_trend_columns)
        self.model.clipsChanged.connect(self._update_signal_columns)
        self.signal_timeline.seekRequested.connect(
            lambda seconds: self.player.player.setPosition(round(seconds * 1000))
        )
        self.player.player.positionChanged.connect(
            lambda milliseconds: self.signal_timeline.set_position(milliseconds / 1000)
        )
        self._update_trend_columns()
        self._update_signal_columns()
        self._set_feedback_enabled(self.log_feedback_checkbox.isChecked(), persist=False)
        self._shortcuts = [
            QShortcut(QKeySequence.StandardKey.Paste, self, activated=self._paste_source),
            QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self._delete_selected),
            QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.player.toggle_play),
            QShortcut(QKeySequence("Alt+Shift+G"), self, activated=lambda: self._rate_selected("good")),
            QShortcut(QKeySequence("Alt+Shift+B"), self, activated=lambda: self._rate_selected("bad")),
        ]

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose media file",
            str(self.output_dir),
            "Media files (*.mp4 *.mkv *.mov *.webm *.avi *.mp3 *.wav *.m4a *.flac);;All files (*.*)",
        )
        if path:
            self.source.setText(path)

    def _paste_source(self) -> None:
        from PySide6.QtWidgets import QApplication

        self.source.setText(QApplication.clipboard().text())
        self.source.setFocus()

    def _toggle_analysis(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            if self._cancel_event:
                self._cancel_event.set()
                self.analyze_button.setEnabled(False)
                self.analyze_button.setText("Cancelling…")
            return
        self._start_analysis()

    def _start_analysis(self) -> None:
        source = self.source.text().strip()
        if not source or (self._thread is not None and self._thread.isRunning()):
            return
        from clipfinder.config import load_config

        self._config = deepcopy(load_config())
        self._config.update({
            "source": source,
            "output_dir": str(self.output_dir),
            "analysis_context": self.context_edit.toPlainText().strip(),
        })
        visual_settings = dict(self._config.get("visual_analysis") or {})
        visual_settings["enabled"] = self.visual_checkbox.isChecked()
        self._config["visual_analysis"] = visual_settings
        trend_settings = {**self._config.get("trends", {})}
        trend_settings["enabled"] = self.trends_checkbox.isChecked()
        if trend_settings["enabled"]:
            try:
                from clipfinder.trends.registry import validate_provider_settings

                validate_provider_settings(str(trend_settings.get("provider", "wikipedia")), trend_settings)
            except ValueError as error:
                self._show_error("Trend-aware ranking needs attention", str(error))
                self._set_trends_checked(False)
                return
            if not self._confirm_trend_consent(trend_settings):
                self._set_trends_checked(False)
                return
        self._config["trends"] = trend_settings
        self._config["signals"] = self._signals_config_for_run(
            self._config, self.signals_checkbox.isChecked(),
        )
        if visual_settings["enabled"]:
            self._config["keep_frames"] = True
            frames = int(visual_settings.get("max_frames", 600))
            batch_size = max(1, int(visual_settings.get("frames_per_request", 6)))
            requests = (frames + batch_size - 1) // batch_size
            estimate = (
                f"Up to {frames:,} frames, {requests:,} requests, approximately "
                f"{frames * 1_000:,} image tokens and {requests * 5:,} seconds."
            )
            if visual_settings.get("provider") in {"openai", "anthropic", "google"}:
                answer = QMessageBox.question(
                    self,
                    "Confirm paid visual analysis",
                    f"Visual analysis uses a paid API provider. {estimate}\n\nContinue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            else:
                self.statusBar().showMessage(estimate, 10000)
        try:
            self._load_gui_secrets()
        except Exception as error:
            self._show_error("Could not access saved credentials", str(error))
            return
        self._cancel_event = Event()
        self.progress_panel.begin(
            visual_enabled=bool(visual_settings["enabled"]),
            trends_enabled=bool(trend_settings["enabled"]),
            signals_enabled=bool((self._config.get("signals") or {}).get("enabled", False)),
        )
        self.analyze_button.setText("Cancel")
        self.analyze_button.setEnabled(True)
        self._thread = QThread(self)
        self._worker = AnalysisWorker(self._config, self._cancel_event)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.progress_panel.update_stage)
        self._worker.log.connect(self.progress_panel.append_log)
        self._worker.finished.connect(self._analysis_finished)
        self._worker.failed.connect(self._analysis_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._job_stopped)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @staticmethod
    def _signals_config_for_run(config: dict[str, Any], enabled: bool) -> dict[str, Any]:
        """Apply the checkbox override without mutating the loaded Settings mapping."""
        signal_settings = deepcopy(config.get("signals") or {})
        signal_settings["enabled"] = enabled
        return signal_settings

    def _probe_signals_for_url(self) -> None:
        source = self.source.text().strip()
        if not source:
            self._show_error("Enter a video URL", "The signal probe accepts a URL and reads metadata only.")
            return

        def probe() -> list[dict[str, str | bool]]:
            from clipfinder.downloader import YtDlp
            from clipfinder.signals.probe import inspect_signal_availability

            downloader = YtDlp()
            try:
                metadata = downloader.metadata_payload(source)
                return inspect_signal_availability(metadata)
            finally:
                downloader.close()

        self.probe_signals_button.setEnabled(False)
        self._launch_callable(
            probe,
            on_success=self._signal_probe_completed,
            on_failure=lambda message, details: self._signal_probe_failed(message, details),
        )

    def _signal_probe_completed(self, availability: list[dict[str, str | bool]]) -> None:
        self.probe_signals_button.setEnabled(True)
        lines = [
            f"{item['provider']}: {'available' if item['available'] else 'unavailable'}"
            + (f" ({item['reason']})" if item["reason"] else "")
            for item in availability
        ]
        QMessageBox.information(self, "Signal availability", "\n".join(lines))

    def _signal_probe_failed(self, message: str, details: str) -> None:
        self.probe_signals_button.setEnabled(True)
        self._show_error("Could not check signal availability", f"{message}\n\n{details}")

    def _load_gui_secrets(self) -> None:
        from clipfinder.secure_credentials import load_credentials

        google_credential_names = tuple(
            dict.fromkeys(("google", *(str(name) for name in self._config.get("google_api_key_slots", []))))
        )
        credentials = load_credentials(("openai", "anthropic", *google_credential_names, "custom_whisper"))
        for credential_name, config_key in (
            ("openai", "openai_api_key"), ("anthropic", "anthropic_api_key"),
            ("google", "google_api_key"),
            ("custom_whisper", "custom_transcription_api_key"),
        ):
            if secret := credentials.get(credential_name):
                self._config[config_key] = secret
        self._config["google_api_keys"] = [
            credentials[name] for name in google_credential_names if credentials.get(name)
        ]

    def _set_trends_checked(self, checked: bool) -> None:
        blocker = QSignalBlocker(self.trends_checkbox)
        self.trends_checkbox.setChecked(checked)
        del blocker

    def _trend_run_control_changed(self, enabled: bool) -> None:
        if not enabled:
            return
        from clipfinder.config import load_config
        from clipfinder.trends.registry import validate_provider_settings

        trends = {**load_config().get("trends", {})}
        try:
            validate_provider_settings(str(trends.get("provider", "wikipedia")), trends)
        except ValueError as error:
            self._show_error("Trend-aware ranking needs attention", str(error))
            self._set_trends_checked(False)
            return
        if not self._confirm_trend_consent(trends):
            self._set_trends_checked(False)

    def _confirm_trend_consent(self, trends: dict[str, Any]) -> bool:
        acknowledged = self.settings.value("trends_consent_acknowledged", False)
        if acknowledged is True or str(acknowledged).casefold() in {"true", "1"}:
            return True
        from clipfinder.trends.registry import TREND_PROVIDER_REGISTRY

        provider_name = str(trends.get("provider", "wikipedia"))
        provider = TREND_PROVIDER_REGISTRY.get(provider_name)
        provider_label = provider.label if provider else provider_name
        message = (
            "Only short key phrases from candidate clips are sent; the transcript is never sent to the trend provider.\n\n"
            f"Provider: {provider_label}\n"
            f"Location: {trends.get('geo', 'US')}\n"
            f"Timeframe: {trends.get('timeframe', '7d')}\n\n"
            "Allow trend lookups for this and future runs?"
        )
        answer = QMessageBox.question(
            self,
            "Confirm trend lookup",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return False
        self.settings.setValue("trends_consent_acknowledged", True)
        self.settings.sync()
        return True

    def _analysis_finished(self, result: dict[str, Any]) -> None:
        self._metadata = result["metadata"]
        self.model.set_video_duration(self._metadata.duration)
        self.model.replace_clips(result["clips"])
        self._refresh_rating_column()
        self.feedback_panel.refresh()
        self._active_transcript = result["transcript"]
        self.player.set_thumbnail(self._thumbnail_source())
        self.player.set_visual_frames(self._retained_visual_frames())
        self.player.set_source(self._video_path())
        self.player.set_clip(result["clips"][0] if result["clips"] else None, self._active_transcript)
        selected = result["clips"][0] if result["clips"] else None
        self.signal_timeline.set_clip(selected.start_seconds if selected else 0.0, selected.end_seconds if selected else 0.0)
        self._load_signal_timeline()
        self.progress_panel.set_warnings(result.get("warnings", []))
        self.progress_panel.overall.setValue(100)
        self.progress_panel.stop()
        self._refresh_history()
        self.statusBar().showMessage(f"Saved {len(result['clips'])} clips", 6000)

    def _analysis_failed(self, message: str, details: str) -> None:
        self.progress_panel.stop()
        if message == "Analysis cancelled":
            self.statusBar().showMessage(message, 5000)
            return
        dialog = QMessageBox(self)
        if "ACCOUNT_STATE_INVALID" in f"{message}\n{details}".upper():
            dialog.setIcon(QMessageBox.Icon.Warning)
            dialog.setWindowTitle("Google API key needs attention")
            dialog.setText(
                "Google rejected the API key because its bound service account is deleted or disabled. "
                "Create or select an API key associated with an active service account, then replace "
                "the saved key in Settings."
            )
        else:
            dialog.setIcon(QMessageBox.Icon.Critical)
            dialog.setWindowTitle("Analysis failed")
            dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    def _job_stopped(self) -> None:
        self.analyze_button.setText("Analyze")
        self.analyze_button.setEnabled(True)
        self.progress_panel.stop()
        self._worker = None
        self._thread = None
        if self._close_when_done:
            self._close_when_done = False
            self.close()

    def _refresh_history(self) -> None:
        self.history.set_history(ClipStorage(self.output_dir).list_history())

    def _load_history(self, video_id: str) -> None:
        path = self.output_dir / video_id / "clips.json"
        def load_saved_result() -> dict[str, Any]:
            payload = json.loads(path.read_text(encoding="utf-8"))
            transcript_path = self.output_dir / video_id / "transcript.json"
            transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8")) if transcript_path.is_file() else None
            metadata = SourceMetadata.model_validate(payload["metadata"])
            thumbnail_path = self.output_dir / video_id / "thumbnail.jpg"
            if not metadata.thumbnail_url and not thumbnail_path.is_file():
                source_path = Path(metadata.source_url or "")
                video_extensions = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
                cached_video = next(
                    (
                        candidate for candidate in (self.output_dir / video_id).glob(f"{video_id}.*")
                        if candidate.suffix.lower() in video_extensions
                    ),
                    None,
                )
                video_path = (
                    source_path
                    if source_path.is_file() and source_path.suffix.lower() in video_extensions
                    else cached_video
                )
                if video_path is not None:
                    from clipfinder.audio import extract_thumbnail

                    extract_thumbnail(video_path, thumbnail_path)
            return {
                "metadata": metadata,
                "clips": [Clip.model_validate(clip) for clip in payload.get("clips", [])],
                "transcript": transcript,
                "analysis": payload.get("analysis", {}),
            }

        self._launch_callable(load_saved_result, on_success=self._history_loaded)

    def _delete_history_entry(self, video_id: str) -> None:
        entry = next(
            (item for item in ClipStorage(self.output_dir).list_history() if item["video_id"] == video_id),
            None,
        )
        title = str(entry["title"]) if entry else video_id
        answer = QMessageBox.question(
            self,
            "Delete history entry",
            f"Permanently delete '{title}' and all of its saved files, including downloads, transcripts, clips, and caches?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self._metadata is not None and self._metadata.video_id == video_id:
            self._unload_current_video()
        self.history.delete_button.setEnabled(False)
        self._launch_callable(
            lambda: ClipStorage(self.output_dir).delete_video(video_id),
            on_success=lambda _result: self._history_entry_deleted(video_id),
        )

    def _unload_current_video(self) -> None:
        self._metadata = None
        self._active_transcript = None
        self.model.set_video_duration(None)
        self.model.replace_clips([])
        self.source.clear()
        self.player.player.stop()
        self.player.set_source(None)
        self.player.set_thumbnail(None)
        self.player.set_visual_frames([])
        self.player.set_clip(None)
        self.visual_details.clear()
        self.signal_timeline.set_tracks([], 0)

    def _history_entry_deleted(self, video_id: str) -> None:
        self._refresh_history()
        self.statusBar().showMessage("History entry and saved files deleted", 5000)

    def _history_loaded(self, result: dict[str, Any]) -> None:
        self._metadata = result["metadata"]
        self._config.update(result.get("analysis", {}))
        self.model.set_video_duration(self._metadata.duration)
        self.model.replace_clips(result["clips"])
        self._refresh_rating_column()
        self.feedback_panel.refresh()
        self._active_transcript = result["transcript"]
        self.source.setText(str(self._metadata.source_url or ""))
        self.player.set_thumbnail(self._thumbnail_source())
        self.player.set_visual_frames(self._retained_visual_frames())
        self.player.set_source(self._video_path())
        selected = self.model.clip_at(0) if self.model.rowCount() else None
        self.player.set_clip(selected, self._active_transcript)
        self.signal_timeline.set_clip(selected.start_seconds if selected else 0.0, selected.end_seconds if selected else 0.0)
        self._load_signal_timeline()
        self.statusBar().showMessage(f"Loaded {len(self.model.clips)} stored clips", 5000)

    def _persist_current(self) -> None:
        if self._metadata is not None:
            analysis_details = {
                "llm_provider": str(self._config.get("llm_provider", "")),
                "llm_model": str(self._config.get("llm_model", "")),
                "analysis_context": str(self._config.get("analysis_context", "") or ""),
            }
            try:
                ClipStorage(self.output_dir).save(self._metadata, self.model.clips, analysis_details)
                self._refresh_history()
            except Exception as error:
                self._feedback_warning(error)

    def _clip_edited(self, top_left, _bottom_right, _roles) -> None:
        row = top_left.row()
        if 0 <= row < self.model.rowCount():
            self.player.update_clip_range(self.model.clip_at(row))

    def _selection_changed(self, current, _previous) -> None:
        if current.isValid() and current.row() < self.model.rowCount():
            clip = self.model.clip_at(current.row())
            self.player.set_clip(clip, getattr(self, "_active_transcript", None))
            self.signal_timeline.set_clip(clip.start_seconds, clip.end_seconds)
            self.visual_details.setPlainText(self._clip_details_text(clip, getattr(self, "_signal_tracks", [])))

    def _set_feedback_enabled(self, enabled: bool, persist: bool = True) -> None:
        self._feedback_enabled = bool(enabled)
        self.rate_good_button.setEnabled(self._feedback_enabled)
        self.rate_bad_button.setEnabled(self._feedback_enabled)
        self.clear_rating_button.setEnabled(self._feedback_enabled)
        self.table.setColumnHidden(14, not self._feedback_enabled)
        if persist:
            self.settings.setValue("log_feedback", self._feedback_enabled)
        self._refresh_rating_column()

    def _refresh_rating_column(self) -> None:
        if not self._feedback_enabled or self._metadata is None:
            self.model.set_rating_states({})
            return
        try:
            ratings = ClipStorage(self.output_dir).feedback_ratings(self._metadata.video_id)
        except Exception as error:
            self._feedback_warning(error)
            ratings = {}
        self.model.set_rating_states(ratings)

    def _feedback_warning(self, error: Exception) -> None:
        LOGGER.warning("Feedback could not be recorded or refreshed: %s", error)
        self.statusBar().showMessage("Feedback could not be saved; the action was completed.", 6000)

    def _snapshot_for(self, clip: Clip, **extra: object) -> dict[str, object]:
        metadata = self._metadata
        provider = str(self._config.get("llm_provider", ""))
        model = str(self._config.get("llm_model", ""))
        try:
            rank = next(
                index for index, item in enumerate(
                    sorted(self.model.clips, key=lambda value: (-value.score, value.start_seconds)), 1,
                ) if item.id == clip.id
            )
        except StopIteration:
            rank = None
        snapshot: dict[str, object] = {
            "title": clip.title,
            "start_seconds": clip.start_seconds,
            "end_seconds": clip.end_seconds,
            "duration": clip.duration,
            "base_score": clip.base_score,
            "score": clip.score,
            "trend_boost": clip.trend_boost,
            "signal_score": clip.signal_score,
            "signal_boost": clip.signal_boost,
            "signal_contributions": dict(clip.signal_evidence),
            "injected": bool(getattr(clip, "injected", False)),
            "platform": (
                "local" if metadata and metadata.is_local
                else (metadata.extractor_key if metadata and metadata.extractor_key else "unknown")
            ),
            "llm_provider": provider,
            "llm_model": model,
            "transcriber": str(self._config.get("transcriber", "")),
            "transcription_model": str(
                self._config.get("whisper_model", self._config.get("transcription_model", ""))
            ),
            "visual_provider": str((self._config.get("visual_analysis") or {}).get("provider", "")),
            "visual_model": str((self._config.get("visual_analysis") or {}).get("model", "")),
            "analysis_context": str(self._config.get("analysis_context", "") or ""),
            "transcript_excerpt": clip.transcript_excerpt,
            "rank": rank,
        }
        snapshot.update(extra)
        return snapshot

    def _record_feedback(self, clip: Clip, event_type: str, **fields: object) -> bool:
        if not self._feedback_enabled or self._metadata is None:
            return False
        snapshot_extra = fields.pop("snapshot_extra", {})
        try:
            ClipStorage(self.output_dir).log_feedback(
                self._metadata.video_id, clip.id, event_type,
                self._snapshot_for(clip, **snapshot_extra), **fields,
            )
        except Exception as error:
            self._feedback_warning(error)
            return False
        self._refresh_rating_column()
        try:
            self.feedback_panel.refresh()
        except Exception as error:
            self._feedback_warning(error)
        return True

    def _rate_selected(self, rating: str) -> None:
        if rating not in {"good", "bad"} or not self._feedback_enabled or self._metadata is None:
            return
        self._flush_retime_events()
        try:
            ratings = ClipStorage(self.output_dir).feedback_ratings(self._metadata.video_id)
        except Exception as error:
            self._feedback_warning(error)
            ratings = {}
        for row in self._selected_rows():
            clip = self.model.clip_at(row)
            same_rating = ratings.get(clip.id) == rating
            event_type = "rate_clear" if same_rating else f"rate_{rating}"
            self._record_feedback(clip, event_type, rating=None if same_rating else rating)

    def _clear_selected_ratings(self) -> None:
        if not self._feedback_enabled or self._metadata is None:
            return
        self._flush_retime_events()
        try:
            ratings = ClipStorage(self.output_dir).feedback_ratings(self._metadata.video_id)
        except Exception as error:
            self._feedback_warning(error)
            return
        for row in self._selected_rows():
            clip = self.model.clip_at(row)
            if ratings.get(clip.id) in {"good", "bad"}:
                self._record_feedback(clip, "rate_clear")

    def _retime_cell_committed(
        self, clip_id: str, start_before: float, end_before: float, start_after: float, end_after: float,
    ) -> None:
        if self._timeline_drag_active or max(abs(start_after - start_before), abs(end_after - end_before)) < 0.25:
            return
        self._pending_retimes.setdefault(clip_id, (start_before, end_before))
        self._retime_timer.start()

    def _flush_retime_events(self) -> None:
        if self._retime_timer.isActive():
            self._retime_timer.stop()
        pending, self._pending_retimes = self._pending_retimes, {}
        for clip_id, (start_before, end_before) in pending.items():
            clip = next((item for item in self.model.clips if item.id == clip_id), None)
            if clip is None:
                continue
            if max(abs(clip.start_seconds - start_before), abs(clip.end_seconds - end_before)) < 0.25:
                continue
            self._record_feedback(
                clip, "retimed", start_before=start_before, end_before=end_before,
                start_after=clip.start_seconds, end_after=clip.end_seconds,
            )

    def _timeline_range_changed(self, start: float, end: float) -> None:
        rows = self._selected_rows()
        if not rows:
            current = self.table.currentIndex()
            rows = [current.row()] if current.isValid() else []
        if not rows:
            return
        row = rows[0]
        if not self._timeline_drag_active:
            clip = self.model.clip_at(row)
            self._timeline_drag_original = (clip.id, clip.start_seconds, clip.end_seconds)
            self._timeline_drag_active = True
        if self.model.setData(self.model.index(row, 3), format_edit_time(start)):
            self.model.setData(self.model.index(row, 4), format_edit_time(end))

    def _timeline_range_committed(self, start: float, end: float) -> None:
        original = self._timeline_drag_original
        self._timeline_drag_active = False
        self._timeline_drag_original = None
        if original is None:
            return
        self._retime_timer.stop()
        pending_bounds = self._pending_retimes.pop(original[0], None)
        original_start, original_end = pending_bounds or (original[1], original[2])
        if max(abs(start - original_start), abs(end - original_end)) < 0.25:
            return
        clip = next((item for item in self.model.clips if item.id == original[0]), None)
        if clip is not None:
            self._record_feedback(
                clip, "retimed", start_before=original_start, end_before=original_end,
                start_after=clip.start_seconds, end_after=clip.end_seconds,
            )

    def _update_trend_columns(self) -> None:
        has_trend_data = any(clip.trend_boost is not None or clip.trend_terms for clip in self.model.clips)
        for column in (9, 10, 11):
            self.table.setColumnHidden(column, not has_trend_data)

    def _update_signal_columns(self) -> None:
        has_signal_data = any(
            clip.signal_score is not None or clip.signal_boost is not None or clip.signal_evidence
            for clip in self.model.clips
        )
        for column in (12, 13):
            self.table.setColumnHidden(column, not has_signal_data)

    def _load_signal_timeline(self) -> None:
        if self._metadata is None:
            self.signal_timeline.set_tracks([], 0)
            return
        cache_path = self.output_dir / self._metadata.video_id / "signals.json"

        def load_tracks() -> list[SignalTrack]:
            if not cache_path.is_file():
                return []
            from clipfinder.gui.widgets.signal_timeline import downsample_track

            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            tracks: dict[str, SignalTrack] = {}
            for provider in (payload.get("providers") or {}).values():
                if not isinstance(provider, dict):
                    continue
                for raw_track in provider.get("tracks", []):
                    track = SignalTrack.model_validate(raw_track)
                    tracks[track.name] = track
            return [downsample_track(track) for track in tracks.values()]

        self._launch_callable(load_tracks, on_success=self._signal_timeline_loaded)

    def _signal_timeline_loaded(self, tracks: list[SignalTrack]) -> None:
        self._signal_tracks = tracks
        duration = self._metadata.duration if self._metadata else 0
        if not tracks:
            self.signal_timeline.set_tracks([], duration)
            return
        self.signal_timeline.set_tracks(tracks, duration)
        current = self.table.currentIndex()
        if current.isValid() and current.row() < self.model.rowCount():
            clip = self.model.clip_at(current.row())
            self.visual_details.setPlainText(self._clip_details_text(clip, tracks))

    @staticmethod
    def _clip_details_text(clip: Clip, tracks: list[SignalTrack] | None = None) -> str:
        sections = []
        if clip.visual_summary:
            sections.append(f"Visual observations\n{clip.visual_summary}")
        if clip.trend_terms:
            rows = ["Trend evidence", "Term | Status | Signal | Relevance | Provider | Location | Timeframe | Details"]
            for evidence in clip.trend_terms:
                status = "qualified" if evidence.qualified else "not qualified"
                details = evidence.disqualify_reason or clip.trend_reason or ""
                signal = "" if evidence.signal_value is None else f"{evidence.signal_value:.1f}"
                rows.append(
                    f"{evidence.term} | {status} | {signal} | {evidence.relevance:.1f} | "
                    f"{evidence.provider or ''} | {evidence.geo or ''} | {evidence.timeframe or ''} | {details}"
                )
            sections.append("\n".join(rows))
        elif clip.trend_reason:
            sections.append(f"Trend ranking\n{clip.trend_reason}")
        if clip.signal_score is not None or clip.signal_boost is not None or clip.signal_reason:
            base_score = clip.base_score if clip.base_score is not None else clip.score - (clip.trend_boost or 0) - (clip.signal_boost or 0)
            signal_reason = clip.signal_reason or "No signal data"
            if clip.signal_score is None or "no positive signal observations" in signal_reason.casefold():
                boost_status = "Withheld: no data"
            elif not (clip.signal_boost or 0) and "blocked below" in signal_reason.casefold():
                boost_status = "Withheld: guardrail"
            elif not (clip.signal_boost or 0):
                boost_status = "Withheld: no boost applied"
            else:
                boost_status = "Applied"
            sections.append(
                f"Signals\nSignal score: {clip.signal_score if clip.signal_score is not None else 'unavailable'}"
                f"\nSignal boost: +{clip.signal_boost or 0:.1f}"
                f"\nBoost capped: {'yes' if clip.boost_capped else 'no'}"
                f"\nBoost status: {boost_status}"
                f"\nFinal: base {base_score:.1f} + trend {clip.trend_boost or 0:.1f} + signal {clip.signal_boost or 0:.1f}"
                f"\nReason: {signal_reason}"
            )
            track_rows = ["Track | Role | Native resolution | Clip score | Agreeing"]
            for track in tracks or []:
                overlaps = [
                    (value.value, min(clip.end_seconds, value.end_seconds) - max(clip.start_seconds, value.start_seconds))
                    for value in track.values
                    if value.end_seconds > clip.start_seconds and value.start_seconds < clip.end_seconds
                ]
                overlaps = [(value, width) for value, width in overlaps if width > 0]
                if overlaps:
                    covered = sum(width for _, width in overlaps)
                    score = sum(value * width for value, width in overlaps) / covered * 100
                    score_text = f"{score:.1f}"
                    agreeing = "yes" if score > 0 and track.role != "negative" else "no"
                else:
                    score_text, agreeing = "", "no"
                role = "region" if track.native_resolution_sec > 1 else track.role
                if not track.available:
                    score_text, agreeing = track.reason or "unavailable", "no"
                track_rows.append(
                    f"{track.name} | {role} | {track.native_resolution_sec:.3f}s | {score_text} | {agreeing}"
                )
            sections.append("\n".join(track_rows))
        return "\n\n".join(sections)

    def _video_path(self) -> Path | None:
        if self._metadata is None:
            return None
        source = Path(self._metadata.source_url or "")
        if source.is_file():
            return source
        video_dir = self.output_dir / self._metadata.video_id
        video_extensions = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
        for candidate in video_dir.glob(f"{self._metadata.video_id}.*"):
            if candidate.suffix.lower() in video_extensions:
                return candidate
        return None

    def _thumbnail_source(self) -> Path | str | None:
        if self._metadata is None:
            return None
        if self._metadata.thumbnail_url:
            return self._metadata.thumbnail_url
        thumbnail = self.output_dir / self._metadata.video_id / "thumbnail.jpg"
        if thumbnail.is_file():
            return thumbnail
        source_url = self._metadata.source_url or ""
        hostname = urlparse(source_url).hostname or ""
        if hostname.lower() in {"youtu.be", "www.youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com", "youtube-nocookie.com", "www.youtube-nocookie.com"}:
            return f"https://i.ytimg.com/vi/{self._metadata.video_id}/hqdefault.jpg"
        return None

    def _retained_visual_frames(self) -> list[tuple[float, Path]]:
        if self._metadata is None:
            return []
        frame_dir = self.output_dir / self._metadata.video_id / "visual-frames"
        frames: list[tuple[float, Path]] = []
        for path in frame_dir.glob("frame-*-*.jpg"):
            try:
                timestamp = int(path.stem.rsplit("-", 1)[1]) / 1000
            except (IndexError, ValueError):
                continue
            frames.append((timestamp, path))
        return sorted(frames)

    def _download_video_for_preview(self, autoplay: bool = False) -> None:
        if self._preview_download_active:
            return
        if self._metadata is None or not self._metadata.source_url:
            return
        source = self._metadata.source_url
        if Path(source).is_file():
            return self._show_error("Video preview unavailable", "This local source is audio-only and has no video stream to download.")
        video_id = self._metadata.video_id
        destination = self.output_dir / video_id
        progress_dialog = QProgressDialog("Starting video preview download…", "", 0, 100, self)
        progress_dialog.setWindowTitle("Downloading video preview")
        progress_dialog.setWindowModality(Qt.WindowModality.NonModal)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.setCancelButton(None)
        progress_dialog.setAutoClose(False)
        progress_dialog.setAutoReset(False)
        progress_dialog.setValue(0)
        progress_dialog.show()
        self._preview_download_active = True
        self.player.download_button.setEnabled(False)
        self.player.play_button.setEnabled(False)

        def download(on_progress) -> Path:
            from clipfinder.downloader import YtDlp

            downloader = YtDlp()
            try:
                return downloader.download_video(
                    source, video_id, destination, on_progress=on_progress,
                )
            finally:
                downloader.close()

        self.statusBar().showMessage("Downloading video for preview…")
        self._launch_callable(
            download,
            on_success=lambda path: self._preview_download_completed(path, autoplay, progress_dialog),
            on_progress=lambda percent, message: self._update_preview_download_progress(
                progress_dialog, percent, message,
            ),
            on_failure=lambda message, details: self._preview_download_failed(
                progress_dialog, message, details,
            ),
        )

    def _update_preview_download_progress(
        self, progress_dialog: QProgressDialog, percent: int, message: str,
    ) -> None:
        progress_dialog.setValue(max(0, min(100, percent)))
        progress_dialog.setLabelText(message)

    def _preview_download_completed(
        self, path: Path, autoplay: bool, progress_dialog: QProgressDialog,
    ) -> None:
        self._preview_download_active = False
        self._close_export_progress(progress_dialog)
        self.player.download_button.setEnabled(True)
        self.player.set_source(path)
        if autoplay:
            self.player.toggle_play()
        self.statusBar().showMessage("Video preview ready", 5000)

    def _preview_download_failed(
        self, progress_dialog: QProgressDialog, message: str, details: str,
    ) -> None:
        self._preview_download_active = False
        self._close_export_progress(progress_dialog)
        self.player.download_button.setEnabled(True)
        self.player.play_button.setEnabled(self.player.current_clip is not None)
        self.player.preview_status.setText(f"Video preview download failed: {message}")
        self.player.preview_status.show()
        self._show_error("Could not download video preview", f"{message}\n\n{details}")

    def _selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.table.selectionModel().selectedRows()})

    def _delete_selected(self) -> None:
        self._flush_retime_events()
        rows = self._selected_rows()
        for row in rows:
            clip = self.model.clip_at(row)
            self._record_feedback(clip, "deleted")
        self.model.remove_rows(rows)

    def _add_manual_clip(self) -> None:
        if self._metadata is None:
            return self._show_error("No video selected", "Analyze a video or load one from history first.")
        dialog = QDialog(self)
        dialog.setWindowTitle("Add clip")
        form = QFormLayout(dialog)
        title_field = QLineEdit()
        start_field = QLineEdit("00:00:00.000")
        end_field = QLineEdit("00:00:30.000")
        count_as_good = QCheckBox("Count as a good moment")
        count_as_good.setChecked(True)
        form.addRow("Title", title_field)
        form.addRow("Start (HH:MM:SS.mmm)", start_field)
        form.addRow("End (HH:MM:SS.mmm)", end_field)
        form.addRow(count_as_good)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted or not title_field.text().strip():
            return
        try:
            start, end = parse_edit_time(start_field.text()), parse_edit_time(end_field.text())
            if end <= start or end > self._metadata.duration:
                raise ValueError("End must be after start and within the video duration.")
            existing_ids = {item.id for item in self.model.clips}
            manual_number = 1
            while f"manual-{manual_number}" in existing_ids:
                manual_number += 1
            clip = Clip(
                id=f"manual-{manual_number}", video_id=self._metadata.video_id,
                start_seconds=start, end_seconds=end, start_hms=format_edit_time(start),
                end_hms=format_edit_time(end), duration=round(end - start, 3), score=0,
                title=title_field.text().strip(), hook="Manual clip", reason="Added manually", transcript_excerpt="",
            )
        except ValueError as error:
            self._show_error("Invalid clip time", str(error))
            return
        self.model.append_clip(clip)
        self._record_feedback(
            clip, "manual_added", snapshot_extra={"count_as_good_moment": count_as_good.isChecked()},
        )

    def _copy_link(self) -> None:
        from PySide6.QtWidgets import QApplication

        rows = self._selected_rows()
        if not rows:
            return
        clip = self.model.clip_at(rows[0])
        if clip.url_with_timestamp:
            QApplication.clipboard().setText(clip.url_with_timestamp)
            self.statusBar().showMessage("Timestamp link copied", 3000)
        else:
            self._show_error("No timestamp link", "This local video does not have a YouTube URL.")

    def _export_data(self) -> None:
        if self._metadata is None:
            return self._show_error("No video selected", "Analyze a video or load one from history first.")
        self._flush_retime_events()
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Export clip data", str(self.output_dir / self._metadata.video_id),
            "JSON (*.json);;CSV (*.csv);;Markdown (*.md)",
        )
        if not path:
            return
        destination = Path(path)
        clips = self.model.clips
        try:
            if selected_filter.startswith("CSV") or destination.suffix.lower() == ".csv":
                ClipStorage.export_csv(clips, destination)
            elif selected_filter.startswith("Markdown") or destination.suffix.lower() == ".md":
                ClipStorage.export_markdown(self._metadata, clips, destination)
            else:
                destination.write_text(json.dumps({
                    "metadata": self._metadata.model_dump(mode="json"),
                    "clips": [clip.model_dump(mode="json") for clip in clips],
                }, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            self._show_error("Export failed", str(error))
            return
        export_format = destination.suffix.lower().lstrip(".") or "json"
        for clip in clips:
            self._record_feedback(clip, "exported", snapshot_extra={"export_format": export_format})

    def _export_video(self, selected_only: bool) -> None:
        if self._metadata is None:
            return self._show_error("No video selected", "Analyze a video or load one from history first.")
        self._flush_retime_events()
        selected = self._selected_rows()
        clips = [self.model.clip_at(row) for row in selected] if selected_only else self.model.clips
        if not clips:
            return self._show_error("No clips selected", "Select at least one clip to export.")
        metadata = self._metadata
        suggested_dir = self.output_dir / metadata.video_id / "exported"
        target_dir = QFileDialog.getExistingDirectory(
            self,
            "Choose export folder",
            str(suggested_dir),
            QFileDialog.Option.ShowDirsOnly,
        )
        if not target_dir:
            return
        target_dir = Path(target_dir)
        progress_dialog = QProgressDialog("Preparing video for export…", "", 0, 0, self)
        progress_dialog.setWindowTitle("Exporting clips")
        progress_dialog.setWindowModality(Qt.WindowModality.NonModal)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.setCancelButton(None)
        progress_dialog.setAutoClose(False)
        progress_dialog.setAutoReset(False)
        progress_dialog.setProperty("export_started_at", monotonic())
        progress_dialog.setProperty("export_message", "Preparing video for export…")
        elapsed_timer = QTimer(progress_dialog)
        elapsed_timer.timeout.connect(lambda: self._update_export_elapsed(progress_dialog))
        elapsed_timer.start(1000)
        progress_dialog.show()
        self._update_export_elapsed(progress_dialog)
        download_dir = self.output_dir / metadata.video_id
        source_value = metadata.source_url or ""
        existing_video = self._video_path()

        def export(on_progress) -> list[Path]:
            from urllib.parse import urlparse

            from clipfinder.downloader import YtDlp
            from clipfinder.exporting import export_clips

            on_progress(0, "Preparing video for export…")
            if urlparse(source_value).scheme in {"http", "https"}:
                video_path = existing_video
                if video_path is None:
                    downloader = YtDlp()
                    try:
                        video_path = downloader.download_video(source_value, metadata.video_id, download_dir)
                    finally:
                        downloader.close()
            else:
                video_path = Path(source_value)
            on_progress(0, "Video ready. Starting clip export…")
            return export_clips(video_path, clips, target_dir, on_progress=on_progress)

        self.statusBar().showMessage(f"Exporting {len(clips)} clips…")
        self._launch_callable(
            export,
            on_success=lambda paths: self._export_completed(paths, target_dir, progress_dialog, clips),
            on_progress=lambda percent, message: self._update_export_progress(
                progress_dialog, percent, message,
            ),
            on_failure=lambda message, details: self._export_failed(progress_dialog, message, details),
        )

    def _export_selected_video(self, _checked: bool = False) -> None:
        self._export_video(selected_only=True)

    def _export_all_video(self, _checked: bool = False) -> None:
        self._export_video(selected_only=False)

    def _export_completed(
        self,
        paths: list[Path],
        destination: Path,
        progress_dialog: QProgressDialog | None = None,
        clips: list[Clip] | None = None,
    ) -> None:
        if progress_dialog is not None:
            self._close_export_progress(progress_dialog)
        for clip in (clips or [])[:len(paths)]:
            self._record_feedback(clip, "exported", snapshot_extra={"export_format": "mp4"})
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported {len(paths)} clips to:\n{destination}",
        )

    def _export_failed(self, progress_dialog: QProgressDialog, message: str, details: str) -> None:
        self._close_export_progress(progress_dialog)
        self._show_error("Clip export failed", f"{message}\n\n{details}")

    @staticmethod
    def _update_export_progress(progress_dialog: QProgressDialog, percent: int, message: str) -> None:
        progress_dialog.setProperty("export_message", message)
        if progress_dialog.maximum() == 0 and (
            message.startswith("Exporting clip") or message.startswith("Finished clip")
        ):
            progress_dialog.setRange(0, 100)
        if progress_dialog.maximum() > 0:
            progress_dialog.setValue(max(0, min(100, percent)))
            progress_dialog.setLabelText(message)
        else:
            MainWindow._update_export_elapsed(progress_dialog)

    @staticmethod
    def _update_export_elapsed(progress_dialog: QProgressDialog) -> None:
        if progress_dialog.maximum() > 0:
            return
        started_at = progress_dialog.property("export_started_at")
        message = progress_dialog.property("export_message") or "Preparing video for export…"
        elapsed = max(0, int(monotonic() - started_at))
        minutes, seconds = divmod(elapsed, 60)
        hours, minutes = divmod(minutes, 60)
        formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        progress_dialog.setLabelText(f"{message}\nElapsed {formatted}")

    @staticmethod
    def _close_export_progress(progress_dialog: QProgressDialog) -> None:
        timer = progress_dialog.findChild(QTimer)
        if timer is not None:
            timer.stop()
        progress_dialog.close()

    def _launch_callable(self, function, on_success=None, on_progress=None, on_failure=None) -> None:
        from clipfinder.gui.workers import CallableWorker

        thread = QThread(self)
        worker = CallableWorker(function, with_progress=on_progress is not None)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        success_callback = on_success or (lambda result: self.statusBar().showMessage(str(result), 6000))
        worker.finished.connect(
            lambda result: self.auxiliaryResult.emit(success_callback, result),
            Qt.ConnectionType.DirectConnection,
        )
        worker.failed.connect(
            lambda message, details: self.auxiliaryResult.emit(
                lambda _unused: (on_failure or (lambda error, detail: self._show_error(error, detail)))(
                    message, details,
                ), None
            ),
            Qt.ConnectionType.DirectConnection,
        )
        if on_progress is not None:
            worker.progress.connect(
                lambda percent, message: self.auxiliaryProgress.emit(on_progress, percent, message),
                Qt.ConnectionType.DirectConnection,
            )
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        worker.failed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._aux_threads.append((thread, worker))
        thread.finished.connect(lambda: self._aux_threads.remove((thread, worker)) if (thread, worker) in self._aux_threads else None)
        thread.start()

    def _check_for_updates(self, _checked: bool = False, interactive: bool = True) -> None:
        """Check release metadata off the UI thread and report the result."""
        if self._update_check_running:
            return
        from clipfinder.updates import check_for_updates

        self._update_check_running = True
        self.update_button.setEnabled(False)
        self.update_button.setText("Checking…")
        self.statusBar().showMessage("Checking for updates…")
        self._launch_callable(
            check_for_updates,
            on_success=lambda result: self._update_check_completed(result, interactive),
            on_failure=lambda message, details: self._update_check_failed(message, details, interactive),
        )

    def _update_check_completed(self, update, interactive: bool) -> None:
        self._update_check_running = False
        self.update_button.setEnabled(True)
        self.update_button.setText("Check for updates")
        if not update.update_available:
            self.statusBar().showMessage(f"Clip Finder {__version__} is up to date", 8000)
            if interactive:
                QMessageBox.information(self, "No updates available", f"Clip Finder {__version__} is up to date.")
            return
        self.statusBar().showMessage(f"Clip Finder {update.version} is available", 15000)
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Information)
        dialog.setWindowTitle("Update available")
        dialog.setText(f"Clip Finder {update.version} is available. You are using version {__version__}.")
        download_button = dialog.addButton("Download update", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        dialog.exec()
        if dialog.clickedButton() is download_button:
            self._download_and_start_updater(update)

    def _download_and_start_updater(self, update) -> None:
        from clipfinder.updates import UPDATER_EXECUTABLE_URL, download_updater_executable

        self.update_button.setEnabled(False)
        self.statusBar().showMessage("Downloading updater…")
        self._launch_callable(
            lambda: download_updater_executable(UPDATER_EXECUTABLE_URL),
            on_success=lambda executable: self._launch_updater(executable, update),
            on_failure=lambda message, details: self._updater_download_failed(message, details),
        )

    def _launch_updater(self, executable: Path, update) -> None:
        from clipfinder.updates import start_detached_updater

        install_dir = Path(sys.executable).resolve().parent
        try:
            start_detached_updater(executable, install_dir, update.download_url, update.version)
        except OSError as error:
            self.update_button.setEnabled(True)
            self._show_error("Could not start updater", str(error))
            return
        self.close()

    def _updater_download_failed(self, message: str, details: str) -> None:
        self.update_button.setEnabled(True)
        LOGGER.warning("Updater download failed: %s: %s", message, details)
        self._show_error("Could not download updater", f"{message}\n\n{details}")

    def _update_check_failed(self, message: str, details: str, interactive: bool) -> None:
        self._update_check_running = False
        self.update_button.setEnabled(True)
        self.update_button.setText("Check for updates")
        LOGGER.warning("Update check failed: %s: %s", message, details)
        self.statusBar().showMessage("Could not check for updates", 8000)
        if interactive:
            self._show_error("Could not check for updates", f"{message}\n\n{details}")

    @Slot(object, object)
    def _dispatch_auxiliary_result(self, callback, result) -> None:
        """Run an auxiliary worker callback on the main window's UI thread."""
        callback(result)

    @Slot(object, int, str)
    def _dispatch_auxiliary_progress(self, callback, percent: int, message: str) -> None:
        """Update auxiliary operation progress on the main window's UI thread."""
        callback(percent, message)

    def _open_settings(self) -> None:
        from clipfinder.gui.widgets.settings_dialog import SettingsDialog

        dialog = SettingsDialog(self, output_dir=self.output_dir)
        if dialog.exec():
            self.output_dir = dialog.output_dir
            self.feedback_panel.storage = ClipStorage(self.output_dir)
            self.feedback_panel.model.storage = self.feedback_panel.storage
            self.feedback_panel.refresh()
            self._refresh_rating_column()
            self.settings.setValue("output_dir", str(self.output_dir))
            from clipfinder.config import load_config

            saved = load_config()
            self.visual_checkbox.setChecked(bool((saved.get("visual_analysis") or {}).get("enabled", False)))
            self.signals_checkbox.setChecked(bool((saved.get("signals") or {}).get("enabled", False)))
            blocker = QSignalBlocker(self.trends_checkbox)
            self.trends_checkbox.setChecked(bool((saved.get("trends") or {}).get("enabled", False)))
            del blocker
            self._refresh_history()

    def _show_error(self, message: str, details: str) -> None:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Clip Finder")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    def closeEvent(self, event) -> None:
        self.settings.setValue("window_geometry", self.saveGeometry())
        if self._retime_timer.isActive():
            self._retime_timer.stop()
            self._flush_retime_events()
        if self._thread is not None and self._thread.isRunning():
            answer = QMessageBox.question(
                self,
                "Analysis in progress",
                "Cancel the running analysis and close Clip Finder?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            if self._cancel_event:
                self._cancel_event.set()
            self._close_when_done = True
            self.setEnabled(False)
            self.statusBar().showMessage("Cancelling analysis before closing…")
            event.ignore()
            return
        event.accept()