"""Settings editor for pipeline defaults, keyring secrets, and tool status."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4

import yaml
from PySide6.QtCore import QSignalBlocker, QThread, Qt, Signal, Slot
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSlider,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from clipfinder.audio import find_executable
from clipfinder.config import DEFAULTS, load_config, load_config_with_sources
from clipfinder.downloader import YtDlp
from clipfinder.ffmpeg_installer import install_ffmpeg
from clipfinder.gui.workers import CallableWorker
from clipfinder.paths import application_bin_dir


class NoWheelComboBox(QComboBox):
    """Prevent accidental option changes while scrolling the settings page."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


class NoWheelSpinBox(QSpinBox):
    """Prevent accidental value changes while scrolling the settings page."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    """Prevent accidental decimal value changes while scrolling the settings page."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


class SettingsDialog(QDialog):
    """Edit non-secret defaults and store provider credentials in OS keyring."""

    auxiliaryResult = Signal(object, object)
    auxiliaryProgress = Signal(object, int, str)

    def __init__(self, parent=None, output_dir: Path = Path("output")) -> None:
        super().__init__(parent)
        self.setWindowTitle("Clip Finder settings")
        screen = self.screen()
        available_height = screen.availableGeometry().height() if screen else 900
        self.setMinimumSize(600, min(480, available_height))
        self.setMaximumHeight(min(820, int(available_height * 0.9)))
        self.resize(700, min(760, int(available_height * 0.85)))
        self.output_dir = output_dir
        self.config_path = Path("config.yaml")
        self.config: dict[str, Any] = load_config(self.config_path)
        self._setting_sources = load_config_with_sources(
            self.config_path, str(self.config.get("preset", "default")),
        )[1]
        self._edited_config_keys: set[str] = set()
        self._trend_test_cancel: Event | None = None
        self._model_fetch_cancel: Event | None = None
        self._threads: list[QThread] = []
        self._workers: list[CallableWorker] = []
        self.auxiliaryResult.connect(self._dispatch_auxiliary_result, Qt.ConnectionType.QueuedConnection)
        self.auxiliaryProgress.connect(self._dispatch_auxiliary_progress, Qt.ConnectionType.QueuedConnection)
        root = QVBoxLayout(self)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll_content = QWidget()
        content = QVBoxLayout(self.scroll_content)
        self.scroll_area.setWidget(self.scroll_content)
        root.addWidget(self.scroll_area, 1)
        form = QFormLayout()

        self.transcriber = NoWheelComboBox()
        self.transcriber.addItems(["local", "api", "custom", "google"])
        self.transcriber.setCurrentText(str(self.config.get("transcriber", "local")))
        self._add_setting_row(
            form, "Transcription backend", self.transcriber,
            "Choose local Whisper, OpenAI, a custom Whisper-compatible API, or Google AI Studio.",
        )
        self.whisper_model = NoWheelComboBox()
        self.whisper_model.setEditable(True)
        self.whisper_model.addItems(["tiny", "base", "small", "medium", "turbo", "large-v3"])
        self.whisper_model.setCurrentText(str(self.config.get("whisper_model", "large-v3")))
        self._add_setting_row(
            form, "Whisper model", self.whisper_model,
            "Local faster-whisper model size. Larger models are more accurate but need more memory and run slower.",
        )
        model_defaults = {
            "api": "whisper-1",
            "custom": "large-v3-turbo",
            "google": "gemini-3.5-transcribe",
        }
        self._transcription_model_default = model_defaults.get(self.transcriber.currentText(), "whisper-1")
        transcription_model = str(self.config.get("transcription_model") or self._transcription_model_default)
        if transcription_model == "whisper-1" and self.transcriber.currentText() in {"custom", "google"}:
            transcription_model = self._transcription_model_default
        self.transcription_model = QLineEdit(transcription_model)
        self.transcription_model.setPlaceholderText("For Google: gemini-3.5-transcribe")
        self.google_transcription_timeout = self._spin(
            int(self.config.get("google_transcription_timeout_sec", 300)), 30, 3600
        )
        self.transcriber.currentTextChanged.connect(self._transcription_backend_changed)
        self.transcription_base_url = QLineEdit(
            str(self.config.get("transcription_base_url", "http://127.0.0.1:8000/v1"))
        )
        self.transcription_key = QLineEdit()
        self.transcription_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._add_setting_row(
            form, "API transcription model", self.transcription_model,
            "Model name used by API-based transcription. Google defaults to gemini-3.5-transcribe.",
        )
        self._add_setting_row(
            form, "Google request timeout (seconds)", self.google_transcription_timeout,
            "Maximum time for each Google upload or transcription request before trying another key.",
        )
        self._add_setting_row(
            form, "Custom Whisper API URL", self.transcription_base_url,
            "Base URL for an OpenAI-compatible transcription server, including its /v1 path.",
        )
        self._add_setting_row(
            form, "Custom Whisper API key (keyring)", self.transcription_key,
            "Optional server credential. Saved in the operating system credential store, not in config.yaml.",
        )
        self.device = NoWheelComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        self.device.setCurrentText(str(self.config.get("device", "auto")))
        self._add_setting_row(
            form, "Device", self.device,
            "auto selects an available device; CPU is broadly compatible, while CUDA requires a compatible GPU setup.",
        )
        self.language = QLineEdit(str(self.config.get("language", "auto")))
        self._add_setting_row(
            form, "Language", self.language,
            "Transcript language code, such as en. Leave as auto to let the transcription backend detect it.",
        )
        content.addLayout(form)

        visual = {**DEFAULTS["visual_analysis"], **(self.config.get("visual_analysis") or {})}
        self.visual_box = QGroupBox("AI video analysis")
        visual_layout = QVBoxLayout(self.visual_box)
        self.visual_enabled = QCheckBox("Enable AI video analysis by default")
        self.visual_enabled.setChecked(bool(visual.get("enabled", False)))
        self.visual_enabled.setToolTip(
            "Analyze selected video frames with a vision model during future analyses. Requires video and a vision-capable provider."
        )
        visual_layout.addWidget(self.visual_enabled)
        self.visual_toggle = QToolButton()
        self.visual_toggle.setText("Visual analysis options")
        self.visual_toggle.setToolTip("Show or hide frame sampling, provider, and visual scoring options.")
        self.visual_toggle.setCheckable(True)
        self.visual_toggle.setChecked(False)
        self.visual_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.visual_toggle.setArrowType(Qt.ArrowType.RightArrow)
        visual_layout.addWidget(self.visual_toggle)
        self.visual_options = QWidget()
        self.visual_options.setVisible(False)
        visual_form = QFormLayout(self.visual_options)
        self.visual_mode = NoWheelComboBox()
        self.visual_mode.addItems(["candidates", "full"])
        self.visual_mode.setCurrentText(str(visual.get("mode", "candidates")))
        self.visual_interval = self._double_spin(float(visual.get("frame_interval_sec", 5)), 0.25, 3600, 0.25)
        self.visual_scene = NoWheelComboBox()
        self.visual_scene.addItems(["true", "false"])
        self.visual_scene.setCurrentText(str(bool(visual.get("use_scene_detection", True))).lower())
        self.visual_max_frames = self._spin(int(visual.get("max_frames", 600)), 1, 100000)
        self.visual_width = self._spin(int(visual.get("frame_max_width", 768)), 64, 4096)
        self.visual_batch = self._spin(int(visual.get("frames_per_request", 6)), 1, 32)
        self.visual_provider = NoWheelComboBox()
        self.visual_provider.addItems(["local", "openai", "anthropic"])
        self.visual_provider.addItem("Google AI Studio", "google")
        self._set_provider(self.visual_provider, str(visual.get("provider", "local")))
        self.visual_model = QLineEdit(str(visual.get("model", "")))
        self.visual_base_url = QLineEdit(str(visual.get("base_url", "")))
        self.visual_height = self._spin(int(visual.get("video_quality_max_height", 480)), 144, 2160)
        self.visual_padding = self._double_spin(float(visual.get("candidate_padding_sec", 10)), 0, 120, 1)
        self.visual_weight = self._double_spin(float(visual.get("visual_weight", 0.3)), 0, 1, 0.05)
        visual_hints = {
            "Mode": "Candidates samples frames near transcript-selected clips; full samples across the entire video.",
            "Frame interval (seconds)": "Requested spacing between sampled frames. Scene detection may add frames at scene cuts.",
            "Scene detection": "Ask ffmpeg to find scene changes and include those timestamps in frame sampling.",
            "Maximum frames": "Hard cap on frames analyzed for one video, controlling processing time and vision API usage.",
            "Frame maximum width": "Resize sampled frames to at most this width before sending them to a vision model.",
            "Frames per request": "Maximum frames sent in one vision request. Lower this if the provider has input limits.",
            "Provider": "Vision provider used to describe sampled frames. Local requires an OpenAI-compatible vision server.",
            "Vision model": "Model name for the selected vision provider.",
            "Local base URL": "OpenAI-compatible server URL used when the vision provider is local.",
            "Video maximum height": "Maximum resolution requested when downloading video for visual analysis.",
            "Candidate padding (seconds)": "Extra video context sampled before and after each candidate clip.",
            "Visual score weight": "How much visual interest affects the final score; 0 ignores it and 1 uses only visual score.",
        }
        for label, control in (
            ("Mode", self.visual_mode), ("Frame interval (seconds)", self.visual_interval),
            ("Scene detection", self.visual_scene), ("Maximum frames", self.visual_max_frames),
            ("Frame maximum width", self.visual_width), ("Frames per request", self.visual_batch),
            ("Provider", self.visual_provider), ("Vision model", self.visual_model),
            ("Local base URL", self.visual_base_url), ("Video maximum height", self.visual_height),
            ("Candidate padding (seconds)", self.visual_padding), ("Visual score weight", self.visual_weight),
        ):
            self._add_setting_row(visual_form, label, control, visual_hints[label])
        test_visual_row = QHBoxLayout()
        self.test_visual_button = QPushButton("Test vision model")
        self.test_visual_status = QLabel("")
        test_visual_row.addWidget(self.test_visual_button)
        test_visual_row.addWidget(self.test_visual_status, 1)
        visual_form.addRow("", test_visual_row)
        visual_layout.addWidget(self.visual_options)
        content.addWidget(self.visual_box)
        self.visual_toggle.toggled.connect(self.visual_options.setVisible)
        self.visual_toggle.toggled.connect(
            lambda checked: self.visual_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        self.test_visual_button.clicked.connect(self._test_visual_model)

        from clipfinder.trends.registry import TREND_PROVIDER_REGISTRY

        trends = {**DEFAULTS["trends"], **(self.config.get("trends") or {})}
        self.trends_box = QGroupBox("Trends")
        trends_layout = QVBoxLayout(self.trends_box)
        self.trends_enabled = QCheckBox("Enable trend-aware ranking by default")
        self.trends_enabled.setChecked(bool(trends.get("enabled", False)))
        self.trends_enabled.setToolTip(
            "Looks up popularity of short key phrases from your best candidate clips and applies a small, capped ranking boost. Off by default."
        )
        trends_layout.addWidget(self.trends_enabled)
        self.trends_toggle = QToolButton()
        self.trends_toggle.setText("Trends options")
        self.trends_toggle.setToolTip("Show or hide provider, lookup limits, and scoring guardrails.")
        self.trends_toggle.setCheckable(True)
        self.trends_toggle.setChecked(False)
        self.trends_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.trends_toggle.setArrowType(Qt.ArrowType.RightArrow)
        trends_layout.addWidget(self.trends_toggle)
        self.trends_options = QWidget()
        self.trends_options.setVisible(False)
        trends_form = QFormLayout(self.trends_options)
        self.trend_provider = NoWheelComboBox()
        for provider_name, definition in TREND_PROVIDER_REGISTRY.items():
            self.trend_provider.addItem(definition.label, provider_name)
        self._set_provider(self.trend_provider, str(trends.get("provider", "wikipedia")))
        self.trends_language = QLineEdit(str(trends.get("language", "en")))
        self.trends_geo = QLineEdit(str(trends.get("geo", "US")))
        self.trends_timeframe = QLineEdit(str(trends.get("timeframe", "7d")))
        self.google_trends_options = QWidget()
        google_options_form = QFormLayout(self.google_trends_options)
        self.google_auto_anchor = QCheckBox("Generate a topic-specific anchor with AI during analysis")
        self.google_auto_anchor.setChecked(bool(trends.get("google_auto_anchor", True)))
        google_options_form.addRow(self.google_auto_anchor)
        self.google_anchor_term = QLineEdit(str(trends.get("google_anchor_term", "YouTube")))
        self._add_setting_row(
            google_options_form,
            "Fallback anchor term",
            self.google_anchor_term,
            "Used for direct trends-lookup and if AI anchor selection is disabled or fails. It is included in "
            "every Google Trends batch to calibrate their separate 0-100 scales. Choose a phrase with moderate "
            "popularity: a much larger anchor can flatten smaller terms near 0, while a tiny anchor can make them saturate.",
        )
        google_note = QLabel(
            "Unofficial Google Trends access; it may be blocked or stop working. AI selects one anchor for the "
            "video from extracted topics; that phrase calibrates all batches."
        )
        google_note.setWordWrap(True)
        google_options_form.addRow(google_note)
        self.youtube_options = QWidget()
        youtube_options_form = QFormLayout(self.youtube_options)
        self.youtube_api_key = QLineEdit()
        self.youtube_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.youtube_api_key.setPlaceholderText("YOUTUBE_API_KEY or saved credential")
        self.youtube_max_units_per_run = self._spin(int(trends.get("youtube_max_units_per_run", 40)), 0, 10000)
        self.youtube_max_units_per_day = self._spin(int(trends.get("youtube_max_units_per_day", 80)), 0, 10000)
        self.youtube_max_search_calls_per_day = self._spin(
            int(trends.get("youtube_max_search_calls_per_day", 100)), 0, 100,
        )
        youtube_note = QLabel(
            "Uses YouTube Data API quota; search totals and sampled view counts are approximate."
        )
        youtube_note.setWordWrap(True)
        youtube_options_form.addRow("API key (OS credential store)", self.youtube_api_key)
        youtube_options_form.addRow("Maximum units per run", self.youtube_max_units_per_run)
        youtube_options_form.addRow("Maximum units per day", self.youtube_max_units_per_day)
        youtube_options_form.addRow("Maximum daily search calls", self.youtube_max_search_calls_per_day)
        youtube_options_form.addRow(youtube_note)
        self.trends_max_terms = self._spin(int(trends.get("max_terms", 40)), 1, 500)
        self.trends_max_candidates = self._spin(int(trends.get("max_candidates_for_trends", 30)), 1, 500)
        self.trends_batch = self._spin(int(trends.get("extraction_batch_size", 4)), 1, 100)
        self.trends_max_requests = self._spin(int(trends.get("max_requests_per_run", 60)), 0, 10000)
        self.trends_cache_ttl = self._double_spin(float(trends.get("cache_ttl_hours", 24)), 0, 8760, 1)
        self.trends_weight = self._double_spin(float(trends.get("trend_weight", 0.15)), 0, 1, 0.05)
        self.trends_max_boost = self._double_spin(float(trends.get("trend_max_boost", 10)), 0, 100, 1)
        self.trends_min_relevance = self._double_spin(float(trends.get("min_trend_relevance", 40)), 0, 100, 1)
        self.trends_min_score = self._double_spin(float(trends.get("min_transcript_score_for_boost", 50)), 0, 100, 1)
        self.trends_user_agent = QLineEdit(str(trends.get("user_agent", "")))
        self.trends_user_agent.setPlaceholderText("Clip Finder/1.0 (contact: name@example.com)")
        self.trends_user_agent_error = QLabel()
        self.trends_user_agent_error.setWordWrap(True)
        self.trends_user_agent_error.setVisible(False)
        self.trends_stoplist = QPlainTextEdit("\n".join(str(item) for item in trends.get("term_stoplist", [])))
        self.trends_stoplist.setMaximumHeight(72)
        self._add_setting_row(trends_form, "Provider", self.trend_provider, "Popularity provider selected from the shared provider registry.")
        self._add_setting_row(trends_form, "Language", self.trends_language, "Provider language or edition, for example en.")
        self._add_setting_row(trends_form, "Location", self.trends_geo, "Geographic scope used by providers that support it.")
        self._add_setting_row(trends_form, "Timeframe", self.trends_timeframe, "Popularity period, such as 7d.")
        trends_form.addRow(self.google_trends_options)
        trends_form.addRow(self.youtube_options)
        self._add_setting_row(trends_form, "Maximum terms", self.trends_max_terms, "Maximum distinct extracted search phrases per video.")
        self._add_setting_row(trends_form, "Maximum candidate clips", self.trends_max_candidates, "Candidate clips considered for trend extraction.")
        self._add_setting_row(trends_form, "Terms per LLM batch", self.trends_batch, "Maximum candidate clips handled in one extraction/relevance batch.")
        self._add_setting_row(trends_form, "Maximum provider requests", self.trends_max_requests, "Hard request budget for a single trend lookup stage.")
        self._add_setting_row(trends_form, "Cache TTL (hours)", self.trends_cache_ttl, "How long positive trend signals remain cached.")
        boost_note = QLabel("A boost is capped and never applies to clips below the minimum score.")
        boost_note.setWordWrap(True)
        self._add_setting_row(trends_form, "Trend weight", self.trends_weight, boost_note.text())
        self._add_setting_row(trends_form, "Maximum boost", self.trends_max_boost, boost_note.text())
        self._add_setting_row(trends_form, "Minimum relevance", self.trends_min_relevance, "Minimum LLM relevance for a term to qualify for scoring.")
        self._add_setting_row(trends_form, "Minimum transcript score", self.trends_min_score, "Clips below this base score never receive a trend boost.")
        self._add_setting_row(trends_form, "Wikimedia user agent", self.trends_user_agent, "Wikimedia requires an application name and real contact address.")
        trends_form.addRow("", self.trends_user_agent_error)
        trends_form.addRow("", boost_note)
        self.trends_stoplist.setToolTip("One normalized term per line; matching terms are excluded from trend scoring.")
        self._add_setting_row(trends_form, "Editable stoplist", self.trends_stoplist, "One term per line.")
        test_trend_row = QHBoxLayout()
        self.test_trend_button = QPushButton("Test provider")
        self.cancel_trend_test_button = QPushButton("Cancel test")
        self.cancel_trend_test_button.setVisible(False)
        self.trend_test_status = QLabel()
        self.trend_test_status.setWordWrap(True)
        test_trend_row.addWidget(self.test_trend_button)
        test_trend_row.addWidget(self.cancel_trend_test_button)
        test_trend_row.addWidget(self.trend_test_status, 1)
        trends_form.addRow("", test_trend_row)
        trends_layout.addWidget(self.trends_options)
        content.addWidget(self.trends_box)
        self.trends_toggle.toggled.connect(self.trends_options.setVisible)
        self.trends_toggle.toggled.connect(
            lambda checked: self.trends_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        self.trends_enabled.toggled.connect(self._trends_enabled_changed)
        self.trends_user_agent.textChanged.connect(self._validate_trend_user_agent)
        self.trend_provider.currentIndexChanged.connect(self._validate_trend_user_agent)
        self.trend_provider.currentIndexChanged.connect(self._update_trend_provider_fields)
        self.test_trend_button.clicked.connect(self._test_trend_provider)
        self.cancel_trend_test_button.clicked.connect(self._cancel_trend_provider_test)
        self._validate_trend_user_agent()
        self._update_trend_provider_fields()

        signals = {**DEFAULTS["signals"], **(self.config.get("signals") or {})}
        viewer = {**DEFAULTS["signals"]["viewer"], **(signals.get("viewer") or {})}
        audio = {**DEFAULTS["signals"]["audio"], **(signals.get("audio") or {})}
        sound_events = {
            **DEFAULTS["signals"]["audio"]["sound_events"],
            **(audio.get("sound_events") or {}),
        }
        analysis = {**DEFAULTS["signals"]["analysis"], **(signals.get("analysis") or {})}
        self.signals_box = QGroupBox("Signals")
        signals_layout = QVBoxLayout(self.signals_box)
        self.signals_enabled = QCheckBox("Enable viewer and audio signals by default")
        self.signals_enabled.setChecked(bool(signals.get("enabled", False)))
        self.signals_enabled.setToolTip("Signals remain off unless explicitly enabled here or for one run.")
        signals_layout.addWidget(self.signals_enabled)
        self.signals_toggle = QToolButton()
        self.signals_toggle.setText("Signals options")
        self.signals_toggle.setCheckable(True)
        self.signals_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.signals_toggle.setArrowType(Qt.ArrowType.RightArrow)
        signals_layout.addWidget(self.signals_toggle)
        self.signals_options = QWidget()
        self.signals_options.setVisible(False)
        signals_form = QFormLayout(self.signals_options)

        self.viewer_enabled = QCheckBox("Enable viewer providers")
        self.viewer_enabled.setChecked(bool(viewer.get("enabled", True)))
        self.heatmap_enabled = QCheckBox("YouTube heatmap")
        self.heatmap_enabled.setChecked(bool(viewer.get("heatmap", True)))
        self.chat_replay_enabled = QCheckBox("Archived chat replay")
        self.chat_replay_enabled.setChecked(bool(viewer.get("chat_replay", True)))
        viewer_checks = QWidget()
        viewer_checks_layout = QHBoxLayout(viewer_checks)
        viewer_checks_layout.setContentsMargins(0, 0, 0, 0)
        for control in (self.viewer_enabled, self.heatmap_enabled, self.chat_replay_enabled):
            viewer_checks_layout.addWidget(control)
        signals_form.addRow("Viewer", viewer_checks)
        self.chat_log_path = QLineEdit(str(viewer.get("chat_log_path") or ""))
        self.chat_log_browse = QPushButton("Browse…")
        chat_path_row = QWidget()
        chat_path_layout = QHBoxLayout(chat_path_row)
        chat_path_layout.setContentsMargins(0, 0, 0, 0)
        chat_path_layout.addWidget(self.chat_log_path, 1)
        chat_path_layout.addWidget(self.chat_log_browse)
        signals_form.addRow("Chat-log import", chat_path_row)
        self.chat_log_error = QLabel()
        self.chat_log_error.setStyleSheet("color: #b42318;")
        self.chat_log_error.setVisible(False)
        signals_form.addRow("", self.chat_log_error)
        self.keep_raw_chat = QCheckBox("Keep downloaded raw chat replay")
        self.keep_raw_chat.setChecked(bool(viewer.get("keep_raw_chat", False)))
        signals_form.addRow("", self.keep_raw_chat)
        chat_format = QLabel(
            'CSV or JSON/JSONL with timestamp and text fields. '
            '<a href="README.md#viewer-signals">Format details in README</a>'
        )
        chat_format.setWordWrap(True)
        chat_format.setOpenExternalLinks(True)
        signals_form.addRow("", chat_format)

        self.audio_enabled = QCheckBox("Enable audio signals")
        self.audio_enabled.setChecked(bool(audio.get("enabled", True)))
        self.loudness_enabled = QCheckBox("Loudness")
        self.loudness_enabled.setChecked(bool(audio.get("loudness", True)))
        self.silence_enabled = QCheckBox("Dead air")
        self.silence_enabled.setChecked(bool(audio.get("silence", True)))
        self.speech_rate_enabled = QCheckBox("Speech rate")
        self.speech_rate_enabled.setChecked(bool(audio.get("speech_rate", True)))
        audio_row = QWidget()
        audio_layout = QHBoxLayout(audio_row)
        audio_layout.setContentsMargins(0, 0, 0, 0)
        audio_layout.addWidget(self.audio_enabled)
        for control in (self.loudness_enabled, self.silence_enabled, self.speech_rate_enabled):
            audio_layout.addWidget(control)
        signals_form.addRow("Audio", audio_row)

        self.sound_events_enabled = QCheckBox("Enable laughter and applause/cheer detection")
        self.sound_events_enabled.setChecked(bool(sound_events.get("enabled", False)))
        signals_form.addRow("Sound events", self.sound_events_enabled)
        self.sound_model_status = QLabel(self._sound_model_status())
        self.fetch_model_button = QPushButton("Download model")
        self.cancel_model_fetch_button = QPushButton("Cancel")
        self.cancel_model_fetch_button.setEnabled(False)
        self.model_fetch_progress = QProgressBar()
        self.model_fetch_progress.setRange(0, 100)
        self.model_fetch_progress.setVisible(False)
        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.addWidget(self.sound_model_status, 1)
        model_layout.addWidget(self.fetch_model_button)
        model_layout.addWidget(self.cancel_model_fetch_button)
        signals_form.addRow("YAMNet model", model_row)
        signals_form.addRow("", self.model_fetch_progress)
        model_license = QLabel(
            'YAMNet: about 14 MB, Apache-2.0. Class map: under 1 MB, Apache-2.0; '
            'AudioSet ontology: CC BY-SA 4.0. <a href="README.md#sound-events">Sources and license</a>'
        )
        model_license.setWordWrap(True)
        model_license.setOpenExternalLinks(True)
        signals_form.addRow("", model_license)

        self.prompt_hints = QCheckBox("Include signal hints in map prompts")
        self.prompt_hints.setChecked(bool(analysis.get("prompt_hints", True)))
        self.signal_weight = self._double_spin(float(analysis.get("signal_boost_weight", 0.15)), 0, 1, 0.01)
        self.signal_cap = self._double_spin(float(analysis.get("signal_boost_cap", 5)), 0, 100, 0.5)
        self.signal_min_base = self._double_spin(
            float(analysis.get("min_transcript_score_for_signal_boost", 50)), 0, 100, 1,
        )
        self.signal_prefilter_mode = NoWheelComboBox()
        self.signal_prefilter_mode.addItems(["reorder", "skip"])
        self.signal_prefilter_mode.setCurrentText(str(analysis.get("prefilter_mode", "reorder")))
        keep_fraction = 100 - round(float(analysis.get("prefilter_skip_fraction", 0.5)) * 100)
        self.prefilter_keep = QSlider(Qt.Orientation.Horizontal)
        self.prefilter_keep.setRange(0, 100)
        self.prefilter_keep.setValue(max(0, min(100, keep_fraction)))
        self.prefilter_percent = QLabel(f"{self.prefilter_keep.value()}% keep")
        prefilter_row = QWidget()
        prefilter_layout = QHBoxLayout(prefilter_row)
        prefilter_layout.setContentsMargins(0, 0, 0, 0)
        prefilter_layout.addWidget(self.prefilter_keep, 1)
        prefilter_layout.addWidget(self.prefilter_percent)
        signals_form.addRow("Prefilter mode", self.signal_prefilter_mode)
        signals_form.addRow("Windows kept", prefilter_row)
        self.prefilter_warning = QLabel(
            "Skipping low-activity windows can drop quiet but strong moments. Windows with viewer peaks are always kept and skipped coverage is reported."
        )
        self.prefilter_warning.setWordWrap(True)
        self.prefilter_warning.setVisible(self.prefilter_keep.value() < 100)
        signals_form.addRow("", self.prefilter_warning)
        signals_form.addRow("Prompt hints", self.prompt_hints)
        self._add_setting_row(signals_form, "Signal weight", self.signal_weight, "Signal boost weight; zero disables the boost.")
        self._add_setting_row(signals_form, "Maximum boost", self.signal_cap, "Maximum signal contribution before the shared cap.")
        self._add_setting_row(signals_form, "Minimum base score", self.signal_min_base, "Signal boosts are withheld below this base score.")
        self.signal_advanced_toggle = QToolButton()
        self.signal_advanced_toggle.setText("Advanced track weights and thresholds")
        self.signal_advanced_toggle.setCheckable(True)
        self.signal_advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.signal_advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        signals_form.addRow("", self.signal_advanced_toggle)
        self.signal_advanced_options = QWidget()
        self.signal_advanced_options.setVisible(False)
        advanced_form = QFormLayout(self.signal_advanced_options)
        self.fusion_weights = QPlainTextEdit(json.dumps(analysis.get("fusion_weights") or {}, indent=2))
        self.fusion_weights.setMaximumHeight(72)
        self.sound_event_low = self._double_spin(float(sound_events.get("low_threshold", 0.1)), 0, 0.99, 0.01)
        self.sound_event_high = self._double_spin(float(sound_events.get("high_threshold", 0.5)), 0.01, 1, 0.01)
        advanced_form.addRow("Track weights (JSON)", self.fusion_weights)
        advanced_form.addRow("Sound-event low threshold", self.sound_event_low)
        advanced_form.addRow("Sound-event high threshold", self.sound_event_high)
        signals_form.addRow("", self.signal_advanced_options)
        signals_form.addRow("Advanced track weights", self.fusion_weights)
        self.signal_context_estimate = QLabel()
        self.signal_extra_calls = QLabel("Injection is not available in this build; extra calls: unavailable")
        signals_form.addRow("Signal prompt context", self.signal_context_estimate)
        signals_form.addRow("Injection calls", self.signal_extra_calls)
        signals_layout.addWidget(self.signals_options)
        content.addWidget(self.signals_box)
        self.signals_toggle.toggled.connect(self.signals_options.setVisible)
        self.signals_toggle.toggled.connect(
            lambda checked: self.signals_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        self.signal_advanced_toggle.toggled.connect(self.signal_advanced_options.setVisible)
        self.signal_advanced_toggle.toggled.connect(
            lambda checked: self.signal_advanced_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        self.signals_enabled.toggled.connect(self._update_signal_settings_labels)
        self.prefilter_keep.valueChanged.connect(self._update_signal_settings_labels)
        self.prompt_hints.toggled.connect(self._update_signal_settings_labels)
        self.chat_log_path.textChanged.connect(self._validate_chat_log_path)
        self.chat_log_browse.clicked.connect(self._browse_chat_log)
        self.fetch_model_button.clicked.connect(self._fetch_sound_model)
        self.cancel_model_fetch_button.clicked.connect(self._cancel_sound_model_fetch)
        self._update_signal_settings_labels()

        llm_box = QGroupBox("LLM")
        llm_form = QFormLayout(llm_box)
        self.provider = NoWheelComboBox()
        self.provider.addItems(["local", "openai", "anthropic"])
        self.provider.addItem("Google AI Studio", "google")
        self._set_provider(self.provider, str(self.config.get("llm_provider", "local")))
        self.llm_model = QLineEdit(str(self.config.get("llm_model", "")))
        self.base_url = QLineEdit(str(self.config.get("llm_base_url", "http://localhost:1234/v1")))
        self.openai_key = QLineEdit()
        self.openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.anthropic_key = QLineEdit()
        self.anthropic_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.google_key = QLineEdit()
        self.google_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.google_key_rows: list[QLineEdit] = []
        self._google_key_row_items: list[tuple[QWidget, QLineEdit, QLabel, str]] = []
        self._removed_google_key_names: set[str] = set()
        self.google_keys_layout = QVBoxLayout()
        self.google_keys_layout.setContentsMargins(0, 0, 0, 0)
        self.google_keys_host = QWidget()
        self.google_keys_host.setLayout(self.google_keys_layout)
        self._add_google_key_row(self.google_key, credential_name="google")
        self._google_key_slots = list(self.config.get("google_api_key_slots", []))
        for credential_name in self._google_key_slots:
            self._add_google_key_row(credential_name=str(credential_name), existing=True)
        self.add_google_key_button = QPushButton("Add Google API key")
        self.add_google_key_button.clicked.connect(lambda _checked=False: self._add_google_key_row())
        self.google_keys_layout.addWidget(self.add_google_key_button)
        self._add_setting_row(
            llm_form, "Provider", self.provider,
            "Choose a hosted provider or a local OpenAI-compatible server.",
        )
        self._add_setting_row(
            llm_form, "Model", self.llm_model,
            "Chat model used to identify and rank short-form clip candidates.",
        )
        self._add_setting_row(
            llm_form, "Local base URL", self.base_url,
            "OpenAI-compatible API endpoint for a local model server, including its /v1 path.",
        )
        self.llm_timeout = self._spin(int(self.config.get("llm_timeout_sec", 900)), 30, 3600)
        self._add_setting_row(
            llm_form, "Local request timeout (seconds)", self.llm_timeout,
            "Maximum wait for a local model response. This is a timeout, not a generation-length control.",
        )
        self.llm_max_output_tokens = self._spin(
            int(self.config.get("llm_max_output_tokens", 32768)), 128, 32768
        )
        self._add_setting_row(
            llm_form, "Local output token limit", self.llm_max_output_tokens,
            "Hard cap on generated tokens, including model reasoning. Lower values prevent very long generations.",
        )
        self.llm_reasoning_effort = NoWheelComboBox()
        self.llm_reasoning_effort.addItems(["low", "medium", "high"])
        self.llm_reasoning_effort.setCurrentText(str(self.config.get("llm_reasoning_effort", "low")))
        self._add_setting_row(
            llm_form, "GPT-OSS reasoning effort", self.llm_reasoning_effort,
            "Used only for local GPT-OSS models. Lower effort reduces lengthy reasoning before clip JSON is returned.",
        )
        self._add_setting_row(
            llm_form, "OpenAI key (keyring)", self.openai_key,
            "Optional OpenAI credential override. Saved in the operating system credential store.",
        )
        self._add_setting_row(
            llm_form, "Anthropic key (keyring)", self.anthropic_key,
            "Optional Anthropic credential override. Saved in the operating system credential store.",
        )
        self._add_setting_row(
            llm_form, "Google AI Studio keys (keyring)", self.google_keys_host,
            "Keys are stored in the OS credential store. Leave existing rows blank to keep their saved keys; add a key to replace or add one. Quota errors and request timeouts switch transcription to another key.",
        )
        test_row = QHBoxLayout()
        self.test_button = QPushButton("Test connection")
        self.test_status = QLabel("")
        self.test_status.setWordWrap(True)
        test_row.addWidget(self.test_button)
        test_row.addWidget(self.test_status, 1)
        llm_form.addRow("", test_row)
        content.addWidget(llm_box)

        rules_box = QGroupBox("Clip rules")
        rules_form = QFormLayout(rules_box)
        self.top_n = self._spin(int(self.config.get("top_n", 10)), 1, 100)
        self.min_len = self._spin(int(self.config.get("min_len", 20)), 1, 600)
        self.max_len = self._spin(int(self.config.get("max_len", 90)), 1, 600)
        self.window_min = self._spin(int(self.config.get("window_min", 10)), 1, 60)
        self.overlap = self._spin(int(self.config.get("overlap_sec", 90)), 0, 1800)
        self.padding = NoWheelDoubleSpinBox()
        self.padding.setRange(0, 10)
        self.padding.setSingleStep(0.1)
        self.padding.setValue(float(self.config.get("padding_sec", 0.5)))
        clip_rule_hints = {
            "Top N": "Maximum number of clips returned for each analyzed video.",
            "Minimum seconds": "Reject candidate clips shorter than this duration.",
            "Maximum seconds": "Reject candidate clips longer than this duration.",
            "Window minutes": "Transcript duration analyzed in each LLM map request. Smaller windows reduce prompt size.",
            "Overlap seconds": "Shared transcript duration between adjacent windows to reduce missed moments at boundaries.",
            "Padding seconds": "Expand accepted timestamps by this amount before snapping to transcript boundaries.",
        }
        for label, control in (
            ("Top N", self.top_n), ("Minimum seconds", self.min_len), ("Maximum seconds", self.max_len),
            ("Window minutes", self.window_min), ("Overlap seconds", self.overlap), ("Padding seconds", self.padding),
        ):
            self._add_setting_row(rules_form, label, control, clip_rule_hints[label])
        content.addWidget(rules_box)

        resource_box = QGroupBox("Low-VRAM and context")
        resource_form = QFormLayout(resource_box)
        self.preset = NoWheelComboBox()
        self.preset.addItems(["default", "low_vram"])
        self.preset.setCurrentText(str(self.config.get("preset", "default")))
        resource_form.addRow("Preset", self.preset)
        self.server_context = self._spin(
            int((self.config.get("local_llm") or {}).get("server_context_tokens") or 0), 0, 1_000_000,
        )
        self.server_context.setSpecialValueText("Not set")
        resource_form.addRow("Local server context tokens", self.server_context)
        self.context_estimate_label = QLabel()
        self.context_estimate_label.setWordWrap(True)
        resource_form.addRow("", self.context_estimate_label)
        self.context_warning_label = QLabel()
        self.context_warning_label.setWordWrap(True)
        self.context_warning_label.setVisible(False)
        resource_form.addRow("", self.context_warning_label)
        context_buttons = QHBoxLayout()
        self.context_breakdown_toggle = QToolButton()
        self.context_breakdown_toggle.setText("Per-stage breakdown")
        self.context_breakdown_toggle.setCheckable(True)
        self.context_breakdown_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.context_breakdown_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.effective_values_button = QPushButton("Show effective values")
        context_buttons.addWidget(self.context_breakdown_toggle)
        context_buttons.addWidget(self.effective_values_button)
        context_buttons.addStretch(1)
        resource_form.addRow("", context_buttons)
        self.context_breakdown = QPlainTextEdit()
        self.context_breakdown.setReadOnly(True)
        self.context_breakdown.setMaximumHeight(100)
        self.context_breakdown.setVisible(False)
        resource_form.addRow("", self.context_breakdown)
        resource_note = QLabel("Values set explicitly override the preset.")
        resource_form.addRow("", resource_note)
        content.addWidget(resource_box)
        self.preset.currentTextChanged.connect(self._apply_selected_preset)
        self.context_breakdown_toggle.toggled.connect(self.context_breakdown.setVisible)
        self.context_breakdown_toggle.toggled.connect(
            lambda checked: self.context_breakdown_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        self.effective_values_button.clicked.connect(self._show_effective_values)
        self.server_context.valueChanged.connect(lambda _value: self._mark_setting_edited("local_llm.server_context_tokens"))
        for control, key in (
            (self.window_min, "window_min"), (self.overlap, "overlap_sec"),
            (self.trends_batch, "trends.extraction_batch_size"),
            (self.trends_max_terms, "trends.max_terms"),
            (self.trends_max_candidates, "trends.max_candidates_for_trends"),
            (self.top_n, "top_n"), (self.llm_max_output_tokens, "llm_max_output_tokens"),
            (self.visual_width, "visual_analysis.frame_max_width"),
            (self.visual_batch, "visual_analysis.frames_per_request"),
        ):
            control.valueChanged.connect(lambda _value, setting=key: self._mark_setting_edited(setting))
        self.whisper_model.currentTextChanged.connect(lambda _value: self._mark_setting_edited("whisper_model"))
        self.trends_max_terms.valueChanged.connect(lambda _value: self._update_context_estimate())
        self.trends_max_candidates.valueChanged.connect(lambda _value: self._update_context_estimate())
        self.trends_enabled.toggled.connect(lambda _value: self._update_context_estimate())
        self.window_min.valueChanged.connect(lambda _value: self._update_context_estimate())
        self.overlap.valueChanged.connect(lambda _value: self._update_context_estimate())
        self.trends_batch.valueChanged.connect(lambda _value: self._update_context_estimate())
        self.server_context.valueChanged.connect(lambda _value: self._update_context_estimate())
        self._update_context_estimate()

        output_row = QHBoxLayout()
        self.output_edit = QLineEdit(str(output_dir))
        output_label = QLabel("Output folder")
        output_label.setToolTip("Folder where analysis results, caches, and exports are stored.")
        self.output_edit.setToolTip(output_label.toolTip())
        self.output_browse = QPushButton("Browse…")
        self.output_browse.setToolTip("Choose the folder used for results and exports.")
        output_row.addWidget(output_label)
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(self.output_browse)
        content.addLayout(output_row)

        tools = QGridLayout()
        self.ytdlp_status = QLabel(self._ytdlp_version())
        self.ffmpeg_status = QLabel("ffmpeg found" if find_executable("ffmpeg") else "ffmpeg missing")
        self.update_ytdlp_button = QPushButton("Update yt-dlp")
        self.update_ffmpeg_button = QPushButton("Install / update FFmpeg")
        ytdlp_label = QLabel("yt-dlp")
        ytdlp_label.setToolTip("Downloader used to fetch media from supported video URLs.")
        tools.addWidget(ytdlp_label, 0, 0)
        tools.addWidget(self.ytdlp_status, 0, 1)
        tools.addWidget(self.update_ytdlp_button, 0, 2)
        self.ytdlp_status.setToolTip(ytdlp_label.toolTip())
        self.update_ytdlp_button.setToolTip("Download or update the standalone yt-dlp executable.")
        ffmpeg_label = QLabel("FFmpeg")
        ffmpeg_label.setToolTip("Media tools used for audio extraction, duration probing, preview, and clip export.")
        tools.addWidget(ffmpeg_label, 1, 0)
        tools.addWidget(self.ffmpeg_status, 1, 1)
        tools.addWidget(self.update_ffmpeg_button, 1, 2)
        self.ffmpeg_status.setToolTip(ffmpeg_label.toolTip())
        self.update_ffmpeg_button.setToolTip("Download the Windows FFmpeg package and install its bin tools.")
        content.addLayout(tools)
        content.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.save_button = QPushButton("Save")
        self.cancel_button = QPushButton("Cancel")
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        root.addLayout(buttons)

        self.output_browse.clicked.connect(self._browse_output)
        self.test_button.clicked.connect(self._test_connection)
        self.update_ytdlp_button.clicked.connect(self._update_ytdlp)
        self.update_ffmpeg_button.clicked.connect(self._install_ffmpeg)
        self.save_button.clicked.connect(self._save)
        self.cancel_button.clicked.connect(self.reject)

    def _mark_setting_edited(self, key: str) -> None:
        self._edited_config_keys.add(key)
        self._update_context_estimate()

    def _sound_model_status(self) -> str:
        from clipfinder.paths import application_model_dir
        from clipfinder.signals.providers.sound_events import YAMNET_MODEL_LICENSE, YAMNET_MODEL_URL

        model_path = application_model_dir() / "yamnet.onnx"
        class_map_path = application_model_dir() / "yamnet_class_map.csv"
        if model_path.is_file() and class_map_path.is_file():
            size = model_path.stat().st_size + class_map_path.stat().st_size
            return f"Installed ({size:,} bytes); source: Hugging Face; {YAMNET_MODEL_LICENSE}"
        return f"Missing; about 14 MB; source: Hugging Face ({YAMNET_MODEL_URL}); {YAMNET_MODEL_LICENSE}"

    def _browse_chat_log(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self, "Choose chat log", self.chat_log_path.text(), "Chat logs (*.csv *.json *.jsonl);;All files (*.*)",
        )
        if path:
            self.chat_log_path.setText(path)

    def _validate_chat_log_path(self) -> bool:
        value = self.chat_log_path.text().strip()
        error = "" if not value or Path(value).is_file() else "Choose an existing CSV, JSON, or JSONL chat-log file."
        if value and not error and Path(value).suffix.casefold() not in {".csv", ".json", ".jsonl"}:
            error = "Chat-log files must use .csv, .json, or .jsonl."
        self.chat_log_error.setText(error)
        self.chat_log_error.setVisible(bool(error))
        return not error

    def _update_signal_settings_labels(self, *_args) -> None:
        percent = self.prefilter_keep.value()
        self.prefilter_percent.setText(f"{percent}% keep")
        self.prefilter_warning.setVisible(percent < 100)
        hints = self.prompt_hints.isChecked()
        hint_tokens = 160 if self.signals_enabled.isChecked() and hints else 0
        self.signal_context_estimate.setText(
            f"Recommended minimum context includes approximately {hint_tokens} signal-hint tokens per map request."
        )
        if hasattr(self, "preset"):
            self._update_context_estimate()

    def _fetch_sound_model(self) -> None:
        from clipfinder.signals.providers.sound_events import (
            YAMNET_CLASS_MAP_URL, YAMNET_MODEL_LICENSE, YAMNET_MODEL_URL,
        )

        answer = QMessageBox.question(
            self,
            "Download YAMNet sound-event model",
            f"Download about 14 MB of model data and a small class map?\n\n"
            f"Model source: {YAMNET_MODEL_URL}\nModel license: {YAMNET_MODEL_LICENSE}\n"
            f"Class-map source: {YAMNET_CLASS_MAP_URL}\n"
            "Class-map license: Apache-2.0; AudioSet ontology: CC BY-SA 4.0.\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        from clipfinder.signals.providers.sound_events import fetch_yamnet_model

        self._model_fetch_cancel = Event()
        self.fetch_model_button.setEnabled(False)
        self.cancel_model_fetch_button.setEnabled(True)
        self.model_fetch_progress.setVisible(True)
        self.model_fetch_progress.setRange(0, 100)
        self.model_fetch_progress.setValue(0)
        self._run_auxiliary(
            lambda progress: fetch_yamnet_model(
                yes=True, on_progress=progress, cancel_event=self._model_fetch_cancel,
            ),
            lambda result: self._sound_model_fetch_done(result),
            lambda error: self._sound_model_fetch_failed(error),
            on_progress=self._update_model_fetch_progress,
        )

    def _cancel_sound_model_fetch(self) -> None:
        if self._model_fetch_cancel is not None:
            self._model_fetch_cancel.set()
        self.cancel_model_fetch_button.setEnabled(False)

    def _update_model_fetch_progress(self, percent: int, message: str) -> None:
        self.model_fetch_progress.setValue(percent)
        self.sound_model_status.setText(message)

    def _sound_model_fetch_done(self, result) -> None:
        self.fetch_model_button.setEnabled(True)
        self.cancel_model_fetch_button.setEnabled(False)
        self.model_fetch_progress.setVisible(False)
        self.sound_model_status.setText(self._sound_model_status())
        if result is None:
            self.sound_model_status.setText("Download cancelled")

    def _sound_model_fetch_failed(self, message: str) -> None:
        self.fetch_model_button.setEnabled(True)
        self.cancel_model_fetch_button.setEnabled(False)
        self.model_fetch_progress.setVisible(False)
        self.sound_model_status.setText(
            "Download cancelled" if "cancel" in message.casefold() else f"Download failed: {message}"
        )

    def _apply_selected_preset(self, preset_name: str) -> None:
        """Update inherited controls while retaining explicit file and user overrides."""
        effective, sources = load_config_with_sources(self.config_path, preset_name)
        self.config = effective
        self._setting_sources = sources
        fields = (
            ("top_n", self.top_n, effective.get("top_n")),
            ("window_min", self.window_min, effective.get("window_min")),
            ("overlap_sec", self.overlap, effective.get("overlap_sec")),
            ("llm_max_output_tokens", self.llm_max_output_tokens, effective.get("llm_max_output_tokens")),
            ("trends.extraction_batch_size", self.trends_batch, effective["trends"].get("extraction_batch_size")),
            ("trends.max_terms", self.trends_max_terms, effective["trends"].get("max_terms")),
            ("trends.max_candidates_for_trends", self.trends_max_candidates, effective["trends"].get("max_candidates_for_trends")),
            ("visual_analysis.frame_max_width", self.visual_width, effective["visual_analysis"].get("frame_max_width")),
            ("visual_analysis.frames_per_request", self.visual_batch, effective["visual_analysis"].get("frames_per_request")),
        )
        for key, control, value in fields:
            if value is not None and key not in self._edited_config_keys and sources.get(key) != "config file":
                blocker = QSignalBlocker(control)
                control.setValue(value)
                del blocker
        if "whisper_model" not in self._edited_config_keys and sources.get("whisper_model") != "config file":
            blocker = QSignalBlocker(self.whisper_model)
            self.whisper_model.setCurrentText(str(effective.get("whisper_model", "large-v3")))
            del blocker
        self._update_context_estimate()

    def _current_context_settings(self) -> dict[str, Any]:
        settings = dict(self.config)
        settings["preset"] = self.preset.currentText()
        settings["window_min"] = self.window_min.value()
        settings["overlap_sec"] = self.overlap.value()
        settings["top_n"] = self.top_n.value()
        trends = {**DEFAULTS["trends"], **(self.config.get("trends") or {})}
        trends.update({
            "enabled": self.trends_enabled.isChecked(),
            "max_terms": self.trends_max_terms.value(),
            "max_candidates_for_trends": self.trends_max_candidates.value(),
            "extraction_batch_size": self.trends_batch.value(),
        })
        settings["trends"] = trends
        signals = {**DEFAULTS["signals"], **(self.config.get("signals") or {})}
        signal_analysis = {**DEFAULTS["signals"]["analysis"], **(signals.get("analysis") or {})}
        signal_analysis.update({
            "prompt_hints": self.prompt_hints.isChecked(),
            "prefilter_mode": self.signal_prefilter_mode.currentText(),
            "prefilter_skip_fraction": 1 - self.prefilter_keep.value() / 100,
        })
        signals.update({"enabled": self.signals_enabled.isChecked(), "analysis": signal_analysis})
        settings["signals"] = signals
        settings["local_llm"] = {
            **(self.config.get("local_llm") or {}),
            "server_context_tokens": self.server_context.value() or None,
        }
        return settings

    def _update_context_estimate(self) -> None:
        from clipfinder.context_estimate import estimate_context

        estimate = estimate_context(self._current_context_settings())
        self.context_estimate_label.setText(
            f"Recommended minimum server context: ~{estimate['recommended_context_tokens']:,} tokens"
        )
        details = estimate["stages"]
        self.context_breakdown.setPlainText("\n".join(
            f"{stage.replace('_', ' ').title()}: {values['input_tokens']:,} input + "
            f"{values['output_reserve_tokens']:,} output = {values['total_tokens']:,} tokens"
            for stage, values in details.items()
        ))
        warning = estimate["warning"]
        if warning:
            stage = max(details, key=lambda name: details[name]["total_tokens"])
            self.context_warning_label.setText(f"Warning: {warning} Largest stage: {stage.replace('_', ' ')}.")
        else:
            self.context_warning_label.clear()
        self.context_warning_label.setVisible(bool(warning))

    def _show_effective_values(self) -> None:
        from clipfinder.presets import flatten_mapping

        effective, sources = load_config_with_sources(self.config_path, self.preset.currentText())
        flattened = flatten_mapping(effective)
        dialog = QDialog(self)
        dialog.setWindowTitle("Effective configuration values")
        dialog.resize(680, 560)
        layout = QVBoxLayout(dialog)
        table = QTableWidget(len(flattened), 3, dialog)
        table.setHorizontalHeaderLabels(["Setting", "Value", "Source"])
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        for row, (key, value) in enumerate(sorted(flattened.items())):
            table.setItem(row, 0, QTableWidgetItem(key))
            table.setItem(row, 1, QTableWidgetItem(json.dumps(value, ensure_ascii=False, default=str)))
            table.setItem(row, 2, QTableWidgetItem(sources.get(key, "default")))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _validate_trend_user_agent(self) -> bool:
        from clipfinder.trends.registry import validate_provider_settings

        try:
            validate_provider_settings(
                self._provider_value(self.trend_provider),
                {"user_agent": self.trends_user_agent.text()},
            )
        except ValueError as error:
            self.trends_user_agent_error.setText(str(error))
            self.trends_user_agent_error.setVisible(True)
            return False
        self.trends_user_agent_error.clear()
        self.trends_user_agent_error.setVisible(False)
        return True

    def _update_trend_provider_fields(self) -> None:
        provider = self._provider_value(self.trend_provider)
        self.google_trends_options.setVisible(provider == "google_trends")
        self.youtube_options.setVisible(provider == "youtube")

    def _trends_enabled_changed(self, enabled: bool) -> None:
        if enabled and not self._validate_trend_user_agent():
            blocker = QSignalBlocker(self.trends_enabled)
            self.trends_enabled.setChecked(False)
            del blocker
            return
        self._mark_setting_edited("trends.enabled")

    def _trend_settings_from_widgets(self) -> dict[str, Any]:
        trends = {**DEFAULTS["trends"], **(self.config.get("trends") or {})}
        trends.update({
            "enabled": self.trends_enabled.isChecked(),
            "provider": self._provider_value(self.trend_provider),
            "language": self.trends_language.text().strip() or "en",
            "geo": self.trends_geo.text().strip() or "US",
            "timeframe": self.trends_timeframe.text().strip(),
            "google_auto_anchor": self.google_auto_anchor.isChecked(),
            "google_anchor_term": self.google_anchor_term.text().strip(),
            "max_terms": self.trends_max_terms.value(),
            "max_candidates_for_trends": self.trends_max_candidates.value(),
            "extraction_batch_size": self.trends_batch.value(),
            "max_requests_per_run": self.trends_max_requests.value(),
            "youtube_max_units_per_run": self.youtube_max_units_per_run.value(),
            "youtube_max_units_per_day": self.youtube_max_units_per_day.value(),
            "youtube_max_search_calls_per_day": self.youtube_max_search_calls_per_day.value(),
            "cache_ttl_hours": self.trends_cache_ttl.value(),
            "trend_weight": self.trends_weight.value(),
            "trend_max_boost": self.trends_max_boost.value(),
            "min_trend_relevance": self.trends_min_relevance.value(),
            "min_transcript_score_for_boost": self.trends_min_score.value(),
            "user_agent": self.trends_user_agent.text().strip(),
            "term_stoplist": [
                term.strip() for term in self.trends_stoplist.toPlainText().splitlines() if term.strip()
            ],
        })
        return trends

    def _test_trend_provider(self) -> None:
        from clipfinder.trends.diagnostics import test_trend_provider
        from clipfinder.trends.registry import validate_provider_settings

        settings = self._trend_settings_from_widgets()
        try:
            validate_provider_settings(str(settings["provider"]), settings)
            if not settings["timeframe"].strip():
                raise ValueError("Enter a trend timeframe, such as 7d.")
            if settings["provider"] == "youtube" and self.youtube_api_key.text().strip():
                settings["_youtube_api_key"] = self.youtube_api_key.text().strip()
        except ValueError as error:
            self.trend_test_status.setText(str(error))
            return
        self._trend_test_cancel = Event()
        cancel_event = self._trend_test_cancel
        self.test_trend_button.setEnabled(False)
        self.cancel_trend_test_button.setVisible(True)
        self.trend_test_status.setText("Looking up the sample term in a worker thread…")
        self._run_auxiliary(
            lambda: test_trend_provider(settings, self.output_dir / "clips.db", cancel_event=cancel_event),
            self._trend_provider_test_done,
            lambda error: self._trend_provider_test_done({"error": error}),
        )

    def _cancel_trend_provider_test(self) -> None:
        if self._trend_test_cancel is not None:
            self._trend_test_cancel.set()
            self.cancel_trend_test_button.setEnabled(False)
            self.trend_test_status.setText("Cancelling provider test…")

    def _trend_provider_test_done(self, result: dict[str, Any]) -> None:
        self._trend_test_cancel = None
        self.test_trend_button.setEnabled(True)
        self.cancel_trend_test_button.setEnabled(True)
        self.cancel_trend_test_button.setVisible(False)
        if "error" in result:
            self.trend_test_status.setText(f"Failed: {result['error']}")
            return
        signal = result["signal"]
        cache_text = "yes" if result["cached"] else "no"
        if signal["ok"]:
            summary = f"{result['term']}: {signal['value_0_100']:.1f}/100; cached: {cache_text}"
        else:
            summary = f"{result['term']}: unavailable ({signal.get('error') or 'provider returned no signal'}); cached: {cache_text}"
        raw = json.dumps(signal.get("raw", {}), ensure_ascii=False, indent=2)
        warnings = "\n".join(result.get("warnings", []))
        self.trend_test_status.setText("\n".join(item for item in (summary, raw, warnings) if item))

    @staticmethod
    def _add_setting_row(form: QFormLayout, label: str, control: QWidget, hint: str) -> None:
        """Add a setting row whose label and control share a hover hint."""
        label_widget = QLabel(label)
        label_widget.setToolTip(hint)
        control.setToolTip(hint)
        form.addRow(label_widget, control)

    @staticmethod
    def _spin(value: int, minimum: int, maximum: int) -> QSpinBox:
        control = NoWheelSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        return control

    @staticmethod
    def _double_spin(value: float, minimum: float, maximum: float, step: float) -> QDoubleSpinBox:
        control = NoWheelDoubleSpinBox()
        control.setRange(minimum, maximum)
        control.setSingleStep(step)
        control.setValue(value)
        return control

    @staticmethod
    def _ytdlp_version() -> str:
        path = application_bin_dir() / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp_macos" if os.uname().sysname == "Darwin" else "yt-dlp")
        if not path.is_file():
            return "not installed"
        downloader = YtDlp()
        try:
            return downloader.installed_version() or "unknown version"
        finally:
            downloader.close()

    def _browse_output(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output_edit.text())
        if path:
            self.output_edit.setText(path)

    def _test_connection(self) -> None:
        provider_name = self._provider_value(self.provider)
        model = self.llm_model.text().strip()
        if not model:
            self.test_status.setText("Enter a model name")
            return
        if provider_name == "google":
            google_keys = self._google_keys_for_test()
            key = None
        else:
            google_keys = []
            key = self._key_for(provider_name)
        base_url = self.base_url.text().strip()
        if provider_name == "local" and not base_url:
            self.test_status.setText("Enter the LM Studio server URL")
            return
        self.test_button.setEnabled(False)
        if provider_name == "local":
            self.test_status.setText("Waiting for LM Studio; a cold model load can take several minutes…")
        elif provider_name == "google":
            self.test_status.setText(f"Testing all {len(google_keys)} Google API key(s)…")
        else:
            self.test_status.setText("Testing provider connection…")

        def test() -> str:
            from clipfinder.llm.anthropic_provider import AnthropicProvider
            from clipfinder.llm.google_ai_studio import GoogleAIStudioProvider
            from clipfinder.llm.openai_compatible import OpenAICompatibleProvider

            if provider_name == "google":
                if not google_keys:
                    raise ValueError("Add a Google AI Studio API key in Settings or set GOOGLE_API_KEY.")
                outcomes = []
                successful_keys = 0
                for index, google_key in enumerate(google_keys, start=1):
                    provider = None
                    try:
                        provider = GoogleAIStudioProvider(model, api_key=google_key)
                        provider.complete("Reply with JSON only.", '{"connection":"ok"}')
                        successful_keys += 1
                        outcomes.append(f"Key {index}: connected using {provider.model_used}")
                    except Exception as error:
                        outcomes.append(f"Key {index}: failed ({error})")
                    finally:
                        if provider is not None:
                            try:
                                provider.close()
                            except Exception as error:
                                outcomes.append(f"Key {index}: client cleanup failed ({error})")
                summary = "\n".join(outcomes)
                if not successful_keys:
                    raise RuntimeError(
                        f"All {len(google_keys)} Google API keys failed the connection test:\n{summary}"
                    )
                return (
                    f"Google key test complete: {successful_keys}/{len(google_keys)} connected.\n"
                    f"{summary}"
                )
            elif provider_name == "anthropic":
                provider = AnthropicProvider(model, api_key=key)
            else:
                provider = OpenAICompatibleProvider(
                    model,
                    base_url=base_url if provider_name == "local" else None,
                    api_key=key or "local-not-required",
                    timeout=600.0 if provider_name == "local" else 30.0,
                    max_retries=0,
                    max_tokens=128 if provider_name == "local" else 4096,
                )
            provider.complete("Reply with JSON only.", '{"connection":"ok"}')
            return "Connected"

        self._run_auxiliary(
            test,
            lambda result: self._test_done(True, str(result)),
            lambda error: self._test_done(False, error),
        )

    def _key_for(self, provider: str) -> str | None:
        if provider == "openai" and self.openai_key.text().strip():
            return self.openai_key.text().strip()
        if provider == "anthropic" and self.anthropic_key.text().strip():
            return self.anthropic_key.text().strip()
        if provider == "google" and self.google_key.text().strip():
            return self.google_key.text().strip()
        environment_name = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GOOGLE_API_KEY",
            "youtube": "YOUTUBE_API_KEY",
        }.get(provider, "")
        environment_key = os.environ.get(environment_name)
        if provider == "google":
            environment_key = environment_key or os.environ.get("GEMINI_API_KEY")
        from clipfinder.secure_credentials import load_credentials

        return load_credentials((provider,)).get(provider) or environment_key

    def _google_keys_for_test(self) -> list[str]:
        from clipfinder.secure_credentials import load_credentials

        credential_names = tuple(dict.fromkeys(
            item[3]
            for item in self._google_key_row_items
            if item[3] not in self._removed_google_key_names
        ))
        saved = load_credentials(credential_names)
        keys = []
        for _row, field, _label, credential_name in self._google_key_row_items:
            if credential_name in self._removed_google_key_names:
                continue
            key = field.text().strip() or saved.get(credential_name)
            if key and key not in keys:
                keys.append(key)
        environment_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if environment_key and environment_key not in keys:
            keys.append(environment_key)
        return keys

    @staticmethod
    def _provider_value(combo: NoWheelComboBox) -> str:
        return str(combo.currentData() or combo.currentText())

    @staticmethod
    def _set_provider(combo: NoWheelComboBox, provider: str) -> None:
        data_index = combo.findData(provider)
        if data_index >= 0:
            combo.setCurrentIndex(data_index)
        else:
            combo.setCurrentText(provider)

    def _test_done(self, success: bool, message: str) -> None:
        self.test_button.setEnabled(True)
        self.test_status.setText(message if success else f"Failed: {message}")

    def _test_visual_model(self) -> None:
        provider_name = self._provider_value(self.visual_provider)
        model = self.visual_model.text().strip()
        if not model:
            self.test_visual_status.setText("Enter a vision model name")
            return
        key = self._key_for(provider_name)
        visual_settings = {
            "provider": provider_name,
            "model": model,
            "base_url": self.visual_base_url.text().strip(),
        }
        settings = {
            "openai_api_key": key if provider_name == "openai" else None,
            "anthropic_api_key": key if provider_name == "anthropic" else None,
            "google_api_key": key if provider_name == "google" else None,
        }
        self.test_visual_button.setEnabled(False)
        self.test_visual_status.setText("Sending a sample image…")

        def test() -> str:
            from tempfile import TemporaryDirectory

            from PySide6.QtGui import QColor, QImage

            from clipfinder.pipeline import _make_visual_provider
            from clipfinder.visual.models import FrameInput

            with TemporaryDirectory(prefix="clipfinder-vision-test-") as directory:
                sample_path = Path(directory) / "sample.png"
                image = QImage(32, 32, QImage.Format.Format_RGB32)
                image.fill(QColor("#d14b36"))
                if not image.save(str(sample_path)):
                    raise RuntimeError("Could not create a sample image")
                provider = _make_visual_provider(visual_settings, settings)
                provider.complete_frames(
                    [FrameInput(timestamp=0, path=str(sample_path))],
                    'Return strict JSON: {"frames":[{"timestamp":0,"description":"sample",'
                    '"people_count":0,"emotion_energy":"low","on_screen_text":"",'
                    '"notable_action":"","visual_interest":0}]}',
                )
                return f"Connected using {getattr(provider, 'model_used', model)}"

        self._run_auxiliary(
            test,
            lambda result: self._visual_test_done(True, str(result)),
            lambda error: self._visual_test_done(False, error),
        )

    def _visual_test_done(self, success: bool, message: str) -> None:
        self.test_visual_button.setEnabled(True)
        self.test_visual_status.setText(message if success else f"Failed: {message}")

    def _update_ytdlp(self) -> None:
        self.update_ytdlp_button.setEnabled(False)
        self.ytdlp_status.setText("Updating…")
        self._run_auxiliary(
            lambda: str(YtDlp().ensure_installed(force=True)),
            lambda _result: self._tool_updated(),
            lambda error: self._tool_update_failed(error),
        )

    def _tool_updated(self) -> None:
        self.update_ytdlp_button.setEnabled(True)
        self.ytdlp_status.setText(self._ytdlp_version())

    def _tool_update_failed(self, message: str) -> None:
        self.update_ytdlp_button.setEnabled(True)
        self.ytdlp_status.setText(f"Update failed: {message}")

    def _install_ffmpeg(self) -> None:
        self.update_ffmpeg_button.setEnabled(False)
        self.ffmpeg_status.setText("Downloading and installing…")
        self._run_auxiliary(
            lambda: install_ffmpeg(application_bin_dir()),
            lambda _paths: self._ffmpeg_installed(),
            lambda error: self._ffmpeg_install_failed(error),
        )

    def _ffmpeg_installed(self) -> None:
        self.update_ffmpeg_button.setEnabled(True)
        self.ffmpeg_status.setText("ffmpeg, ffplay, ffprobe installed")

    def _ffmpeg_install_failed(self, message: str) -> None:
        self.update_ffmpeg_button.setEnabled(True)
        self.ffmpeg_status.setText(f"Install failed: {message}")

    def _run_auxiliary(self, function, success, failure, on_progress=None) -> None:
        thread = QThread(self)
        worker = CallableWorker(function, with_progress=on_progress is not None)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(
            lambda result: self.auxiliaryResult.emit(success, result),
            Qt.ConnectionType.DirectConnection,
        )
        worker.failed.connect(
            lambda message, _details: self.auxiliaryResult.emit(failure, message),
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
        self._threads.append(thread)
        self._workers.append(worker)
        thread.finished.connect(lambda: self._discard_auxiliary(thread, worker))
        thread.start()

    @Slot(object, object)
    def _dispatch_auxiliary_result(self, callback, value) -> None:
        """Run an auxiliary completion callback on the settings dialog's UI thread."""
        callback(value)

    @Slot(object, int, str)
    def _dispatch_auxiliary_progress(self, callback, percent: int, message: str) -> None:
        callback(percent, message)

    def _discard_auxiliary(self, thread: QThread, worker: CallableWorker) -> None:
        """Release worker and thread wrappers only after the worker thread stops."""
        if thread in self._threads:
            self._threads.remove(thread)
        if worker in self._workers:
            self._workers.remove(worker)

    def _save(self) -> None:
        if self.max_len.value() < self.min_len.value():
            QMessageBox.warning(self, "Invalid clip rules", "Maximum length must be at least the minimum length.")
            return
        if not self._validate_chat_log_path():
            self.chat_log_path.setFocus()
            return
        if self.sound_event_high.value() <= self.sound_event_low.value():
            self.sound_event_high.setStyleSheet("border: 1px solid #b42318;")
            QMessageBox.warning(
                self, "Invalid signal settings", "Sound-event high threshold must exceed the low threshold."
            )
            return
        self.sound_event_high.setStyleSheet("")
        try:
            fusion_weights = json.loads(self.fusion_weights.toPlainText() or "{}")
            if not isinstance(fusion_weights, dict) or any(
                not isinstance(value, (int, float)) or value < 0 for value in fusion_weights.values()
            ):
                raise ValueError("Track weights must be a JSON object with non-negative numeric values.")
        except (json.JSONDecodeError, ValueError) as error:
            self.fusion_weights.setStyleSheet("border: 1px solid #b42318;")
            QMessageBox.warning(self, "Invalid signal settings", str(error))
            return
        self.fusion_weights.setStyleSheet("")
        trends = self._trend_settings_from_widgets()
        if trends["enabled"]:
            try:
                from clipfinder.trends.registry import validate_provider_settings

                validate_provider_settings(str(trends["provider"]), trends)
                if not trends["language"].strip() or not trends["geo"].strip():
                    raise ValueError("Trend language and location cannot be blank.")
                if trends["provider"] == "wikipedia" and not re.fullmatch(r"[1-9]\d*d", trends["timeframe"]):
                    raise ValueError("Wikipedia timeframe must be a positive number of days, such as 7d.")
            except ValueError as error:
                self.trends_user_agent_error.setText(str(error))
                self.trends_user_agent_error.setVisible(True)
                return
        preset_name = self.preset.currentText()
        try:
            values, sources = load_config_with_sources(self.config_path, preset_name)
        except (OSError, ValueError, yaml.YAMLError) as error:
            QMessageBox.warning(self, "Invalid settings", str(error))
            return
        values = deepcopy(values)
        values.update({
            "preset": preset_name,
            "output_dir": self.output_edit.text().strip() or "output",
            "transcriber": self.transcriber.currentText(),
            "whisper_model": self.whisper_model.currentText().strip(),
            "transcription_model": self.transcription_model.text().strip() or "whisper-1",
            "google_transcription_timeout_sec": self.google_transcription_timeout.value(),
            "transcription_base_url": self.transcription_base_url.text().strip()
            or "http://127.0.0.1:8000/v1",
            "device": self.device.currentText(),
            "language": self.language.text().strip() or "auto",
            "llm_provider": self._provider_value(self.provider),
            "llm_model": self.llm_model.text().strip(),
            "llm_base_url": self.base_url.text().strip(),
            "llm_timeout_sec": self.llm_timeout.value(),
            "llm_max_output_tokens": self.llm_max_output_tokens.value(),
            "llm_reasoning_effort": self.llm_reasoning_effort.currentText(),
            "google_api_key_slots": [item[3] for item in self._google_key_row_items if item[3] != "google"],
            "top_n": self.top_n.value(),
            "min_len": self.min_len.value(),
            "max_len": self.max_len.value(),
            "window_min": self.window_min.value(),
            "overlap_sec": self.overlap.value(),
            "padding_sec": self.padding.value(),
            "local_llm": {
                **(values.get("local_llm") or {}),
                "server_context_tokens": self.server_context.value() or None,
            },
            "trends": trends,
            "visual_analysis": {
                "enabled": self.visual_enabled.isChecked(),
                "mode": self.visual_mode.currentText(),
                "frame_interval_sec": self.visual_interval.value(),
                "use_scene_detection": self.visual_scene.currentText() == "true",
                "max_frames": self.visual_max_frames.value(),
                "frame_max_width": self.visual_width.value(),
                "frames_per_request": self.visual_batch.value(),
                "provider": self._provider_value(self.visual_provider),
                "model": self.visual_model.text().strip(),
                "base_url": self.visual_base_url.text().strip(),
                "video_quality_max_height": self.visual_height.value(),
                "candidate_padding_sec": self.visual_padding.value(),
                "visual_weight": self.visual_weight.value(),
            },
            "signals": {
                **(values.get("signals") or {}),
                "enabled": self.signals_enabled.isChecked(),
                "viewer": {
                    **((values.get("signals") or {}).get("viewer") or {}),
                    "enabled": self.viewer_enabled.isChecked(),
                    "heatmap": self.heatmap_enabled.isChecked(),
                    "chat_replay": self.chat_replay_enabled.isChecked(),
                    "chat_log_path": self.chat_log_path.text().strip() or None,
                    "keep_raw_chat": self.keep_raw_chat.isChecked(),
                },
                "audio": {
                    **((values.get("signals") or {}).get("audio") or {}),
                    "enabled": self.audio_enabled.isChecked(),
                    "loudness": self.loudness_enabled.isChecked(),
                    "silence": self.silence_enabled.isChecked(),
                    "speech_rate": self.speech_rate_enabled.isChecked(),
                    "sound_events": {
                        **(((values.get("signals") or {}).get("audio") or {}).get("sound_events") or {}),
                        "enabled": self.sound_events_enabled.isChecked(),
                        "low_threshold": self.sound_event_low.value(),
                        "high_threshold": self.sound_event_high.value(),
                    },
                },
                "analysis": {
                    **((values.get("signals") or {}).get("analysis") or {}),
                    "prompt_hints": self.prompt_hints.isChecked(),
                    "signal_boost_weight": self.signal_weight.value(),
                    "signal_boost_cap": self.signal_cap.value(),
                    "min_transcript_score_for_signal_boost": self.signal_min_base.value(),
                    "prefilter_mode": self.signal_prefilter_mode.currentText(),
                    "prefilter_skip_fraction": 1 - self.prefilter_keep.value() / 100,
                    "fusion_weights": fusion_weights,
                },
            },
        })
        preset_controlled = (
            "top_n", "window_min", "overlap_sec", "whisper_model", "llm_max_output_tokens",
            "trends.extraction_batch_size", "trends.max_candidates_for_trends", "trends.max_terms",
            "visual_analysis.frame_max_width", "visual_analysis.frames_per_request",
        )
        for key in preset_controlled:
            if sources.get(key) in {"default", "preset"} and key not in self._edited_config_keys:
                if key.startswith("trends."):
                    values["trends"].pop(key.partition(".")[2], None)
                elif key.startswith("visual_analysis."):
                    values["visual_analysis"].pop(key.partition(".")[2], None)
                else:
                    values.pop(key, None)
        if not values["visual_analysis"]:
            values.pop("visual_analysis")
        from clipfinder.secure_credentials import save_credentials

        credentials = {
            name: secret
            for name, secret in (
                ("openai", self.openai_key.text().strip()),
                ("anthropic", self.anthropic_key.text().strip()),
                ("custom_whisper", self.transcription_key.text().strip()),
                ("youtube", self.youtube_api_key.text().strip()),
            )
            if secret
        }
        for _row, field, _label, credential_name in self._google_key_row_items:
            if secret := field.text().strip():
                credentials[credential_name] = secret
        try:
            credential_store = save_credentials(
                credentials,
                replace_names=tuple(self._removed_google_key_names),
            )
        except Exception as error:
            QMessageBox.critical(self, "Keyring unavailable", f"Could not save credentials securely: {error}")
            return
        if credential_store == "windows-encrypted-fallback":
            QMessageBox.information(
                self,
                "Credentials saved securely",
                "Windows Credential Manager was unavailable. Credentials were saved encrypted for this Windows account.",
            )
        self.config_path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
        self.output_dir = Path(values["output_dir"])
        self.accept()

    def _add_google_key_row(
        self,
        field: QLineEdit | None = None,
        credential_name: str | None = None,
        existing: bool = False,
    ) -> None:
        """Add one masked Google AI Studio API key field."""
        row = QWidget(self.google_keys_host)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        key_field = field or QLineEdit()
        key_field.setEchoMode(QLineEdit.EchoMode.Password)
        key_field.setPlaceholderText(
            "Blank keeps saved key" if existing else "Google AI Studio API key"
        )
        label = QLabel(f"Key {len(self.google_key_rows) + 1}")
        credential_name = credential_name or f"google_extra_{uuid4().hex}"
        self.google_key_rows.append(key_field)
        self._google_key_row_items.append((row, key_field, label, credential_name))
        layout.addWidget(label)
        layout.addWidget(key_field, 1)
        if credential_name != "google":
            remove_button = QPushButton("Remove")
            remove_button.clicked.connect(
                lambda _checked=False, current_row=row, current_field=key_field:
                    self._remove_google_key_row(current_row, current_field)
            )
            layout.addWidget(remove_button)
        self.google_keys_layout.addWidget(row)

    def _remove_google_key_row(self, row: QWidget, field: QLineEdit) -> None:
        """Remove a secondary key row, leaving the primary field available."""
        if field is self.google_key:
            field.clear()
            return
        credential_name = next(
            item[3] for item in self._google_key_row_items if item[1] is field
        )
        if credential_name in self._google_key_slots:
            self._removed_google_key_names.add(credential_name)
        self.google_key_rows.remove(field)
        self._google_key_row_items = [item for item in self._google_key_row_items if item[1] is not field]
        row.deleteLater()
        for index, (_row, _field, label, _credential_name) in enumerate(self._google_key_row_items, start=1):
            label.setText(f"Key {index}")

    def _transcription_backend_changed(self, backend: str) -> None:
        """Switch the model default when the field still contains its prior default."""
        defaults = {
            "api": "whisper-1",
            "custom": "large-v3-turbo",
            "google": "gemini-3.5-transcribe",
        }
        previous = self._transcription_model_default
        current = self.transcription_model.text().strip()
        selected_default = defaults.get(backend, "whisper-1")
        if not current or current == previous or current in defaults.values():
            self.transcription_model.setText(selected_default)
        self._transcription_model_default = selected_default