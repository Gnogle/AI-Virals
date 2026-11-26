from threading import Event

import pytest

from PySide6.QtCore import QThread, Qt
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication

from clipfinder.gui import main_window
from clipfinder.gui.main_window import MainWindow
from clipfinder.gui.workers import AnalysisWorker
from clipfinder.progress import AnalysisCancelled


def test_worker_emits_progress_log_and_finished(qtbot, monkeypatch) -> None:
    def fake_pipeline(config, on_progress, cancel_event):
        on_progress("transcribe", 42, "Transcribed through 42 seconds")
        return {"result": config["source"]}

    monkeypatch.setattr("clipfinder.gui.workers.run_analysis", fake_pipeline)
    worker = AnalysisWorker({"source": "input.mp4"})
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    worker.failed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    progress = QSignalSpy(worker.progress)
    logged = QSignalSpy(worker.log)
    with qtbot.waitSignal(worker.finished, timeout=3000) as completed:
        thread.start()
    assert completed.args[0] == {"result": "input.mp4"}
    assert progress.count() == 1
    assert logged.count() == 1
    assert list(progress.at(0)) == ["transcribe", 42, "Transcribed through 42 seconds"]
    assert "transcribe" in logged.at(0)[0]
    assert thread.wait(3000)


def test_worker_reports_pipeline_cancellation_as_failure(qtbot, monkeypatch) -> None:
    def cancel_pipeline(_config, on_progress, cancel_event: Event):
        assert on_progress is not None
        cancel_event.set()
        raise AnalysisCancelled("Analysis cancelled")

    monkeypatch.setattr("clipfinder.gui.workers.run_analysis", cancel_pipeline)
    worker = AnalysisWorker({"source": "input.mp4"})
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    worker.failed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    with qtbot.waitSignal(worker.failed, timeout=3000) as failed:
        thread.start()
    assert failed.args[0] == "Analysis cancelled"
    assert "AnalysisCancelled" in failed.args[1]
    assert thread.wait(3000)


def test_main_window_auxiliary_callback_runs_on_ui_thread(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    callback_threads: list[bool] = []
    application_thread = QApplication.instance().thread()

    window._launch_callable(
        lambda: "loaded",
        on_success=lambda _result: callback_threads.append(QThread.currentThread() == application_thread),
    )

    qtbot.waitUntil(lambda: bool(callback_threads), timeout=3000)
    assert callback_threads == [True]
    qtbot.waitUntil(lambda: not window._aux_threads, timeout=3000)


def test_main_window_passes_optional_context_to_analysis_worker(qtbot, monkeypatch) -> None:
    captured = {}

    class DummySignal:
        def connect(self, *_args, **_kwargs):
            pass

    class DummyThread:
        def __init__(self, *_args):
            self.started = DummySignal()
            self.finished = DummySignal()

        def isRunning(self):
            return False

        def start(self):
            pass

        def quit(self):
            pass

        def deleteLater(self):
            pass

    class DummyWorker:
        def __init__(self, config, _cancel_event):
            captured.update(config)
            self.progress = DummySignal()
            self.log = DummySignal()
            self.finished = DummySignal()
            self.failed = DummySignal()

        def moveToThread(self, _thread):
            pass

        def run(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    monkeypatch.setattr("clipfinder.config.load_config", lambda: {"visual_analysis": {"enabled": False}})
    monkeypatch.setattr(main_window, "QThread", DummyThread)
    monkeypatch.setattr(main_window, "AnalysisWorker", DummyWorker)
    window = MainWindow()
    qtbot.addWidget(window)
    window._load_gui_secrets = lambda: None
    window.source.setText("input.mp4")
    window.context_edit.setPlainText("Focus on practical advice.")

    window._start_analysis()

    assert captured["analysis_context"] == "Focus on practical advice."


def test_main_window_trend_toggle_is_a_run_only_override(qtbot, monkeypatch) -> None:
    saved_config = {
        "visual_analysis": {"enabled": False},
        "trends": {
            "enabled": False, "provider": "wikipedia", "language": "en", "geo": "US",
            "timeframe": "7d", "user_agent": "Clip Finder/1.0 (contact: clips@example.com)",
        },
    }
    captured = {}

    class DummySignal:
        def connect(self, *_args, **_kwargs):
            pass

    class DummyThread:
        def __init__(self, *_args):
            self.started = DummySignal()
            self.finished = DummySignal()

        def isRunning(self):
            return False

        def start(self):
            pass

        def quit(self):
            pass

        def deleteLater(self):
            pass

    class DummyWorker:
        def __init__(self, config, _cancel_event):
            captured.update(config)
            self.progress = DummySignal()
            self.log = DummySignal()
            self.finished = DummySignal()
            self.failed = DummySignal()

        def moveToThread(self, _thread):
            pass

        def run(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    monkeypatch.setattr("clipfinder.config.load_config", lambda: saved_config)
    monkeypatch.setattr(main_window, "QThread", DummyThread)
    monkeypatch.setattr(main_window, "AnalysisWorker", DummyWorker)
    window = MainWindow()
    qtbot.addWidget(window)
    window._load_gui_secrets = lambda: None
    window._confirm_trend_consent = lambda _trends: True
    window.source.setText("input.mp4")
    window.trends_checkbox.setChecked(True)

    window._start_analysis()

    assert captured["trends"]["enabled"] is True
    assert saved_config["trends"]["enabled"] is False


def test_trend_consent_discloses_phrase_only_and_decline_unchecks(qtbot, monkeypatch) -> None:
    trends = {
        "enabled": False, "provider": "wikipedia", "language": "en", "geo": "CA",
        "timeframe": "14d", "user_agent": "Clip Finder/1.0 (contact: clips@example.com)",
    }

    class FakeSettings:
        values = {}

        def value(self, key, default=None):
            return self.values.get(key, default)

        def setValue(self, key, value):
            self.values[key] = value

        def sync(self):
            pass

    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    monkeypatch.setattr("clipfinder.config.load_config", lambda: {"trends": trends})
    dialog_text = []
    monkeypatch.setattr(
        main_window.QMessageBox, "question",
        lambda *_args: dialog_text.append(_args[2]) or main_window.QMessageBox.StandardButton.No,
    )
    window = MainWindow()
    qtbot.addWidget(window)
    window.settings = FakeSettings()

    window.trends_checkbox.setChecked(True)

    assert not window.trends_checkbox.isChecked()
    assert "Only short key phrases" in dialog_text[0]
    assert "transcript is never sent" in dialog_text[0]
    assert "Location: CA" in dialog_text[0]
    assert "Timeframe: 14d" in dialog_text[0]
    assert "trends_consent_acknowledged" not in window.settings.values


def test_main_window_auxiliary_progress_runs_on_ui_thread(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    application_thread = QApplication.instance().thread()
    progress_updates = []

    window._launch_callable(
        lambda report: report(37, "Encoding clip 1 of 1"),
        on_progress=lambda percent, message: progress_updates.append(
            (percent, message, QThread.currentThread() == application_thread),
        ),
    )

    qtbot.waitUntil(lambda: bool(progress_updates), timeout=3000)
    assert progress_updates == [(37, "Encoding clip 1 of 1", True)]
    qtbot.waitUntil(lambda: not window._aux_threads, timeout=3000)


def test_main_window_loads_google_rotation_keys_from_secure_slots(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    monkeypatch.setattr(
        "clipfinder.secure_credentials.load_credentials",
        lambda names: {
            "google": "primary-key",
            "google_slot_a": "secondary-key",
        },
    )
    window = MainWindow()
    qtbot.addWidget(window)
    window._config["google_api_key_slots"] = ["google_slot_a"]

    window._load_gui_secrets()

    assert window._config["google_api_key"] == "primary-key"
    assert window._config["google_api_keys"] == ["primary-key", "secondary-key"]


def test_invalid_google_service_account_shows_warning_dialog(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])

    class CapturedDialog:
        class Icon:
            Warning = "warning"
            Critical = "critical"

        instance = None

        def __init__(self, _parent) -> None:
            CapturedDialog.instance = self

        def setIcon(self, icon) -> None:
            self.icon = icon

        def setWindowTitle(self, title: str) -> None:
            self.title = title

        def setText(self, text: str) -> None:
            self.text = text

        def setDetailedText(self, details: str) -> None:
            self.details = details

        def exec(self) -> None:
            pass

    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(main_window, "QMessageBox", CapturedDialog)

    window._analysis_failed(
        "401 UNAUTHENTICATED",
        "reason: ACCOUNT_STATE_INVALID; service account is deleted or disabled",
    )

    assert CapturedDialog.instance.icon == CapturedDialog.Icon.Warning
    assert CapturedDialog.instance.title == "Google API key needs attention"
    assert "replace the saved key in Settings" in CapturedDialog.instance.text


def test_update_button_starts_background_check_and_restores_state(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    errors = []
    monkeypatch.setattr(window, "_show_error", lambda message, details: errors.append((message, details)))
    launched = {}
    monkeypatch.setattr(
        window,
        "_launch_callable",
        lambda function, on_success, on_failure: launched.update(
            function=function, on_success=on_success, on_failure=on_failure,
        ),
    )

    window.update_button.click()

    assert launched["function"].__name__ == "check_for_updates"
    assert not window.update_button.isEnabled()
    assert window.update_button.text() == "Checking…"
    launched["on_failure"]("offline", "network unavailable")
    assert window.update_button.isEnabled()
    assert window.update_button.text() == "Check for updates"
    assert errors == [("Could not check for updates", "offline\n\nnetwork unavailable")]


def test_startup_update_check_shows_available_update_dialog(qtbot, monkeypatch) -> None:
    from types import SimpleNamespace

    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    shown = []
    monkeypatch.setattr(
        QMessageBox, "exec", lambda dialog: shown.append((dialog.windowTitle(), dialog.text())) or 0,
    )
    update = SimpleNamespace(update_available=True, version="9.9.9", download_url="https://example.test/update.zip")

    window._update_check_completed(update, interactive=False)

    assert len(shown) == 1
    assert shown[0][0] == "Update available"
    assert "9.9.9 is available" in shown[0][1]


def test_export_button_handlers_ignore_clicked_boolean(qtbot, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    requested_modes: list[bool] = []
    monkeypatch.setattr(window, "_export_video", lambda selected_only: requested_modes.append(selected_only))

    window._export_selected_video(True)
    window._export_all_video(True)

    assert requested_modes == [True, False]