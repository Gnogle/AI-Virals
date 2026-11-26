import sys
from pathlib import Path
from types import SimpleNamespace

import yaml
from PySide6.QtWidgets import QMessageBox

from clipfinder.gui.widgets import settings_dialog
from clipfinder.gui.widgets.settings_dialog import SettingsDialog


def test_settings_save_secrets_only_to_keyring(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    saved: dict[tuple[str, str], str] = {}
    keyring = SimpleNamespace(set_password=lambda service, user, secret: saved.__setitem__((service, user), secret))
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.config_path = tmp_path / "config.yaml"
    dialog.llm_model.setText("test-model")
    dialog.llm_timeout.setValue(1200)
    dialog.llm_max_output_tokens.setValue(2048)
    dialog.llm_reasoning_effort.setCurrentText("medium")
    dialog.openai_key.setText("secret-openai-test")
    dialog.anthropic_key.setText("secret-anthropic-test")
    dialog.google_key.setText("secret-google-test")
    dialog.youtube_api_key.setText("secret-youtube-test")
    dialog._set_provider(dialog.trend_provider, "youtube")
    dialog.youtube_max_search_calls_per_day.setValue(27)
    dialog.transcriber.setCurrentText("custom")
    dialog.transcription_model.setText("large-v3-turbo")
    dialog.google_transcription_timeout.setValue(420)
    dialog.transcription_base_url.setText("http://127.0.0.1:8000/v1")
    dialog.transcription_key.setText("secret-whisper-test")

    dialog._save()

    written = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))
    assert saved == {
        ("clipfinder", "openai"): "secret-openai-test",
        ("clipfinder", "anthropic"): "secret-anthropic-test",
        ("clipfinder", "google"): "secret-google-test",
        ("clipfinder", "youtube"): "secret-youtube-test",
        ("clipfinder", "custom_whisper"): "secret-whisper-test",
    }
    assert "openai_api_key" not in written
    assert "anthropic_api_key" not in written
    assert "google_api_key" not in written
    assert written["transcriber"] == "custom"
    assert written["transcription_model"] == "large-v3-turbo"
    assert written["google_transcription_timeout_sec"] == 420
    assert written["trends"]["provider"] == "youtube"
    assert written["trends"]["youtube_max_search_calls_per_day"] == 27
    assert written["transcription_base_url"] == "http://127.0.0.1:8000/v1"
    assert written["llm_timeout_sec"] == 1200
    assert written["llm_max_output_tokens"] == 2048
    assert written["llm_reasoning_effort"] == "medium"
    assert "secret-openai-test" not in dialog.config_path.read_text(encoding="utf-8")
    assert "secret-anthropic-test" not in dialog.config_path.read_text(encoding="utf-8")
    assert "secret-google-test" not in dialog.config_path.read_text(encoding="utf-8")
    assert "secret-youtube-test" not in dialog.config_path.read_text(encoding="utf-8")
    assert "secret-whisper-test" not in dialog.config_path.read_text(encoding="utf-8")
    assert dialog.result() == dialog.DialogCode.Accepted


def test_google_transcriber_selects_gemini_transcription_model(qtbot, tmp_path: Path) -> None:
    dialog = SettingsDialog(output_dir=tmp_path / "output")

    dialog.transcriber.setCurrentText("google")

    assert dialog.transcription_model.text() == "gemini-3.5-transcribe"


def test_trend_provider_settings_show_only_selected_provider_controls(qtbot, tmp_path: Path) -> None:
    dialog = SettingsDialog(output_dir=tmp_path / "output")

    dialog._set_provider(dialog.trend_provider, "google_trends")
    assert not dialog.google_trends_options.isHidden()
    assert dialog.youtube_options.isHidden()
    assert dialog.google_auto_anchor.isChecked()
    assert "direct trends-lookup" in dialog.google_anchor_term.toolTip()
    assert "flatten smaller terms" in dialog.google_anchor_term.toolTip()

    dialog._set_provider(dialog.trend_provider, "youtube")
    assert dialog.google_trends_options.isHidden()
    assert not dialog.youtube_options.isHidden()
    assert dialog.youtube_max_search_calls_per_day.value() == 100
    dialog.close()


def test_settings_adds_google_key_to_keyring_without_writing_it_to_yaml(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    saved: dict[tuple[str, str], str] = {}
    keyring = SimpleNamespace(
        set_password=lambda service, user, secret: saved.__setitem__((service, user), secret),
    )
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.config_path = tmp_path / "config.yaml"
    dialog._add_google_key_row()
    dialog.google_key_rows[-1].setText("secondary-google-secret")

    dialog._save()

    written = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))
    slot_name = written["google_api_key_slots"][0]
    assert slot_name.startswith("google_extra_")
    assert saved[("clipfinder", slot_name)] == "secondary-google-secret"
    assert "secondary-google-secret" not in dialog.config_path.read_text(encoding="utf-8")


def test_settings_preserves_existing_google_key_slot_when_field_is_blank(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {"google_api_key_slots": ["google_extra_saved"]})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.config_path = tmp_path / "config.yaml"

    dialog._save()

    written = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))
    assert written["google_api_key_slots"] == ["google_extra_saved"]


def test_local_connection_test_finishes_and_reports_success(qtbot, tmp_path: Path, monkeypatch) -> None:
    class FakeProvider:
        def __init__(self, model, base_url=None, api_key=None, timeout=None, max_retries=None, max_tokens=None):
            assert model == "local-model"
            assert base_url == "http://localhost:1234/v1"
            assert timeout == 600.0
            assert max_retries == 0
            assert max_tokens == 128

        def complete(self, _system, _user):
            return '{"connection":"ok"}'

    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    monkeypatch.setattr(
        "clipfinder.llm.openai_compatible.OpenAICompatibleProvider", FakeProvider
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.llm_model.setText("local-model")

    dialog._test_connection()

    qtbot.waitUntil(lambda: dialog.test_status.text() == "Connected", timeout=3000)
    assert dialog.test_button.isEnabled()
    dialog.close()


def test_signals_settings_round_trip_and_path_validation(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("clipfinder.secure_credentials.save_credentials", lambda *_args, **_kwargs: "keyring")
    chat_log = tmp_path / "chat.csv"
    chat_log.write_text("timestamp,text\n1,hello\n", encoding="utf-8")
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.signals_enabled.setChecked(True)
    dialog.viewer_enabled.setChecked(False)
    dialog.heatmap_enabled.setChecked(False)
    dialog.chat_log_path.setText(str(chat_log))
    dialog.keep_raw_chat.setChecked(True)
    dialog.audio_enabled.setChecked(False)
    dialog.loudness_enabled.setChecked(False)
    dialog.sound_events_enabled.setChecked(True)
    dialog.prompt_hints.setChecked(False)
    dialog.signal_weight.setValue(0.4)
    dialog.signal_cap.setValue(7.5)
    dialog.signal_min_base.setValue(62)
    dialog.prefilter_keep.setValue(75)
    dialog.fusion_weights.setPlainText('{"viewer_heatmap": 0.75}')

    dialog._save()

    saved = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))["signals"]
    assert saved["enabled"] is True
    assert saved["viewer"]["enabled"] is False
    assert saved["viewer"]["chat_log_path"] == str(chat_log)
    assert saved["viewer"]["keep_raw_chat"] is True
    assert saved["audio"]["enabled"] is False
    assert saved["audio"]["sound_events"]["enabled"] is True
    assert saved["analysis"]["prompt_hints"] is False
    assert saved["analysis"]["signal_boost_weight"] == 0.4
    assert saved["analysis"]["signal_boost_cap"] == 7.5
    assert saved["analysis"]["prefilter_skip_fraction"] == 0.25
    assert saved["analysis"]["fusion_weights"] == {"viewer_heatmap": 0.75}

    reopened = SettingsDialog(output_dir=tmp_path / "output")
    assert reopened.signals_enabled.isChecked()
    assert reopened.chat_log_path.text() == str(chat_log)
    assert not reopened.prompt_hints.isChecked()
    assert reopened.prefilter_keep.value() == 75
    reopened.close()


def test_invalid_signal_settings_are_not_written(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "clipfinder.gui.widgets.settings_dialog.QMessageBox.warning",
        lambda *_args, **_kwargs: None,
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.sound_event_low.setValue(0.8)
    dialog.sound_event_high.setValue(0.7)

    dialog._save()

    assert not (tmp_path / "config.yaml").exists()
    assert dialog.result() != dialog.DialogCode.Accepted


def test_sound_model_fetch_shows_license_and_progress(qtbot, tmp_path: Path, monkeypatch) -> None:
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    confirmations = []
    monkeypatch.setattr(
        "clipfinder.gui.widgets.settings_dialog.QMessageBox.question",
        lambda _parent, _title, message, *_args: confirmations.append(message) or QMessageBox.StandardButton.Yes,
    )
    def fake_fetch(*, yes, on_progress, cancel_event):
        assert yes is True
        assert not cancel_event.is_set()
        on_progress(50, "Downloading test model")
        return tmp_path / "yamnet.onnx"

    monkeypatch.setattr("clipfinder.signals.providers.sound_events.fetch_yamnet_model", fake_fetch)
    jobs = {}

    def capture(function, success, failure, on_progress=None):
        jobs.update(function=function, success=success, failure=failure, progress=on_progress)

    monkeypatch.setattr(dialog, "_run_auxiliary", capture)
    dialog._fetch_sound_model()

    assert "14 MB" in confirmations[0]
    assert "Apache-2.0" in confirmations[0]
    result = jobs["function"](jobs["progress"])
    assert dialog.model_fetch_progress.value() == 50
    jobs["success"](result)
    assert dialog.sound_model_status.text().startswith(("Missing;", "Installed ("))
    assert "Apache-2.0" in dialog.sound_model_status.text()


def test_local_connection_test_displays_request_error(qtbot, tmp_path: Path, monkeypatch) -> None:
    class FailingProvider:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, _system, _user):
            raise ConnectionError("LM Studio server is not responding")

    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    monkeypatch.setattr(
        "clipfinder.llm.openai_compatible.OpenAICompatibleProvider", FailingProvider
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.llm_model.setText("local-model")

    dialog._test_connection()

    qtbot.waitUntil(lambda: dialog.test_status.text().startswith("Failed:"), timeout=3000)
    assert "not responding" in dialog.test_status.text()
    assert dialog.test_button.isEnabled()
    dialog.close()


def test_google_connection_test_falls_back_to_saved_secondary_key(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        settings_dialog,
        "load_config",
        lambda _path: {"google_api_key_slots": ["google_extra_saved"]},
    )
    monkeypatch.setattr(
        "clipfinder.secure_credentials.load_credentials",
        lambda _names: {"google": "invalid-primary", "google_extra_saved": "valid-secondary"},
    )
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    keys_tried = []

    class FakeGoogleProvider:
        def __init__(self, model: str, api_key: str) -> None:
            self.model_used = model
            self.api_key = api_key
            keys_tried.append(api_key)

        def complete(self, _system: str, _user: str) -> str:
            if self.api_key == "invalid-primary":
                raise RuntimeError("401 UNAUTHENTICATED")
            return '{"connection":"ok"}'

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "clipfinder.llm.google_ai_studio.GoogleAIStudioProvider", FakeGoogleProvider
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog._set_provider(dialog.provider, "google")
    dialog.llm_model.setText("gemini-test")

    dialog._test_connection()

    qtbot.waitUntil(
        lambda: dialog.test_status.text().startswith("Google key test complete: 1/2 connected."),
        timeout=3000,
    )
    assert keys_tried == ["invalid-primary", "valid-secondary"]
    assert dialog.test_button.isEnabled()
    dialog.close()


def test_google_connection_test_checks_each_key_and_closes_between_them(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        settings_dialog,
        "load_config",
        lambda _path: {"google_api_key_slots": ["google_extra_saved"]},
    )
    monkeypatch.setattr(
        "clipfinder.secure_credentials.load_credentials",
        lambda _names: {"google": "key-one", "google_extra_saved": "key-two"},
    )
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    events = []

    class FakeGoogleProvider:
        def __init__(self, model: str, api_key: str) -> None:
            self.model_used = model
            self.api_key = api_key
            events.append(("connect", api_key))

        def complete(self, _system: str, _user: str) -> str:
            events.append(("test", self.api_key))
            return '{"connection":"ok"}'

        def close(self) -> None:
            events.append(("close", self.api_key))

    monkeypatch.setattr(
        "clipfinder.llm.google_ai_studio.GoogleAIStudioProvider", FakeGoogleProvider
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog._set_provider(dialog.provider, "google")
    dialog.llm_model.setText("gemini-test")

    dialog._test_connection()

    qtbot.waitUntil(
        lambda: dialog.test_status.text().startswith("Google key test complete: 2/2 connected."),
        timeout=3000,
    )
    assert events == [
        ("connect", "key-one"),
        ("test", "key-one"),
        ("close", "key-one"),
        ("connect", "key-two"),
        ("test", "key-two"),
        ("close", "key-two"),
    ]
    assert dialog.test_status.wordWrap()
    assert dialog.test_status.text().splitlines() == [
        "Google key test complete: 2/2 connected.",
        "Key 1: connected using gemini-test",
        "Key 2: connected using gemini-test",
    ]
    assert dialog.test_button.isEnabled()
    dialog.close()


def test_visual_settings_save_nested_configuration(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.config_path = tmp_path / "config.yaml"
    dialog.visual_enabled.setChecked(True)
    dialog.visual_mode.setCurrentText("full")
    dialog.visual_interval.setValue(2.5)
    dialog.visual_max_frames.setValue(120)
    dialog.visual_provider.setCurrentText("anthropic")
    dialog.visual_model.setText("claude-vision")
    dialog.visual_weight.setValue(0.4)

    dialog._save()

    saved = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))["visual_analysis"]
    assert saved["enabled"] is True
    assert saved["mode"] == "full"
    assert saved["frame_interval_sec"] == 2.5
    assert saved["max_frames"] == 120
    assert saved["provider"] == "anthropic"
    assert saved["model"] == "claude-vision"
    assert saved["visual_weight"] == 0.4


def test_google_ai_studio_provider_is_saved_for_text_and_vision(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.config_path = tmp_path / "config.yaml"
    dialog._set_provider(dialog.provider, "google")
    dialog._set_provider(dialog.visual_provider, "google")
    dialog.llm_model.setText("gemini-2.5-flash")
    dialog.visual_model.setText("gemini-2.5-flash")

    dialog._save()

    saved = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))
    assert saved["llm_provider"] == "google"
    assert saved["visual_analysis"]["provider"] == "google"


def test_test_vision_model_sends_sample_image_in_worker(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    seen = []

    class FakeVisionProvider:
        def complete_frames(self, frames, prompt):
            seen.append((frames, prompt))
            assert Path(frames[0].path).is_file()
            assert Path(frames[0].path).suffix == ".png"
            return '{"frames":[]}'

    monkeypatch.setattr(
        "clipfinder.pipeline._make_visual_provider", lambda _visual_settings, _settings: FakeVisionProvider()
    )
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    dialog.visual_model.setText("vision-test")

    dialog._test_visual_model()

    qtbot.waitUntil(lambda: dialog.test_visual_status.text() == "Connected using vision-test", timeout=3000)
    assert seen[0][0][0].timestamp == 0
    assert "strict JSON" in seen[0][1]
    assert dialog.test_visual_button.isEnabled()
    dialog.close()


def test_settings_content_scrolls_inside_bounded_dialog(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    qtbot.addWidget(dialog)
    dialog.visual_toggle.setChecked(True)
    dialog.show()
    qtbot.wait(50)

    assert dialog.height() <= dialog.maximumHeight()
    assert dialog.scroll_area.verticalScrollBar().maximum() > 0
    assert dialog.save_button.parentWidget() is dialog
    dialog.close()


def test_dropdown_and_spin_controls_ignore_wheel_events(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")

    class WheelEvent:
        ignored = False

        def ignore(self) -> None:
            self.ignored = True

    for control in (dialog.visual_provider, dialog.top_n, dialog.padding):
        before = control.currentText() if hasattr(control, "currentText") else control.value()
        event = WheelEvent()

        control.wheelEvent(event)

        after = control.currentText() if hasattr(control, "currentText") else control.value()
        assert event.ignored
        assert after == before
    dialog.close()


def test_setting_names_show_hover_hints(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings_dialog, "load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    labels = {label.text(): label for label in dialog.findChildren(settings_dialog.QLabel)}

    for name in ("Transcription backend", "Frame interval (seconds)", "Top N", "Output folder"):
        assert labels[name].toolTip()
    assert dialog.transcriber.toolTip()
    dialog.close()


    def test_trends_settings_save_nested_values_and_stoplist(qtbot, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(settings_dialog, "load_config", lambda *_args, **_kwargs: {})
        monkeypatch.setattr(
            settings_dialog, "load_config_with_sources",
            lambda *_args: ({"trends": {}, "visual_analysis": {}, "local_llm": {}}, {}),
        )
        monkeypatch.setattr("clipfinder.secure_credentials.save_credentials", lambda *_args, **_kwargs: "keyring")
        dialog = SettingsDialog(output_dir=tmp_path / "output")
        dialog.config_path = tmp_path / "config.yaml"
        dialog.trends_user_agent.setText("Clip Finder/1.0 (contact: clips@example.com)")
        dialog.trends_enabled.setChecked(True)
        dialog.trends_geo.setText("CA")
        dialog.trends_timeframe.setText("14d")
        dialog.trends_max_terms.setValue(25)
        dialog.trends_weight.setValue(0.25)
        dialog.trends_stoplist.setPlainText("general phrase\nlow signal")

        dialog._save()

        trends = yaml.safe_load(dialog.config_path.read_text(encoding="utf-8"))["trends"]
        assert trends["enabled"] is True
        assert trends["provider"] == "wikipedia"
        assert trends["geo"] == "CA"
        assert trends["timeframe"] == "14d"
        assert trends["max_terms"] == 25
        assert trends["trend_weight"] == 0.25
        assert trends["term_stoplist"] == ["general phrase", "low signal"]


    def test_enabled_trends_reject_invalid_wikimedia_contact(qtbot, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(settings_dialog, "load_config", lambda *_args, **_kwargs: {})
        dialog = SettingsDialog(output_dir=tmp_path / "output")
        dialog.config_path = tmp_path / "config.yaml"
        dialog.trends_user_agent.setText("Clip Finder/1.0 (contact: clips@example.com)")
        dialog.trends_enabled.setChecked(True)
        dialog.trends_user_agent.setText("ClipFinder/0.1 (contact: REPLACE_WITH_CONTACT)")

        dialog._save()

        assert dialog.trends_enabled.isChecked()
        assert "contact" in dialog.trends_user_agent_error.text().casefold()
        assert not dialog.config_path.exists()


    def test_trend_provider_diagnostic_runs_in_worker_and_reports_cached_result(qtbot, tmp_path: Path, monkeypatch) -> None:
        from PySide6.QtWidgets import QApplication

        from clipfinder.gui.widgets.settings_dialog import QThread

        monkeypatch.setattr(settings_dialog, "load_config", lambda *_args, **_kwargs: {})
        thread_checks = []

        def diagnostic(_settings, _database_path, cancel_event=None):
            thread_checks.append(QThread.currentThread() != QApplication.instance().thread())
            return {
                "term": "Python", "signal": {"ok": True, "value_0_100": 62, "raw": {"source": "test"}},
                "cached": True, "warnings": [], "requests_made": 0,
            }

        monkeypatch.setattr("clipfinder.trends.diagnostics.test_trend_provider", diagnostic)
        dialog = SettingsDialog(output_dir=tmp_path / "output")
        dialog.trends_user_agent.setText("Clip Finder/1.0 (contact: clips@example.com)")

        dialog._test_trend_provider()

        qtbot.waitUntil(lambda: "cached: yes" in dialog.trend_test_status.text(), timeout=3000)
        assert thread_checks == [True]
        assert "62.0/100" in dialog.trend_test_status.text()
        assert dialog.test_trend_button.isEnabled()
        dialog.close()


    def test_trend_provider_diagnostic_displays_failure(qtbot, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(settings_dialog, "load_config", lambda *_args, **_kwargs: {})

        def fail_diagnostic(*_args, **_kwargs):
            raise ConnectionError("provider unavailable")

        monkeypatch.setattr("clipfinder.trends.diagnostics.test_trend_provider", fail_diagnostic)
        dialog = SettingsDialog(output_dir=tmp_path / "output")
        dialog.trends_user_agent.setText("Clip Finder/1.0 (contact: clips@example.com)")

        dialog._test_trend_provider()

        qtbot.waitUntil(lambda: dialog.trend_test_status.text().startswith("Failed:"), timeout=3000)
        assert "provider unavailable" in dialog.trend_test_status.text()
        assert dialog.test_trend_button.isEnabled()
        dialog.close()


    def test_effective_values_view_displays_preset_provenance(qtbot, tmp_path: Path, monkeypatch) -> None:
        effective = {"preset": "low_vram", "window_min": 5, "trends": {"max_terms": 20}}
        sources = {"preset": "config file", "window_min": "preset", "trends.max_terms": "preset"}
        monkeypatch.setattr(settings_dialog, "load_config", lambda *_args, **_kwargs: {})
        monkeypatch.setattr(settings_dialog, "load_config_with_sources", lambda *_args: (effective, sources))
        captured = []
        monkeypatch.setattr(
            settings_dialog.QDialog, "exec",
            lambda dialog: captured.append(dialog.findChild(settings_dialog.QTableWidget)) or 0,
        )
        dialog = SettingsDialog(output_dir=tmp_path / "output")

        dialog._show_effective_values()

        table = captured[0]
        rows = {
            table.item(row, 0).text(): (table.item(row, 1).text(), table.item(row, 2).text())
            for row in range(table.rowCount())
        }
        assert rows["window_min"] == ("5", "preset")
        assert rows["trends.max_terms"] == ("20", "preset")