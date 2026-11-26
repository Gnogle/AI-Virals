import threading

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from clipfinder.gui.main_window import MainWindow
from clipfinder.gui.models.clips_model import ClipsTableModel
from clipfinder.models import Clip, SignalTrack, SignalValue


def make_clip(**updates) -> Clip:
    values = {
        "id": "clip-1", "video_id": "video-1", "start_seconds": 10, "end_seconds": 40,
        "start_hms": "00:00:10", "end_hms": "00:00:40", "duration": 30, "score": 80,
        "title": "Moment", "hook": "Hook", "reason": "Payoff", "transcript_excerpt": "Words",
    }
    values.update(updates)
    return Clip(**values)


def make_window(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    window.output_dir = tmp_path
    return window


def test_signals_remain_disabled_by_default(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("clipfinder.config.load_config", lambda: {})
    window = make_window(qtbot, monkeypatch, tmp_path)

    assert not window.signals_checkbox.isChecked()
    assert window.probe_signals_button.isHidden()


def test_signal_run_checkbox_override_does_not_mutate_settings(qtbot, monkeypatch, tmp_path):
    window = make_window(qtbot, monkeypatch, tmp_path)
    original = {"enabled": True, "analysis": {"prompt_hints": False}}
    config = {"signals": original}

    run_settings = window._signals_config_for_run(config, False)

    assert run_settings["enabled"] is False
    assert run_settings["analysis"] == {"prompt_hints": False}
    assert original["enabled"] is True
    assert config["signals"] is original


def test_signal_columns_are_hidden_without_data_and_visible_with_data(qtbot, monkeypatch, tmp_path):
    window = make_window(qtbot, monkeypatch, tmp_path)
    window.model.replace_clips([make_clip()])
    window._update_signal_columns()
    assert window.table.isColumnHidden(12)
    assert window.table.isColumnHidden(13)

    window.model.replace_clips([make_clip(signal_score=72, signal_boost=2, signal_evidence={"laughter": .72})])
    window._update_signal_columns()

    assert not window.table.isColumnHidden(12)
    assert not window.table.isColumnHidden(13)
    assert window.model.data(window.model.index(0, 12)) == "72"
    assert window.model.data(window.model.index(0, 13)) == "+2.0"


def test_signal_sort_and_timestamp_edits_preserve_signal_fields(qtbot):
    first = make_clip(id="first", score=90, signal_score=60, signal_boost=1, signal_evidence={"laughter": .6})
    second = make_clip(id="second", score=70, signal_score=80, signal_boost=2, signal_evidence={"applause_cheer": .8})
    model = ClipsTableModel([first, second])

    model.sort(12, Qt.SortOrder.DescendingOrder)
    assert model.clip_at(0).id == "second"
    assert model.setData(model.index(0, 3), "00:00:12.000", Qt.ItemDataRole.EditRole)
    edited = model.clip_at(0)

    assert edited.signal_score == 80
    assert edited.signal_boost == 2
    assert edited.signal_evidence == {"applause_cheer": .8}


def test_capped_signal_tooltip_and_coarse_track_details(qtbot, monkeypatch, tmp_path):
    window = make_window(qtbot, monkeypatch, tmp_path)
    clip = make_clip(score=80, base_score=70, trend_boost=5, signal_score=90, signal_boost=5, boost_capped=True)
    model = ClipsTableModel([clip])
    tooltip = model.data(model.index(0, 1), Qt.ItemDataRole.ToolTipRole)
    track = SignalTrack(
        name="youtube_heatmap", source="youtube", native_resolution_sec=12, grid_sec=1,
        values=[SignalValue(
            start_seconds=0, end_seconds=12, value=.8, native_bucket_sec=12,
            native_start_seconds=0, native_end_seconds=12,
        )],
    )

    assert tooltip == "Final = base 70.0 + trend 5.0 + signal 5.0 (capped)"
    details = window._clip_details_text(clip, [track])
    assert "youtube_heatmap | region | 12.000s | 80.0 | yes" in details


def test_signal_probe_runs_metadata_only_off_ui_thread(qtbot, monkeypatch, tmp_path):
    window = make_window(qtbot, monkeypatch, tmp_path)
    window.source.setText("https://example.test/video")
    ui_thread = threading.get_ident()
    calls = []
    results = []

    class FakeDownloader:
        def metadata_payload(self, source):
            calls.append(("metadata", source, threading.get_ident()))
            return {"heatmap": [], "subtitles": {}}

        def download_audio(self, *_args, **_kwargs):
            raise AssertionError("probe must not download audio")

        def download_video(self, *_args, **_kwargs):
            raise AssertionError("probe must not download video")

        def close(self):
            pass

    monkeypatch.setattr("clipfinder.downloader.YtDlp", FakeDownloader)
    monkeypatch.setattr(
        "clipfinder.gui.main_window.QMessageBox.information",
        lambda _parent, _title, message: results.append(message),
    )

    window._probe_signals_for_url()
    qtbot.waitUntil(lambda: bool(results), timeout=3000)

    assert calls == [("metadata", "https://example.test/video", calls[0][2])]
    assert calls[0][2] != ui_thread
    assert "Viewer heatmap: unavailable (No replay heatmap for this video.)" in results[0]
    assert "Chat replay: unavailable" in results[0]
    assert window.probe_signals_button.isEnabled()
