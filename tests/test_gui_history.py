import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from clipfinder.gui.main_window import MainWindow
from clipfinder.models import Clip, ClipTrendTerm, SourceMetadata
from clipfinder.storage import ClipStorage


def make_window(qtbot, monkeypatch, output_dir: Path) -> MainWindow:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    window.output_dir = output_dir
    return window


def test_main_window_title_includes_application_version(qtbot, monkeypatch, tmp_path: Path) -> None:
    from clipfinder import __version__

    window = make_window(qtbot, monkeypatch, tmp_path)

    assert window.windowTitle() == f"Clip Finder {__version__}"


def test_history_load_shows_legacy_youtube_thumbnail_without_clip_selection(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    requested_thumbnails = []
    monkeypatch.setattr(window.player, "set_thumbnail", requested_thumbnails.append)
    monkeypatch.setattr(window.player, "set_source", lambda _source: None)
    metadata = SourceMetadata(
        video_id="legacy-video",
        title="Legacy video",
        duration=60,
        source_url="https://youtu.be/legacy-video",
    )

    window._history_loaded({"metadata": metadata, "clips": [], "transcript": None})

    assert window.model.clips == []
    assert requested_thumbnails == ["https://i.ytimg.com/vi/legacy-video/hqdefault.jpg"]


def test_history_reload_preserves_trend_evidence_for_results_view(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    metadata = SourceMetadata(video_id="trend-video", title="Trends", duration=60)
    clip = Clip(
        id="clip-1", video_id="trend-video", start_seconds=10, end_seconds=40,
        start_hms="00:00:10", end_hms="00:00:40", duration=30, score=82,
        title="Moment", hook="Hook", reason="Payoff", transcript_excerpt="Words",
        base_score=76, trend_boost=6, trend_reason="Strong specific signal",
        trend_terms=[ClipTrendTerm(
            term="example topic", provider="wikipedia", geo="US", timeframe="7d",
            signal_value=72, relevance=88, qualified=True,
        )],
    )
    monkeypatch.setattr(window.player, "set_thumbnail", lambda _thumbnail: None)
    monkeypatch.setattr(window.player, "set_source", lambda _source: None)
    monkeypatch.setattr(window.player, "set_clip", lambda *_args: None)

    window._history_loaded({"metadata": metadata, "clips": [clip], "transcript": None})
    window.table.setCurrentIndex(window.model.index(0, 0))

    assert window.model.clips[0].trend_terms[0].term == "example topic"
    assert not window.table.isColumnHidden(9)
    assert "example topic | qualified" in window.visual_details.toPlainText()
    assert "wikipedia | US | 7d" in window.visual_details.toPlainText()
    assert "Strong specific signal" in window.visual_details.toPlainText()


def test_history_reload_restores_cached_signal_columns_details_and_timeline(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    metadata = SourceMetadata(video_id="signal-video", title="Signals", duration=60)
    clip = Clip(
        id="signal-clip", video_id="signal-video", start_seconds=10, end_seconds=30,
        start_hms="00:00:10", end_hms="00:00:30", duration=20, score=82,
        title="Moment", hook="Hook", reason="Payoff", transcript_excerpt="Words",
        base_score=78, signal_score=84, signal_boost=4,
        signal_reason="Fused positive signal score produced a boost.",
        signal_evidence={"youtube_heatmap": .84},
    )
    cache_dir = tmp_path / "signal-video"
    cache_dir.mkdir()
    (cache_dir / "signals.json").write_text(json.dumps({
        "schema_version": 2,
        "video_id": "signal-video",
        "source_fingerprint": "unused-by-viewer",
        "providers": {"youtube_heatmap": {"tracks": [{
            "name": "youtube_heatmap", "source": "youtube", "native_resolution_sec": 8,
            "grid_sec": 1, "available": True, "role": "positive",
            "values": [{
                "start_seconds": 8, "end_seconds": 16, "value": .9,
                "native_bucket_sec": 8, "native_start_seconds": 8, "native_end_seconds": 16,
            }],
        }]}}
    }), encoding="utf-8")
    monkeypatch.setattr(window.player, "set_thumbnail", lambda _thumbnail: None)
    monkeypatch.setattr(window.player, "set_source", lambda _source: None)
    monkeypatch.setattr(window.player, "set_clip", lambda *_args: None)

    window._history_loaded({"metadata": metadata, "clips": [clip], "transcript": None})
    window.table.setCurrentIndex(window.model.index(0, 0))
    qtbot.waitUntil(lambda: bool(getattr(window, "_signal_tracks", [])), timeout=3000)

    assert not window.table.isColumnHidden(12)
    assert not window.table.isColumnHidden(13)
    assert not window.signal_timeline.isHidden()
    assert "youtube_heatmap | region | 8.000s" in window.visual_details.toPlainText()


def test_history_thumbnail_is_not_selected_as_video(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    video_dir = tmp_path / "history-video"
    video_dir.mkdir()
    (video_dir / "history-video.jpg").touch()
    (video_dir / "history-video.mp3").touch()
    window._metadata = SourceMetadata(
        video_id="history-video",
        title="History video",
        duration=60,
        source_url="https://example.test/video",
    )

    assert window._video_path() is None


def test_history_without_video_hides_video_surface_and_keeps_thumbnail(qtbot, tmp_path: Path) -> None:
    from PySide6.QtGui import QColor, QImage

    from clipfinder.gui.widgets.player_panel import PlayerPanel

    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()
    thumbnail = tmp_path / "history-thumbnail.png"
    image = QImage(64, 64, QImage.Format.Format_RGB32)
    image.fill(QColor("#d14b36"))
    assert image.save(str(thumbnail))

    panel.set_thumbnail(thumbnail)
    panel.set_source(None)
    qtbot.wait(30)

    assert not panel.video_widget.isVisible()
    assert panel.thumbnail_view.isVisible()
    assert not panel.thumbnail_view.pixmap().isNull()


def test_visual_checkbox_is_available_and_off_by_default(qtbot, monkeypatch, tmp_path: Path) -> None:
    from clipfinder.config import DEFAULTS

    monkeypatch.setattr("clipfinder.config.load_config", lambda *_args, **_kwargs: DEFAULTS.copy())
    window = make_window(qtbot, monkeypatch, tmp_path)

    assert window.visual_checkbox.text() == "AI video analysis"
    assert not window.visual_checkbox.isChecked()
    assert "vision model" in window.visual_checkbox.toolTip()


def test_history_worker_extracts_thumbnail_for_legacy_local_video(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path / "output")
    source = tmp_path / "source.mp4"
    source.touch()
    video_dir = window.output_dir / "legacy-local"
    video_dir.mkdir(parents=True)
    metadata = SourceMetadata(
        video_id="legacy-local",
        title="Local video",
        duration=60,
        source_url=str(source),
        is_local=True,
    )
    (video_dir / "clips.json").write_text(
        json.dumps({"metadata": metadata.model_dump(mode="json"), "clips": []}),
        encoding="utf-8",
    )
    calls = []

    def fake_extract(video_path: Path, thumbnail_path: Path) -> Path:
        calls.append((video_path, thumbnail_path))
        thumbnail_path.write_bytes(b"thumbnail")
        return thumbnail_path

    monkeypatch.setattr("clipfinder.audio.extract_thumbnail", fake_extract)
    jobs = []
    monkeypatch.setattr(window, "_launch_callable", lambda function, **_kwargs: jobs.append(function))

    window._load_history("legacy-local")
    loaded = jobs[0]()

    assert loaded["metadata"].thumbnail_url is None
    assert calls == [(source, video_dir / "thumbnail.jpg")]
    assert (video_dir / "thumbnail.jpg").read_bytes() == b"thumbnail"


def test_history_panel_delete_button_emits_selected_video(qtbot) -> None:
    from datetime import datetime

    from clipfinder.gui.widgets.history_panel import HistoryPanel

    panel = HistoryPanel()
    qtbot.addWidget(panel)
    requested = []
    panel.deleteRequested.connect(requested.append)
    panel.set_history([{
        "video_id": "video-1",
        "title": "Test video",
        "analyzed_at": datetime.now(),
        "clip_count": 2,
    }])
    panel.items.setCurrentRow(0)

    assert panel.delete_button.isEnabled()
    qtbot.mouseClick(panel.delete_button, Qt.MouseButton.LeftButton)
    assert requested == ["video-1"]


def test_deleting_history_entry_confirms_and_removes_saved_folder(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test video", duration=60)
    storage = ClipStorage(tmp_path)
    storage.save(metadata, [])
    (tmp_path / "video-1" / "transcript.json").write_text("cached", encoding="utf-8")
    window._metadata = metadata
    window.source.setText("currently loaded source")
    confirmations = []
    monkeypatch.setattr(
        "clipfinder.gui.main_window.QMessageBox.question",
        lambda *args: confirmations.append(args[2]) or QMessageBox.StandardButton.Yes,
    )
    def launch_after_unload(function, on_success=None, **_kwargs) -> None:
        assert window._metadata is None
        assert window.source.text() == ""
        assert window.model.clips == []
        on_success(function())

    monkeypatch.setattr(window, "_launch_callable", launch_after_unload)

    window._delete_history_entry("video-1")

    assert "Permanently delete" in confirmations[0]
    assert not (tmp_path / "video-1").exists()
    assert storage.list_clips("video-1") == []