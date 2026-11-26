from pathlib import Path

from PySide6.QtGui import QColor, QImage
from PySide6.QtMultimedia import QMediaPlayer

from clipfinder.gui.widgets.player_panel import PlayerPanel
from clipfinder.models import Clip


def test_player_shows_download_prompt_when_no_video_source(qtbot) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()

    panel.set_source(None)

    assert panel.preview_status.isVisible()
    assert "No video loaded" in panel.preview_status.text()
    assert panel.download_button.isVisible()
    assert not panel.play_button.isEnabled()


def test_play_clip_requests_preview_download_and_autoplay(qtbot) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    requests = []
    panel.downloadVideoRequested.connect(requests.append)
    panel.set_clip(Clip(
        id="clip-1",
        video_id="video-1",
        start_seconds=2,
        end_seconds=8,
        start_hms="00:00:02",
        end_hms="00:00:08",
        duration=6,
        score=90,
        title="Test clip",
        hook="A hook",
        reason="A reason",
        transcript_excerpt="A transcript",
    ))
    panel.set_source(None)

    assert panel.play_button.isEnabled()
    panel.play_button.click()
    panel.download_button.click()

    assert requests == [True, False]


def test_player_keeps_thumbnail_until_video_frame_is_ready(qtbot, tmp_path: Path) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()
    thumbnail = tmp_path / "thumbnail.png"
    image = QImage(320, 180, QImage.Format.Format_RGB32)
    image.fill(QColor("#d14b36"))
    assert image.save(str(thumbnail))

    panel.set_thumbnail(thumbnail)
    panel.set_source(None)

    assert panel.preview_stack.currentWidget() is panel.thumbnail_view
    assert not panel.preview_status.isVisible()
    assert not panel.thumbnail_view.pixmap().isNull()

    panel._video_availability_changed(True)

    assert panel.preview_stack.currentWidget() is panel.thumbnail_view

    class ValidFrame:
        @staticmethod
        def isValid() -> bool:
            return True

    panel._video_frame_changed(ValidFrame())

    assert panel.preview_stack.currentWidget() is panel.video_widget


def test_selecting_clip_restores_thumbnail_without_playing(qtbot, tmp_path: Path) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()
    thumbnail = tmp_path / "thumbnail.png"
    image = QImage(320, 180, QImage.Format.Format_RGB32)
    image.fill(QColor("#d14b36"))
    assert image.save(str(thumbnail))
    panel.set_thumbnail(thumbnail)

    class ValidFrame:
        @staticmethod
        def isValid() -> bool:
            return True

    panel._video_frame_changed(ValidFrame())
    panel.set_clip(Clip(
        id="clip-1",
        video_id="video-1",
        start_seconds=2,
        end_seconds=8,
        start_hms="00:00:02",
        end_hms="00:00:08",
        duration=6,
        score=90,
        title="Test clip",
        hook="A hook",
        reason="A reason",
        transcript_excerpt="A transcript",
    ))

    assert panel.preview_stack.currentWidget() is panel.thumbnail_view
    assert panel.player.playbackState().name != "PlayingState"


def test_player_assigns_local_source_and_shows_loading_state(qtbot, tmp_path: Path, monkeypatch) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()
    media_path = tmp_path / "preview.mp4"
    media_path.write_bytes(b"mock video")
    source_urls = []
    monkeypatch.setattr("clipfinder.gui.widgets.player_panel.validate_video_file", lambda _path: None)
    monkeypatch.setattr(QMediaPlayer, "setSource", lambda _self, url: source_urls.append(url))

    panel.set_source(media_path)

    assert Path(source_urls[0].toLocalFile()) == media_path.resolve()
    assert panel.preview_status.text() == "Loading video preview…"
    assert not panel.download_button.isVisible()
    assert panel.play_button.isEnabled()


def test_player_rejects_empty_video_before_media_backend(qtbot, tmp_path: Path, monkeypatch) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()
    empty_video = tmp_path / "empty.mp4"
    empty_video.touch()
    source_urls = []
    monkeypatch.setattr(QMediaPlayer, "setSource", lambda _self, url: source_urls.append(url))

    panel.set_source(empty_video)

    assert "Video file is empty or unreadable" in panel.preview_status.text()
    assert [url.toLocalFile() for url in source_urls] == [""]
    assert not panel.play_button.isEnabled()


def test_player_displays_media_error(qtbot) -> None:
    panel = PlayerPanel()
    qtbot.addWidget(panel)
    panel.show()

    panel._player_error(None, "Unsupported video format")

    assert panel.preview_status.isVisible()
    assert "Unsupported video format" in panel.preview_status.text()