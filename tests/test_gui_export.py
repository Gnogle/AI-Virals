from pathlib import Path

from PySide6.QtWidgets import QProgressDialog

from clipfinder.gui.main_window import MainWindow
from clipfinder.models import Clip, SourceMetadata


def make_clip(clip_id: str, start: float) -> Clip:
    return Clip(
        id=clip_id,
        video_id="video-1",
        start_seconds=start,
        end_seconds=start + 20,
        start_hms="00:00:00",
        end_hms="00:00:20",
        duration=20,
        score=80,
        title=clip_id,
        hook="Hook",
        reason="Reason",
        transcript_excerpt="Transcript",
    )


def test_export_selected_uses_chosen_folder_and_selected_clips(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    source = tmp_path / "source.mp4"
    source.touch()
    destination = tmp_path / "Chosen exports"
    clips = [make_clip("clip-a", 10), make_clip("clip-b", 40)]
    window.output_dir = tmp_path / "app-output"
    window._metadata = SourceMetadata(
        video_id="video-1", title="Test", duration=100, source_url=str(source), is_local=True,
    )
    window.model.replace_clips(clips)
    monkeypatch.setattr(window, "_selected_rows", lambda: [1])
    monkeypatch.setattr(
        "clipfinder.gui.main_window.QFileDialog.getExistingDirectory",
        lambda *_args, **_kwargs: str(destination),
    )
    jobs = []
    monkeypatch.setattr(
        window,
        "_launch_callable",
        lambda function, **callbacks: jobs.append((function, callbacks)),
    )
    exported = {}

    def fake_export(video_path, selected_clips, output_dir, on_progress=None):
        progress_dialog = window.findChild(QProgressDialog)
        assert progress_dialog is not None
        assert progress_dialog.maximum() == 0
        assert "Elapsed" in progress_dialog.labelText()
        exported.update(video_path=video_path, clips=selected_clips, output_dir=output_dir)
        if on_progress:
            on_progress(50, "Exporting clip 1 of 1 | Elapsed 00:01 | Remaining ~00:01")
        return [destination / "clip-b.mp4"]

    monkeypatch.setattr("clipfinder.exporting.export_clips", fake_export)

    window._export_selected_video()

    assert len(jobs) == 1
    paths = jobs[0][0](jobs[0][1]["on_progress"])
    assert paths == [destination / "clip-b.mp4"]
    assert exported == {"video_path": source, "clips": [clips[1]], "output_dir": destination}
    progress_dialog = window.findChild(QProgressDialog)
    assert progress_dialog is not None
    assert progress_dialog.value() == 50
    assert "Remaining" in progress_dialog.labelText()
    progress_dialog.close()


def test_play_clip_download_shows_progress_then_starts_playback(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    window.output_dir = tmp_path / "output"
    window._metadata = SourceMetadata(
        video_id="video-1", title="Test", duration=100,
        source_url="https://example.test/video", is_local=False,
    )
    clip = make_clip("clip-a", 10)
    window.player.set_clip(clip)
    window.player.set_source(None)
    jobs = []
    monkeypatch.setattr(
        window,
        "_launch_callable",
        lambda function, **callbacks: jobs.append((function, callbacks)),
    )
    playback = []
    monkeypatch.setattr(window.player, "toggle_play", lambda: playback.append("play"))
    video_path = tmp_path / "preview.mp4"
    video_path.touch()

    window._download_video_for_preview(autoplay=True)

    assert len(jobs) == 1
    progress_dialog = window.findChild(QProgressDialog)
    assert progress_dialog is not None
    assert progress_dialog.value() == 0
    jobs[0][1]["on_progress"](42, "Downloading video for preview… 42%")
    assert progress_dialog.value() == 42
    assert "42%" in progress_dialog.labelText()
    jobs[0][1]["on_success"](video_path)
    assert playback == ["play"]
    assert not window._preview_download_active
    assert not progress_dialog.isVisible()