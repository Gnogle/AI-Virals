from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipfinder.exporting import export_clips
from clipfinder.models import Clip


def make_clip() -> Clip:
    return Clip(
        id="clip-1", video_id="video-1", start_seconds=12.25, end_seconds=42.5,
        start_hms="00:00:12", end_hms="00:00:42", duration=30.25, score=85,
        title="Highlight", hook="Opening", reason="Payoff", transcript_excerpt="Transcript",
    )


@pytest.mark.parametrize("fast", [False, True])
def test_export_clips_builds_ffmpeg_argument_list(tmp_path: Path, monkeypatch, fast: bool) -> None:
    video = tmp_path / "source with spaces.mp4"
    video.touch()
    executable = tmp_path / "ffmpeg.exe"
    process = Mock()
    process.stdout = StringIO("out_time_us=10000000\nprogress=continue\nout_time_us=30000000\nprogress=end\n")
    process.stderr = StringIO("")
    process.wait.return_value = 0
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)
    popen = Mock(return_value=process)
    monkeypatch.setattr("clipfinder.exporting.subprocess.Popen", popen)

    files = export_clips(video, [make_clip()], tmp_path / "exports", fast=fast, ffmpeg=executable)

    arguments = popen.call_args.args[0]
    assert arguments[:7] == [str(executable), "-y", "-ss", "12.250", "-to", "42.500", "-i"]
    assert str(video) in arguments
    assert files == [tmp_path / "exports" / "clip-1.mp4"]
    assert arguments[arguments.index("-progress"):arguments.index("-progress") + 2] == ["-progress", "pipe:1"]
    assert popen.call_args.kwargs["stdout"] is not None
    if fast:
        assert arguments[arguments.index("-c"):arguments.index("-c") + 2] == ["-c", "copy"]
    else:
        assert arguments[arguments.index("-c:v") + 1] == "libx264"
        assert arguments[arguments.index("-c:a") + 1] == "aac"


def test_export_clips_reports_ffmpeg_progress(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    process = Mock()
    process.stdout = StringIO("out_time_us=15000000\nprogress=continue\n")
    process.stderr = StringIO("")
    process.wait.return_value = 0
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("clipfinder.exporting.subprocess.Popen", Mock(return_value=process))
    updates = []

    export_clips(video, [make_clip()], tmp_path / "exports", ffmpeg=tmp_path / "ffmpeg.exe", on_progress=lambda *args: updates.append(args))

    assert updates[0] == (0, "Starting clip 1 of 1: Highlight")
    assert updates[1][0] == 50
    assert "Exporting clip 1 of 1: Highlight" in updates[1][1]
    assert "Remaining ~" in updates[1][1]
    assert updates[-1] == (100, "Finished clip 1 of 1")


def test_export_clips_rejects_missing_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video file for export"):
        export_clips(tmp_path / "missing.mp4", [make_clip()], tmp_path / "exports")