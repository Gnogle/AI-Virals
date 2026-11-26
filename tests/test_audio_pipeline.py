from pathlib import Path
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock

import pytest

from clipfinder import audio


def test_extract_audio_uses_mono_16khz_and_handles_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "ffmpeg.exe"
    source = tmp_path / "media folder" / "source file.mp4"
    destination = tmp_path / "nested output" / "audio.mp3"
    source.parent.mkdir()
    source.touch()
    calls: list[list[str]] = []
    monkeypatch.setattr(audio, "require_ffmpeg", lambda _bin_dir=None: executable)
    monkeypatch.setattr(audio.subprocess, "run", lambda args, **kwargs: calls.append(args))

    result = audio.extract_audio(source, destination)

    assert result == destination
    assert calls[0] == [
        str(executable), "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(destination)
    ]
    assert destination.parent.is_dir()


def test_extract_thumbnail_caches_a_video_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "ffmpeg.exe"
    source = tmp_path / "video.mp4"
    destination = tmp_path / "output" / "thumbnail.jpg"
    source.write_bytes(b"video")
    monkeypatch.setattr(audio, "validate_video_file", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(audio, "require_ffmpeg", lambda _bin_dir=None: executable)

    def fake_run(arguments, **_kwargs):
        assert arguments[arguments.index("-frames:v") + 1] == "1"
        Path(arguments[-1]).write_bytes(b"jpeg")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(audio.subprocess, "run", fake_run)

    assert audio.extract_thumbnail(source, destination) == destination
    assert destination.read_bytes() == b"jpeg"


def test_split_audio_calculates_overlapping_offsets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "ffmpeg"
    source = tmp_path / "source.mp3"
    source.touch()
    calls: list[list[str]] = []
    monkeypatch.setattr(audio, "require_ffmpeg", lambda _bin_dir=None: executable)
    monkeypatch.setattr(audio, "probe_duration", lambda _source, _bin_dir=None: 1250)
    monkeypatch.setattr(audio.subprocess, "run", lambda args, **kwargs: calls.append(args))

    chunks = audio.split_audio(source, tmp_path / "chunks", chunk_seconds=600, overlap_seconds=100)

    assert [offset for _, offset in chunks] == [0, 500, 1000]
    assert [call[call.index("-ss") + 1] for call in calls] == ["0.000", "500.000", "1000.000"]
    assert [call[call.index("-t") + 1] for call in calls] == ["600.000", "600.000", "250.000"]
    assert all(path.exists() is False for path, _ in chunks)


@pytest.mark.parametrize(
    ("chunk_seconds", "overlap_seconds"),
    [(0, 0), (10, -1), (10, 10), (10, 11)],
)
def test_split_audio_rejects_invalid_chunk_settings(
    tmp_path: Path, chunk_seconds: int, overlap_seconds: int
) -> None:
    with pytest.raises(ValueError, match="chunk_seconds"):
        audio.split_audio(tmp_path / "audio.mp3", tmp_path / "chunks", chunk_seconds, overlap_seconds)


def test_probe_duration_parses_ffprobe_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"media")
    monkeypatch.setattr(audio, "require_ffprobe", lambda _bin_dir=None: Path("ffprobe"))
    monkeypatch.setattr(audio.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="123.45\n"))

    assert audio.probe_duration(source) == 123.45


def test_probe_duration_rejects_non_numeric_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"media")
    monkeypatch.setattr(audio, "require_ffprobe", lambda _bin_dir=None: Path("ffprobe"))
    monkeypatch.setattr(audio.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="unknown"))

    with pytest.raises(RuntimeError, match="Could not determine media duration"):
        audio.probe_duration(source)


def test_probe_duration_rejects_empty_media_before_ffprobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "empty.mp4"
    source.touch()
    ffprobe = Mock()
    monkeypatch.setattr(audio, "require_ffprobe", ffprobe)

    with pytest.raises(RuntimeError, match="Media file is empty or unreadable"):
        audio.probe_duration(source)

    ffprobe.assert_not_called()


def test_video_validation_uses_bounded_ffprobe_and_rejects_missing_stream(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"not a video")
    monkeypatch.setattr(audio, "require_ffprobe", lambda _bin_dir=None: Path("ffprobe"))
    run = Mock(return_value=SimpleNamespace(returncode=1, stdout="", stderr="invalid data"))
    monkeypatch.setattr(audio.subprocess, "run", run)

    with pytest.raises(RuntimeError, match="Video file is empty or unreadable"):
        audio.validate_video_file(source, timeout_sec=2)

    assert run.call_args.kwargs["timeout"] == 2


def test_split_audio_checks_cancellation_between_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cancel_event = Event()
    calls = 0
    monkeypatch.setattr(audio, "require_ffmpeg", lambda _bin_dir=None: Path("ffmpeg"))
    monkeypatch.setattr(audio, "probe_duration", lambda _source, _bin_dir=None: 1000)

    def run_chunk(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        cancel_event.set()

    monkeypatch.setattr(audio.subprocess, "run", run_chunk)

    with pytest.raises(RuntimeError, match="Analysis cancelled"):
        audio.split_audio(
            tmp_path / "audio.mp3", tmp_path / "chunks", chunk_seconds=600,
            overlap_seconds=60, cancel_event=cancel_event,
        )

    assert calls == 1


def test_split_audio_reuses_existing_chunk_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output_dir = tmp_path / "chunks"
    output_dir.mkdir()
    cached = output_dir / "chunk-0000.mp3"
    cached.touch()
    run = Mock()
    monkeypatch.setattr(audio, "require_ffmpeg", lambda _bin_dir=None: Path("ffmpeg"))
    monkeypatch.setattr(audio, "probe_duration", lambda _source, _bin_dir=None: 600)
    monkeypatch.setattr(audio.subprocess, "run", run)

    chunks = audio.split_audio(tmp_path / "audio.mp3", output_dir, chunk_seconds=600, overlap_seconds=30)

    assert chunks == [(cached, 0.0)]
    run.assert_not_called()