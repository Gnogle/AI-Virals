from pathlib import Path
from io import StringIO
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from clipfinder.audio import find_executable, require_ffmpeg
from clipfinder.downloader import YtDlp, ytdlp_asset_name


@pytest.mark.parametrize(
    ("system", "expected"),
    [("Windows", "yt-dlp.exe"), ("Darwin", "yt-dlp_macos"), ("Linux", "yt-dlp")],
)
def test_ytdlp_asset_name(system: str, expected: str) -> None:
    assert ytdlp_asset_name(system) == expected


def test_ytdlp_updates_when_release_differs(tmp_path: Path) -> None:
    client = Mock()
    release_response = Mock()
    release_response.json.return_value = {
        "tag_name": "2026.09.30",
        "assets": [{"name": "yt-dlp.exe", "browser_download_url": "https://example.test/yt-dlp.exe"}],
    }
    binary_response = Mock(content=b"binary")
    client.get.side_effect = [release_response, binary_response]
    installer = YtDlp(tmp_path, client)

    with patch("clipfinder.downloader.platform.system", return_value="Windows"):
        result = installer.ensure_installed()

    assert result.read_bytes() == b"binary"
    assert client.get.call_count == 2


def test_ytdlp_metadata_parses_dump_json(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path, Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    process_result = SimpleNamespace(
        stdout='{"id":"abc","title":"Interview","duration":123.5,"uploader":"Channel",'
        '"webpage_url":"https://youtu.be/abc","thumbnail":"https://img.test/abc.jpg",'
        '"extractor_key":"Youtube","heatmap":[{"start_time":0,"end_time":2,"value":1}],'
        '"subtitles":{"live_chat":[{}],"en":[{}]},"automatic_captions":{"es":[{}]}}'
    )

    with patch("clipfinder.downloader.subprocess.run", return_value=process_result) as run:
        metadata = installer.metadata("https://youtu.be/abc")

    assert metadata.video_id == "abc"
    assert metadata.title == "Interview"
    assert metadata.duration == 123.5
    assert metadata.uploader == "Channel"
    assert metadata.thumbnail_url == "https://img.test/abc.jpg"
    assert metadata.extractor_key == "Youtube"
    assert metadata.heatmap == [{"start_time": 0, "end_time": 2, "value": 1}]
    assert metadata.subtitle_languages == ["en", "es", "live_chat"]
    assert "heatmap" not in metadata.model_dump()
    assert "subtitle_languages" not in metadata.model_dump_json()
    assert run.call_args.args[0][-1] == "https://youtu.be/abc"


def test_ytdlp_download_audio_invokes_audio_only_and_checks_output(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    output_dir = tmp_path / "media with spaces"

    def fake_run(arguments: list[str], **_kwargs: object) -> None:
        assert "-x" in arguments
        assert arguments[arguments.index("--audio-format") + 1] == "mp3"
        (output_dir / "video-1.mp3").touch()

    with patch("clipfinder.downloader.subprocess.run", side_effect=fake_run) as run:
        result = installer.download_audio("https://example.test/video", "video-1", output_dir)

    assert result == output_dir / "video-1.mp3"
    assert run.call_args.kwargs["check"] is True


def test_ytdlp_download_live_chat_skips_media_download(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    destination_dir = tmp_path / "chat"

    def fake_run(arguments: list[str], **_kwargs: object) -> None:
        output_template = Path(arguments[arguments.index("-o") + 1])
        (output_template.parent / "video.live_chat.json").write_text("{}", encoding="utf-8")

    with patch("clipfinder.downloader.subprocess.run", side_effect=fake_run) as run:
        result = installer.download_live_chat("https://youtu.be/video", destination_dir)

    arguments = run.call_args.args[0]
    assert result.name == "video.live_chat.json"
    assert "--skip-download" in arguments
    assert "--write-subs" in arguments
    assert arguments[arguments.index("--sub-langs") + 1] == "live_chat"
    assert "-x" not in arguments


def test_ytdlp_download_audio_hides_console_for_windowed_windows_gui(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    output_dir = tmp_path / "media"

    def fake_run(arguments: list[str], **_kwargs: object) -> None:
        (output_dir / "video-1.mp3").touch()

    with (
        patch("clipfinder.subprocess_utils.os.name", "nt"),
        patch("clipfinder.subprocess_utils.sys.stderr", None),
        patch("clipfinder.downloader.subprocess.run", side_effect=fake_run) as run,
    ):
        installer.download_audio("https://example.test/video", "video-1", output_dir)

    assert run.call_args.kwargs["creationflags"] == 0x08000000


def test_ytdlp_download_audio_errors_when_output_is_missing(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)

    with patch("clipfinder.downloader.subprocess.run"):
        with pytest.raises(RuntimeError, match="audio output was not found"):
            installer.download_audio("https://example.test/video", "video-1", tmp_path / "output")


def test_ytdlp_download_video_applies_max_height_selector(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    output_dir = tmp_path / "video-output"

    class FakeProcess:
        stdout = StringIO(
            "CLIPFINDER_PROGRESS: 25.0%|1.0MiB/s|00:10\n"
            "CLIPFINDER_PROGRESS:100.0%|2.0MiB/s|NA\n"
        )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def wait() -> int:
            return 0

    def fake_popen(arguments: list[str], **_kwargs: object) -> FakeProcess:
        assert arguments[arguments.index("-f") + 1] == "bv*[height<=480]+ba/b[height<=480]"
        (output_dir / "video-1.mp4").touch()
        return FakeProcess()

    with patch("clipfinder.downloader.subprocess.Popen", side_effect=fake_popen):
        result = installer.download_video(
            "https://example.test/video", "video-1", output_dir, max_height=480
        )

    assert result == output_dir / "video-1.mp4"


def test_ytdlp_download_video_reports_progress(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    installer.ensure_installed = Mock(return_value=installer.executable)
    output_dir = tmp_path / "video-output"
    updates = []

    class FakeProcess:
        stdout = StringIO("CLIPFINDER_PROGRESS: 37.5%|4.2MiB/s|00:08\n")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def wait() -> int:
            return 0

    def fake_popen(_arguments, **kwargs):
        (output_dir / "video-2.mp4").touch()
        assert kwargs["stdout"] == subprocess.PIPE
        return FakeProcess()

    with patch("clipfinder.downloader.subprocess.Popen", side_effect=fake_popen):
        installer.download_video(
            "https://example.test/video", "video-2", output_dir,
            on_progress=lambda percent, message: updates.append((percent, message)),
        )

    assert updates == [(38, "Downloading video for preview… 38% | 4.2MiB/s | ETA 00:08")]


def test_ytdlp_reuses_existing_video_for_capped_download(tmp_path: Path) -> None:
    installer = YtDlp(tmp_path / "bin", Mock())
    output_dir = tmp_path / "video-output"
    output_dir.mkdir()
    existing = output_dir / "video-1.webm"
    existing.touch()

    with patch("clipfinder.downloader.subprocess.run") as run:
        result = installer.download_video(
            "https://example.test/video", "video-1", output_dir, max_height=480
        )

    assert result == existing
    run.assert_not_called()


def test_find_executable_checks_app_bin(tmp_path: Path) -> None:
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")

    with patch("clipfinder.audio.shutil.which", return_value=None), patch("clipfinder.audio.os.name", "nt"):
        assert find_executable("ffmpeg", tmp_path) == ffmpeg


def test_find_executable_prefers_app_bin_over_system_path(tmp_path: Path) -> None:
    bundled = tmp_path / "ffmpeg.exe"
    bundled.touch()

    with patch("clipfinder.audio.shutil.which", return_value="C:/system/ffmpeg.exe"), patch(
        "clipfinder.audio.os.name", "nt"
    ):
        assert find_executable("ffmpeg", tmp_path) == bundled


def test_find_executable_falls_back_to_system_path(tmp_path: Path) -> None:
    with patch("clipfinder.audio.shutil.which", return_value="/usr/bin/ffmpeg"):
        assert find_executable("ffmpeg", tmp_path) == Path("/usr/bin/ffmpeg")


def test_missing_ffmpeg_has_install_guidance(tmp_path: Path) -> None:
    with patch("clipfinder.audio.shutil.which", return_value=None), patch("clipfinder.audio.os.name", "nt"):
        with pytest.raises(FileNotFoundError, match="Windows static build"):
            require_ffmpeg(tmp_path)