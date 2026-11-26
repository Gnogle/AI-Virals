from __future__ import annotations

import io
import zipfile
from pathlib import Path
import pytest

from clipfinder import ffmpeg_installer
from clipfinder.gui.widgets.settings_dialog import SettingsDialog


def _archive_bytes(entries: dict[str, bytes]) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as package:
        for name, content in entries.items():
            package.writestr(name, content)
    return archive.getvalue()


def test_install_ffmpeg_extracts_only_required_bin_tools(tmp_path: Path, monkeypatch) -> None:
    archive_data = _archive_bytes({
        "ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe": b"MZffmpeg",
        "ffmpeg-master-latest-win64-gpl/bin/ffplay.exe": b"MZffplay",
        "ffmpeg-master-latest-win64-gpl/bin/ffprobe.exe": b"MZffprobe",
        "ffmpeg-master-latest-win64-gpl/bin/avcodec-test.dll": b"MZlibrary",
        "ffmpeg-master-latest-win64-gpl/doc/readme.txt": b"ignored",
    })
    requested = {}

    def fake_urlopen(request, timeout):
        requested["url"] = request.full_url
        requested["timeout"] = timeout
        return io.BytesIO(archive_data)

    monkeypatch.setattr(ffmpeg_installer.os, "name", "nt")
    monkeypatch.setattr(ffmpeg_installer, "urlopen", fake_urlopen)
    target = tmp_path / "app" / "bin"

    installed = ffmpeg_installer.install_ffmpeg(target)

    assert {path.name for path in installed} == {
        *ffmpeg_installer.FFMPEG_EXECUTABLES,
        "avcodec-test.dll",
    }
    assert (target / "ffmpeg.exe").read_bytes() == b"MZffmpeg"
    assert (target / "ffplay.exe").read_bytes() == b"MZffplay"
    assert (target / "ffprobe.exe").read_bytes() == b"MZffprobe"
    assert (target / "avcodec-test.dll").read_bytes() == b"MZlibrary"
    assert sorted(path.name for path in target.iterdir()) == sorted({
        *ffmpeg_installer.FFMPEG_EXECUTABLES,
        "avcodec-test.dll",
    })
    assert requested == {"url": ffmpeg_installer.FFMPEG_ARCHIVE_URL, "timeout": 120}


def test_install_ffmpeg_rejects_archive_missing_a_required_tool(tmp_path: Path, monkeypatch) -> None:
    archive_data = _archive_bytes({"bundle/bin/ffmpeg.exe": b"MZffmpeg"})
    monkeypatch.setattr(ffmpeg_installer.os, "name", "nt")
    monkeypatch.setattr(ffmpeg_installer, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive_data))

    with pytest.raises(ValueError, match="missing required executables"):
        ffmpeg_installer.install_ffmpeg(tmp_path / "bin")


def test_install_ffmpeg_rejects_non_windows_builds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg_installer.os, "name", "posix")

    with pytest.raises(OSError, match="Windows build"):
        ffmpeg_installer.install_ffmpeg(tmp_path / "bin")


def test_settings_ffmpeg_button_runs_install_in_worker(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.gui.widgets.settings_dialog.load_config", lambda _path: {})
    dialog = SettingsDialog(output_dir=tmp_path / "output")
    jobs = []
    monkeypatch.setattr(
        dialog,
        "_run_auxiliary",
        lambda function, success, failure: jobs.append((function, success, failure)),
    )

    dialog.update_ffmpeg_button.click()

    assert len(jobs) == 1
    assert not dialog.update_ffmpeg_button.isEnabled()
    jobs[0][1]([tmp_path / "ffmpeg.exe"])
    assert dialog.update_ffmpeg_button.isEnabled()
    assert dialog.ffmpeg_status.text() == "ffmpeg, ffplay, ffprobe installed"
    dialog.close()