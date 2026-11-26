import io
import json
from pathlib import Path

import pytest

from clipfinder import __version__
from clipfinder import updates


def mock_metadata(monkeypatch, payload: object) -> None:
    body = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(updates, "urlopen", lambda *_args, **_kwargs: io.BytesIO(body))


def test_check_for_updates_expands_release_version(monkeypatch) -> None:
    monkeypatch.setattr(updates, "__version__", "0.1.0")
    mock_metadata(monkeypatch, {
        "version": "0.2.0",
        "link": "https://downloads.example/ClipFinder-v[VERSION].zip",
        "release": "https://downloads.example/ClipFinder-v[VERSION].zip",
    })

    result = updates.check_for_updates()

    assert result.update_available is True
    assert result.download_url == "https://downloads.example/ClipFinder-v0.2.0.zip"
    assert result.release_url == result.download_url


def test_check_for_updates_recognizes_current_version(monkeypatch) -> None:
    mock_metadata(monkeypatch, {
        "version": __version__,
        "link": "https://downloads.example/current.zip",
    })

    assert updates.check_for_updates().update_available is False


def test_updater_download_url_is_next_to_release_zip() -> None:
    assert updates.updater_download_url(
        "https://downloads.example/builds/ClipFinder-v0.2.0-windows-x64.zip",
    ) == "https://downloads.example/builds/ClipFinderUpdater.exe"


def test_updater_executable_url_is_configured_release_asset() -> None:
    assert updates.UPDATER_EXECUTABLE_URL == (
        "https://s3.g.megas4.com/qoybymcwxuntnn3vooeiv5rvbye62bxeohq3m/ai-virals/ClipFinderUpdater.exe"
    )


def test_download_updater_executable_fetches_configured_asset(tmp_path: Path, monkeypatch) -> None:
    captured = {}
    destination = tmp_path / "download"
    destination.mkdir()
    monkeypatch.setattr(updates.tempfile, "mkdtemp", lambda **_kwargs: str(destination))

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return io.BytesIO(b"MZupdater")

    monkeypatch.setattr(updates, "urlopen", fake_urlopen)

    executable = updates.download_updater_executable(updates.UPDATER_EXECUTABLE_URL)

    assert executable == destination / "ClipFinderUpdater.exe"
    assert executable.read_bytes() == b"MZupdater"
    assert captured == {"url": updates.UPDATER_EXECUTABLE_URL, "timeout": 60}


def test_start_detached_updater_has_no_console_or_parent_streams(tmp_path, monkeypatch) -> None:
    process = object()
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return process

    monkeypatch.setattr(updates.subprocess, "Popen", fake_popen)
    executable = tmp_path / "temp" / "ClipFinderUpdater.exe"
    install_dir = tmp_path / "ClipFinder"
    release_url = "https://downloads.example/ClipFinder-v0.2.0-windows-x64.zip"

    result = updates.start_detached_updater(executable, install_dir, release_url, "0.2.0")

    assert result is process
    assert captured["command"] == [
        str(executable), "--install-dir", str(install_dir),
        "--download-url", release_url, "--version", "0.2.0",
    ]
    assert captured["cwd"] == str(executable.parent)
    assert captured["creationflags"] & 0x00000008
    assert captured["creationflags"] & 0x00000200
    assert captured["creationflags"] & 0x08000000
    assert captured["stdin"] == updates.subprocess.DEVNULL
    assert captured["stdout"] == updates.subprocess.DEVNULL
    assert captured["stderr"] == updates.subprocess.DEVNULL
    assert captured["close_fds"] is True


@pytest.mark.parametrize("payload", [
    [],
    {"version": "not-a-version", "link": "https://downloads.example/app.zip"},
    {"version": "0.2.0", "link": "http://downloads.example/app.zip"},
])
def test_check_for_updates_rejects_invalid_metadata(monkeypatch, payload: object) -> None:
    mock_metadata(monkeypatch, payload)

    with pytest.raises(ValueError):
        updates.check_for_updates()