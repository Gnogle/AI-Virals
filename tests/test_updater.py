import errno
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import clipfinder_updater
from clipfinder_updater import update_files_from_zip


def test_update_files_from_zip_preserves_unlisted_files(tmp_path) -> None:
    install_dir = tmp_path / "ClipFinder"
    install_dir.mkdir()
    (install_dir / "config.yaml").write_text("keep: this\n", encoding="utf-8")
    (install_dir / "ClipFinder.exe").write_text("old executable", encoding="utf-8")
    archive_path = tmp_path / "release.zip"
    statuses = []
    progress = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("ClipFinder.exe", "new executable")
        archive.writestr("_internal/new.dll", "new file")

    written = update_files_from_zip(
        archive_path,
        install_dir,
        lambda *item: progress.append(item),
        on_status=statuses.append,
    )

    assert written == 2
    assert (install_dir / "ClipFinder.exe").read_text(encoding="utf-8") == "new executable"
    assert (install_dir / "_internal/new.dll").read_text(encoding="utf-8") == "new file"
    assert (install_dir / "config.yaml").read_text(encoding="utf-8") == "keep: this\n"
    assert statuses == [
        "Installing file 1 of 2: ClipFinder.exe",
        "Replacing file 1 of 2: ClipFinder.exe",
        "Installing file 2 of 2: _internal/new.dll",
        "Replacing file 2 of 2: _internal/new.dll",
    ]
    assert len(progress) == 2


def test_close_clipfinder_instances_has_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(return_value=Mock(returncode=0, stderr=""))
    monkeypatch.setattr(clipfinder_updater.os, "name", "nt")
    monkeypatch.setattr(clipfinder_updater.subprocess, "run", run)

    clipfinder_updater._close_clipfinder_instances()

    assert run.call_args.kwargs["timeout"] == 30


def test_access_denied_detection_does_not_treat_locked_files_as_permissions() -> None:
    denied = PermissionError(errno.EACCES, "Access denied")
    denied.winerror = 5
    sharing_violation = PermissionError(errno.EACCES, "File is in use")
    sharing_violation.winerror = 32

    assert clipfinder_updater._is_windows_access_denied(denied)
    assert not clipfinder_updater._is_windows_access_denied(sharing_violation)


def test_start_elevated_update_passes_cached_archive_to_runas(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    executable = tmp_path / "ClipFinderUpdater.exe"
    archive_path = tmp_path / "update.zip"
    shell_execute = Mock(return_value=33)
    monkeypatch.setattr(clipfinder_updater.os, "name", "nt")
    monkeypatch.setattr(clipfinder_updater.sys, "executable", str(executable))
    monkeypatch.setattr(clipfinder_updater.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        clipfinder_updater.ctypes,
        "windll",
        SimpleNamespace(shell32=SimpleNamespace(ShellExecuteW=shell_execute)),
        raising=False,
    )

    assert clipfinder_updater._start_elevated_update(
        tmp_path,
        archive_path,
        "https://example.com/release.zip",
        "1.2.3",
    )

    arguments = shell_execute.call_args.args
    assert arguments[1] == "runas"
    assert arguments[2] == str(executable.resolve())
    assert "--archive-path" in arguments[3]
    assert str(archive_path) in arguments[3]


def test_install_update_retries_access_denied_with_elevation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    window = clipfinder_updater.UpdaterWindow.__new__(clipfinder_updater.UpdaterWindow)
    window.install_dir = tmp_path
    window.archive_path = tmp_path / "update.zip"
    window.download_url = "https://example.com/release.zip"
    window.version = "1.2.3"
    window.messages = clipfinder_updater.queue.Queue()
    elevated = Mock(return_value=True)
    monkeypatch.setattr(clipfinder_updater, "_close_clipfinder_instances", lambda: None)

    def deny_install(*_args, **_kwargs) -> None:
        raise PermissionError(errno.EACCES, "Access denied")

    monkeypatch.setattr(clipfinder_updater, "update_files_from_zip", deny_install)
    monkeypatch.setattr(clipfinder_updater, "_start_elevated_update", elevated)

    window._install_update()

    elevated.assert_called_once_with(
        tmp_path,
        window.archive_path,
        window.download_url,
        window.version,
    )
    assert window.messages.queue[-1] == ("elevated",)


@pytest.mark.parametrize("member_name", ["../outside.txt", "C:/outside.txt", "/outside.txt"])
def test_update_files_from_zip_rejects_paths_outside_install_dir(tmp_path, member_name) -> None:
    install_dir = tmp_path / "ClipFinder"
    install_dir.mkdir()
    archive_path = tmp_path / "release.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member_name, "unsafe")

    with pytest.raises(ValueError, match="Unsafe path"):
        update_files_from_zip(archive_path, install_dir)

    assert not (tmp_path / "outside.txt").exists()