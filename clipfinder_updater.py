"""Small standalone GUI updater for the portable Windows release."""

from __future__ import annotations

import argparse
import ctypes
import errno
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable
from tkinter import Tk, StringVar
from tkinter import ttk
from urllib.request import Request, urlopen


def update_files_from_zip(
    archive_path: Path,
    install_dir: Path,
    on_progress=None,
    on_status: Callable[[str], None] | None = None,
) -> int:
    """Apply only regular files listed in the archive, rejecting unsafe paths."""
    root = install_dir.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members: list[tuple[zipfile.ZipInfo, Path]] = []
        for item in archive.infolist():
            if item.is_dir():
                continue
            normalized = item.filename.replace("\\", "/")
            relative = PurePosixPath(normalized)
            if (
                not normalized
                or relative.is_absolute()
                or any(part in {"", ".", ".."} for part in relative.parts)
                or (relative.parts and ":" in relative.parts[0])
            ):
                raise ValueError(f"Unsafe path in update archive: {item.filename}")
            target = root.joinpath(*relative.parts).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Update path escapes the installation folder: {item.filename}")
            members.append((item, target))

        total_bytes = sum(item.file_size for item, _target in members)
        copied_bytes = 0
        for index, (item, target) in enumerate(members, start=1):
            if on_status:
                on_status(f"Installing file {index} of {len(members)}: {item.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
                    temporary_path = Path(staged.name)
                    with archive.open(item) as source:
                        file_bytes = 0
                        last_reported = time.monotonic()
                        while block := source.read(1024 * 1024):
                            staged.write(block)
                            file_bytes += len(block)
                            copied_bytes += len(block)
                            now = time.monotonic()
                            if on_status and now - last_reported >= 0.5:
                                on_status(
                                    f"Installing file {index} of {len(members)}: {item.filename} "
                                    f"({_format_bytes(file_bytes)} of {_format_bytes(item.file_size)}; "
                                    f"overall {_format_bytes(copied_bytes)} of {_format_bytes(total_bytes)})"
                                )
                                last_reported = now
                if on_status:
                    on_status(f"Replacing file {index} of {len(members)}: {item.filename}")
                os.replace(temporary_path, target)
            finally:
                if temporary_path is not None and temporary_path.exists():
                    temporary_path.unlink()
            if on_progress:
                on_progress(index, len(members), item.filename)
    return len(members)


def _format_bytes(byte_count: int) -> str:
    if byte_count >= 1024 * 1024:
        return f"{byte_count / (1024 * 1024):.1f} MiB"
    if byte_count >= 1024:
        return f"{byte_count / 1024:.1f} KiB"
    return f"{byte_count} B"


def _download_archive(url: str, destination: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError("Update downloads must use HTTPS")
    request = Request(url, headers={"User-Agent": "ClipFinderUpdater/1"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)
    if not zipfile.is_zipfile(destination):
        raise ValueError("The downloaded update is not a valid ZIP archive")


def _close_clipfinder_instances() -> None:
    if os.name != "nt":
        raise OSError("The Clip Finder updater is supported on Windows only")
    result = subprocess.run(
        ["taskkill", "/F", "/T", "/IM", "ClipFinder.exe"],
        check=False,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=30,
    )
    if result.returncode not in {0, 128} and "not found" not in result.stderr.lower():
        raise RuntimeError(result.stderr.strip() or "Could not close ClipFinder.exe")


def _is_windows_access_denied(error: PermissionError) -> bool:
    winerror = getattr(error, "winerror", None)
    return winerror == 5 or (winerror is None and error.errno == errno.EACCES)


def _start_elevated_update(
    install_dir: Path,
    archive_path: Path,
    download_url: str,
    version: str,
) -> bool:
    """Relaunch this updater with UAC so protected installation folders can be updated."""
    if os.name != "nt":
        return False
    executable = Path(sys.executable).resolve()
    parameters = []
    if not getattr(sys, "frozen", False):
        parameters.append(str(Path(__file__).resolve()))
    parameters.extend(
        [
            "--install-dir", str(install_dir),
            "--download-url", download_url,
            "--version", version,
            "--archive-path", str(archive_path),
        ]
    )
    try:
        shell_execute = ctypes.windll.shell32.ShellExecuteW
        shell_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
        ]
        shell_execute.restype = ctypes.c_void_p
        result = shell_execute(
            None,
            "runas",
            str(executable),
            subprocess.list2cmdline(parameters),
            str(executable.parent),
            1,
        )
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False
    return int(result or 0) > 32


class UpdaterWindow:
    def __init__(
        self,
        install_dir: Path,
        download_url: str,
        version: str,
        archive_path: Path | None = None,
    ) -> None:
        self.install_dir = install_dir
        self.download_url = download_url
        self.version = version
        self.messages: queue.Queue[tuple] = queue.Queue()
        self.archive_path = archive_path or Path(tempfile.gettempdir()) / f"clipfinder-update-{os.getpid()}.zip"
        self.root = Tk()
        self.root.title("Clip Finder Update")
        self.root.geometry("390x145")
        self.root.resizable(False, False)
        self.status = StringVar(value=f"Preparing Clip Finder {version} update…")
        frame = ttk.Frame(self.root, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, textvariable=self.status, wraplength=345).pack(anchor="w", pady=(0, 14))
        self.progress = ttk.Progressbar(frame, mode="indeterminate", length=345)
        self.progress.pack(fill="x")
        self.progress.start(12)
        self.root.after(100, self._poll_messages)
        if archive_path is None:
            threading.Thread(target=self._prepare_update, daemon=True).start()
        else:
            self.messages.put(("downloaded",))

    def run(self) -> None:
        self.root.mainloop()

    def _prepare_update(self) -> None:
        try:
            self.messages.put(("status", "Downloading update files…"))
            _download_archive(self.download_url, self.archive_path)
            self.messages.put(("downloaded",))
        except Exception as error:
            self.messages.put(("error", str(error)))

    def _poll_messages(self) -> None:
        try:
            while True:
                message = self.messages.get_nowait()
                if message[0] == "status":
                    self.status.set(message[1])
                elif message[0] == "downloaded":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=5, value=0)
                    self._countdown(5)
                elif message[0] == "apply":
                    current, total, filename = message[1:]
                    self.progress.configure(maximum=max(total, 1), value=current)
                    self.status.set(f"Installing {filename} ({current}/{total})…")
                elif message[0] == "status":
                    self.status.set(message[1])
                elif message[0] == "complete":
                    self.progress.stop()
                    self.progress.configure(value=self.progress["maximum"])
                    self.status.set(f"Clip Finder {self.version} is installed. You can reopen the app.")
                    self.root.after(3500, self.root.destroy)
                elif message[0] == "elevated":
                    self.root.destroy()
                elif message[0] == "error":
                    self.progress.stop()
                    self.status.set(f"Update failed: {message[1]}")
                    ttk.Button(self.root, text="Close", command=self.root.destroy).pack(pady=(0, 12))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_messages)

    def _countdown(self, seconds: int) -> None:
        if seconds:
            self.status.set(f"Closing all Clip Finder windows in {seconds} seconds…")
            self.progress.configure(value=5 - seconds)
            self.root.after(1000, lambda: self._countdown(seconds - 1))
            return
        self.status.set("Closing Clip Finder and installing files…")
        self.progress.stop()
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        threading.Thread(target=self._install_update, daemon=True).start()

    def _install_update(self) -> None:
        try:
            self.messages.put(("status", "Closing Clip Finder processes…"))
            _close_clipfinder_instances()
            self.messages.put(("status", "Opening update archive…"))

            def report(current: int, total: int, filename: str) -> None:
                self.messages.put(("apply", current, total, filename))

            def report_status(message: str) -> None:
                self.messages.put(("status", message))

            update_files_from_zip(
                self.archive_path,
                self.install_dir,
                report,
                on_status=report_status,
            )
            self.archive_path.unlink(missing_ok=True)
            self.messages.put(("complete",))
        except PermissionError as error:
            if _is_windows_access_denied(error):
                self.messages.put(("status", "Requesting administrator permission…"))
                if _start_elevated_update(
                    self.install_dir,
                    self.archive_path,
                    self.download_url,
                    self.version,
                ):
                    self.messages.put(("elevated",))
                else:
                    self.messages.put(
                        (
                            "error",
                            "Windows denied access to the installation folder. The updater could not "
                            f"restart with administrator permission. Move Clip Finder to a writable "
                            f"folder or run the updater as administrator.\n\n{error}",
                        )
                    )
            else:
                self.messages.put(("error", str(error)))
        except Exception as error:
            self.messages.put(("error", str(error)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install a Clip Finder update")
    parser.add_argument("--install-dir", required=True, type=Path)
    parser.add_argument("--download-url", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--archive-path", type=Path)
    arguments = parser.parse_args(argv)
    if not arguments.install_dir.is_dir():
        parser.error("--install-dir must be an existing directory")
    if not arguments.download_url.startswith("https://"):
        parser.error("--download-url must use HTTPS")
    if arguments.archive_path is not None and not zipfile.is_zipfile(arguments.archive_path):
        parser.error("--archive-path must point to a valid update ZIP")
    UpdaterWindow(
        arguments.install_dir.resolve(),
        arguments.download_url,
        arguments.version,
        arguments.archive_path,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())