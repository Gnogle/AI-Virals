"""Install the Windows FFmpeg binaries used by Clip Finder."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from clipfinder.paths import application_bin_dir

FFMPEG_ARCHIVE_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-master-latest-win64-gpl.zip"
)
FFMPEG_EXECUTABLES = ("ffmpeg.exe", "ffplay.exe", "ffprobe.exe")


def install_ffmpeg(bin_dir: Path | None = None) -> list[Path]:
    """Download the latest Windows FFmpeg archive and install its bin executables."""
    if os.name != "nt":
        raise OSError("The supplied FFmpeg package is a Windows build and can only be installed on Windows.")

    target_dir = bin_dir or application_bin_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    request = Request(FFMPEG_ARCHIVE_URL, headers={"User-Agent": "ClipFinder"})

    with tempfile.TemporaryDirectory(prefix="clipfinder-ffmpeg-") as temporary_directory:
        temporary_root = Path(temporary_directory)
        archive_path = temporary_root / "ffmpeg.zip"
        with urlopen(request, timeout=120) as response, archive_path.open("wb") as archive_file:
            shutil.copyfileobj(response, archive_file)

        with zipfile.ZipFile(archive_path) as archive:
            selected_members: dict[str, zipfile.ZipInfo] = {}
            for member in archive.infolist():
                if member.is_dir():
                    continue
                parts = PurePosixPath(member.filename.replace("\\", "/")).parts
                if len(parts) >= 2 and parts[-2] == "bin":
                    selected_members[parts[-1]] = member

            missing = set(FFMPEG_EXECUTABLES) - selected_members.keys()
            if missing:
                raise ValueError(f"FFmpeg archive is missing required executables: {', '.join(sorted(missing))}")

            staged_dir = temporary_root / "bin"
            staged_dir.mkdir()
            for name, member in selected_members.items():
                with archive.open(member) as source:
                    staged_file = staged_dir / name
                    with staged_file.open("wb") as destination:
                        shutil.copyfileobj(source, destination)
            for name in FFMPEG_EXECUTABLES:
                with (staged_dir / name).open("rb") as executable:
                    if executable.read(2) != b"MZ":
                        raise ValueError(f"FFmpeg archive contains an invalid Windows executable: {name}")

        installed: list[Path] = []
        for name in selected_members:
            destination = target_dir / name
            if destination.exists():
                destination.unlink()
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staged_dir / name, destination)
            installed.append(destination)
    return installed