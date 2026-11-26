"""Fetch and compare Clip Finder release metadata."""

from __future__ import annotations

import json
import shutil
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from clipfinder import __version__

LATEST_VERSION_URL = (
    "https://s3.g.megas4.com/qoybymcwxuntnn3vooeiv5rvbye62bxeohq3m/ai-virals/latestversion.json"
)
UPDATER_EXECUTABLE_URL = (
    "https://s3.g.megas4.com/qoybymcwxuntnn3vooeiv5rvbye62bxeohq3m/ai-virals/ClipFinderUpdater.exe"
)
VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")


@dataclass(frozen=True)
class UpdateInfo:
    """Latest published version and whether it supersedes this installation."""

    version: str
    download_url: str
    release_url: str
    update_available: bool


def check_for_updates(timeout: float = 8.0) -> UpdateInfo:
    """Fetch release metadata and compare its version to the installed version."""
    request = Request(LATEST_VERSION_URL, headers={"User-Agent": f"ClipFinder/{__version__}"})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not retrieve update information: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Update metadata must be a JSON object")
    latest_version = payload.get("version")
    if not isinstance(latest_version, str) or not VERSION_PATTERN.fullmatch(latest_version):
        raise ValueError("Update metadata contains an invalid version")
    link_template = payload.get("link") or payload.get("release")
    release_template = payload.get("release") or link_template
    if not isinstance(link_template, str) or not isinstance(release_template, str):
        raise ValueError("Update metadata must include a download link")
    download_url = link_template.replace("[VERSION]", latest_version)
    release_url = release_template.replace("[VERSION]", latest_version)
    if not _is_https_url(download_url) or not _is_https_url(release_url):
        raise ValueError("Update metadata links must use HTTPS")
    return UpdateInfo(
        version=latest_version,
        download_url=download_url,
        release_url=release_url,
        update_available=_version_key(latest_version) > _version_key(__version__),
    )


def updater_download_url(download_url: str) -> str:
    """Locate the stable updater executable beside a release ZIP."""
    parsed = urlsplit(download_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Update metadata links must use HTTPS")
    updater_path = str(Path(parsed.path).parent / "ClipFinderUpdater.exe").replace("\\", "/")
    return urlunsplit((parsed.scheme, parsed.netloc, updater_path, "", ""))


def download_updater_executable(updater_url: str) -> Path:
    """Download the standalone updater into a unique temporary directory."""
    if not _is_https_url(updater_url):
        raise ValueError("Updater downloads must use HTTPS")
    directory = Path(tempfile.mkdtemp(prefix="clipfinder-updater-"))
    executable = directory / "ClipFinderUpdater.exe"
    request = Request(updater_url, headers={"User-Agent": f"ClipFinder/{__version__}"})
    try:
        with urlopen(request, timeout=60) as response, executable.open("wb") as output:
            shutil.copyfileobj(response, output)
        with executable.open("rb") as downloaded:
            if downloaded.read(2) != b"MZ":
                raise ValueError("The downloaded updater is not a Windows executable")
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return executable


def start_detached_updater(
    executable: Path,
    install_dir: Path,
    download_url: str,
    version: str,
) -> subprocess.Popen:
    """Start the updater independently without inheriting or showing a console."""
    windows_creation_flags = (
        getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    )
    return subprocess.Popen(
        [
            str(executable),
            "--install-dir", str(install_dir),
            "--download-url", download_url,
            "--version", version,
        ],
        cwd=str(executable.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=windows_creation_flags,
    )


def _is_https_url(url: str) -> bool:
    return url.startswith("https://") and len(url) > len("https://")


def _version_key(version: str) -> tuple[tuple[int, int, int], int, tuple[object, ...]]:
    """Return a sortable SemVer key, treating a stable version as newer than a prerelease."""
    match = VERSION_PATTERN.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid semantic version: {version}")
    major, minor, patch, prerelease = match.groups()
    if prerelease is None:
        return (int(major), int(minor), int(patch)), 1, ()
    identifiers: list[object] = []
    for identifier in prerelease.split("."):
        identifiers.append((0, int(identifier)) if identifier.isdigit() else (1, identifier.lower()))
    return (int(major), int(minor), int(patch)), 0, tuple(identifiers)