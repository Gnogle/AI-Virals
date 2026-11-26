"""Manage the yt-dlp executable and retrieve remote media."""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from clipfinder.models import SourceMetadata
from clipfinder.paths import application_bin_dir
from clipfinder.subprocess_utils import no_console_options

LOGGER = logging.getLogger(__name__)
RELEASE_API = "https://api.github.com/repos/yt-dlp/yt-dlp/releases/latest"
_DOWNLOAD_PROGRESS = re.compile(r"^CLIPFINDER_PROGRESS:\s*([0-9.]+)%\s*\|\s*(.*?)\s*\|\s*(.*?)\s*$")


def _subtitle_languages(raw: dict[str, Any]) -> list[str]:
    languages: set[str] = set()
    for field in ("subtitles", "automatic_captions"):
        entries = raw.get(field)
        if isinstance(entries, dict):
            languages.update(str(language) for language in entries)
    return sorted(languages)


def ytdlp_asset_name(system: str | None = None) -> str:
    """Return the official yt-dlp release filename for the host OS."""
    system = (system or platform.system()).lower()
    if system == "windows":
        return "yt-dlp.exe"
    if system == "darwin":
        return "yt-dlp_macos"
    if system == "linux":
        return "yt-dlp"
    raise RuntimeError(f"Unsupported operating system for yt-dlp: {system}")


class YtDlp:
    """Install, update, and invoke the yt-dlp standalone executable."""

    def __init__(self, bin_dir: Path | None = None, client: httpx.Client | None = None):
        self.bin_dir = bin_dir or application_bin_dir()
        self.executable = self.bin_dir / ytdlp_asset_name()
        self.client = client or httpx.Client(timeout=60, follow_redirects=True)
        self._owns_client = client is None

    def close(self) -> None:
        """Close an internally created HTTP client."""
        if self._owns_client:
            self.client.close()

    def latest_release(self) -> tuple[str, str]:
        """Return the latest release tag and matching asset download URL."""
        response = self.client.get(RELEASE_API, headers={"Accept": "application/vnd.github+json"})
        response.raise_for_status()
        release = response.json()
        asset_name = self.executable.name
        asset = next((item for item in release.get("assets", []) if item.get("name") == asset_name), None)
        if asset is None:
            raise RuntimeError(f"yt-dlp release does not contain the expected asset {asset_name}")
        return str(release["tag_name"]), str(asset["browser_download_url"])

    def installed_version(self) -> str | None:
        """Return the installed executable's version, or None if unavailable."""
        if not self.executable.is_file():
            return None
        try:
            result = subprocess.run(
                [str(self.executable), "--version"],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
                **no_console_options(),
            )
        except (OSError, subprocess.SubprocessError):
            LOGGER.warning("Could not read yt-dlp version at %s", self.executable)
            return None
        return result.stdout.strip().splitlines()[0] if result.stdout.strip() else None

    def ensure_installed(self, force: bool = False) -> Path:
        """Install or update yt-dlp only when its release tag has changed."""
        tag, download_url = self.latest_release()
        installed = self.installed_version()
        normalized_tag = tag.removeprefix("v")
        if not force and installed and installed == normalized_tag:
            return self.executable

        LOGGER.info("Downloading yt-dlp %s", tag)
        response = self.client.get(download_url)
        response.raise_for_status()
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.bin_dir, delete=False) as temporary:
            temporary.write(response.content)
            temp_path = Path(temporary.name)
        try:
            temp_path.replace(self.executable)
        finally:
            temp_path.unlink(missing_ok=True)
        if platform.system().lower() != "windows":
            self.executable.chmod(self.executable.stat().st_mode | 0o111)
        return self.executable

    def metadata(self, source: str | Path) -> SourceMetadata:
        """Read source metadata using yt-dlp's JSON output."""
        raw = self.metadata_payload(source)
        return SourceMetadata(
            video_id=str(raw.get("id") or ""),
            title=str(raw.get("title") or raw.get("id") or "Untitled video"),
            duration=float(raw.get("duration") or 0),
            uploader=raw.get("uploader") or raw.get("channel"),
            source_url=str(source),
            webpage_url=raw.get("webpage_url"),
            thumbnail_url=raw.get("thumbnail"),
            extractor_key=raw.get("extractor_key"),
            heatmap=list(raw.get("heatmap") or []),
            subtitle_languages=_subtitle_languages(raw),
        )

    def metadata_payload(self, source: str | Path) -> dict[str, Any]:
        """Return yt-dlp's metadata-only JSON payload for probes and adaptation."""
        executable = self.ensure_installed()
        result = subprocess.run(
            [str(executable), "--dump-single-json", "--no-warnings", str(source)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            **no_console_options(),
        )
        raw: dict[str, Any] = json.loads(result.stdout)
        if not isinstance(raw, dict):
            raise ValueError("yt-dlp metadata response was not a JSON object")
        return raw

    def download_audio(self, source: str | Path, video_id: str, output_dir: Path) -> Path:
        """Download audio only and return the cached MP3 path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / f"{video_id}.mp3"
        if destination.is_file():
            return destination
        executable = self.ensure_installed()
        subprocess.run(
            [
                str(executable), "--no-warnings", "--no-playlist", "-f", "bestaudio/best",
                "-x", "--audio-format", "mp3", "--audio-quality", "5",
                "-o", str(output_dir / f"{video_id}.%(ext)s"), str(source),
            ],
            check=True,
            **no_console_options(),
        )
        if not destination.is_file():
            raise RuntimeError(f"yt-dlp completed but audio output was not found: {destination}")
        return destination

    def download_live_chat(self, source: str | Path, output_dir: Path) -> Path:
        """Download only an archived live-chat subtitle into the given directory."""
        output_dir.mkdir(parents=True, exist_ok=True)
        executable = self.ensure_installed()
        subprocess.run(
            [
                str(executable), "--no-warnings", "--no-playlist", "--skip-download",
                "--write-subs", "--sub-langs", "live_chat",
                "-o", str(output_dir / "%(id)s.%(ext)s"), str(source),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **no_console_options(),
        )
        candidates = sorted(output_dir.glob("*.live_chat.*"))
        if not candidates:
            raise RuntimeError("yt-dlp did not produce a live_chat replay subtitle")
        return candidates[0]

    def download_video(
        self,
        source: str | Path,
        video_id: str,
        output_dir: Path,
        max_height: int | None = None,
        on_progress=None,
    ) -> Path:
        """Download video on demand, optionally limiting its maximum height."""
        output_dir.mkdir(parents=True, exist_ok=True)
        for candidate in output_dir.glob(f"{video_id}.*"):
            if candidate.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}:
                return candidate
        executable = self.ensure_installed()
        format_selector = (
            f"bv*[height<={max_height}]+ba/b[height<={max_height}]"
            if max_height is not None
            else "bestvideo+bestaudio/best"
        )
        command = [
            str(executable), "--no-warnings", "--no-colors", "--newline",
            "--progress-template",
            "download:CLIPFINDER_PROGRESS:%(progress._percent_str)s|%(progress._speed_str)s|%(progress._eta_str)s",
            "--no-playlist", "-f", format_selector,
            "--merge-output-format", "mp4", "-o", str(output_dir / f"{video_id}.%(ext)s"), str(source),
        ]
        output_lines: list[str] = []
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **no_console_options(),
        ) as process:
            if process.stdout is not None:
                for line in process.stdout:
                    line = line.rstrip()
                    output_lines.append(line)
                    match = _DOWNLOAD_PROGRESS.match(line)
                    if match and on_progress is not None:
                        percent = max(0, min(100, round(float(match.group(1)))))
                        speed, eta = (value.strip() for value in match.group(2, 3))
                        details = " | ".join(value for value in (speed, f"ETA {eta}" if eta != "NA" else "") if value)
                        message = f"Downloading video for preview… {percent}%"
                        if details:
                            message = f"{message} | {details}"
                        on_progress(percent, message)
            return_code = process.wait()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command, output="\n".join(output_lines))
        candidates = [
            path for path in output_dir.glob(f"{video_id}.*")
            if path.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}
        ]
        if not candidates:
            raise RuntimeError(f"yt-dlp completed but video output was not found for {video_id}")
        return candidates[0]