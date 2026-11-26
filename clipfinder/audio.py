"""ffmpeg discovery and audio preparation helpers."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from threading import Event

from clipfinder.progress import check_cancelled, report_progress, ProgressCallback
from clipfinder.paths import application_bin_dir
from clipfinder.subprocess_utils import no_console_options

LOGGER = logging.getLogger(__name__)


def find_executable(name: str, bin_dir: Path | None = None) -> Path | None:
    """Prefer the app-managed executable, then fall back to the system PATH."""
    suffix = ".exe" if os.name == "nt" else ""
    candidate = (bin_dir or application_bin_dir()) / f"{name}{suffix}"
    if candidate.is_file():
        return candidate
    located = shutil.which(name)
    return Path(located) if located else None


def require_ffmpeg(bin_dir: Path | None = None) -> Path:
    """Return ffmpeg's path or raise with platform-specific install guidance."""
    executable = find_executable("ffmpeg", bin_dir)
    if executable is None:
        if os.name == "nt":
            instructions = "Install a Windows static build from https://www.gyan.dev/ffmpeg/builds/ and add ffmpeg.exe to PATH or bin/."
        elif os.uname().sysname == "Darwin":
            instructions = "Install ffmpeg with Homebrew: brew install ffmpeg."
        else:
            instructions = "Install ffmpeg with your distribution package manager (for example: sudo apt install ffmpeg)."
        raise FileNotFoundError(f"ffmpeg is required but was not found. {instructions}")
    return executable


def require_ffprobe(bin_dir: Path | None = None) -> Path:
    """Return ffprobe's path or raise a concise installation error."""
    executable = find_executable("ffprobe", bin_dir)
    if executable is None:
        raise FileNotFoundError("ffprobe was not found; install ffmpeg and ensure ffprobe is beside it or on PATH.")
    return executable


def extract_audio(source: Path, destination: Path, bin_dir: Path | None = None) -> Path:
    """Extract mono 16 kHz MP3 audio for transcription."""
    executable = require_ffmpeg(bin_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(executable), "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(destination)],
        check=True,
        capture_output=True,
        text=True,
        **no_console_options(),
    )
    return destination


def extract_thumbnail(source: Path, destination: Path, bin_dir: Path | None = None) -> Path | None:
    """Cache a representative video frame, returning None for audio-only media."""
    if destination.is_file() and destination.stat().st_size:
        return destination
    validate_video_file(source, bin_dir)
    executable = require_ffmpeg(bin_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            str(executable), "-y", "-ss", "1", "-i", str(source), "-frames:v", "1",
            "-vf", "scale=640:-2", "-q:v", "4", str(destination),
        ],
        capture_output=True,
        text=True,
        **no_console_options(),
    )
    if result.returncode or not destination.is_file() or not destination.stat().st_size:
        destination.unlink(missing_ok=True)
        LOGGER.debug("Could not extract preview thumbnail from %s: %s", source, result.stderr)
        return None
    return destination


def split_audio(
    source: Path,
    output_dir: Path,
    chunk_seconds: int = 600,
    overlap_seconds: int = 5,
    bin_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> list[tuple[Path, float]]:
    """Split audio into size-conscious MP3 chunks and return each chunk's offset."""
    if chunk_seconds <= 0 or overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
        raise ValueError("chunk_seconds must be positive and overlap_seconds must be smaller")
    executable = require_ffmpeg(bin_dir)
    duration = probe_duration(source, bin_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[tuple[Path, float]] = []
    step = chunk_seconds - overlap_seconds
    offset = 0.0
    index = 0
    while offset < duration:
        check_cancelled(cancel_event)
        destination = output_dir / f"chunk-{index:04d}.mp3"
        length = min(float(chunk_seconds), duration - offset)
        if not destination.is_file():
            subprocess.run(
                [
                    str(executable), "-y", "-ss", f"{offset:.3f}", "-i", str(source), "-t", f"{length:.3f}",
                    "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(destination),
                ],
                check=True,
                capture_output=True,
                text=True,
                **no_console_options(),
            )
        chunks.append((destination, offset))
        report_progress(on_progress, "audio", min(99, int(100 * min(duration, offset + length) / duration)), f"Prepared audio chunk {index + 1}")
        if offset + length >= duration:
            break
        offset += step
        index += 1
    check_cancelled(cancel_event)
    return chunks


def probe_duration(source: Path, bin_dir: Path | None = None) -> float:
    """Read media duration from ffprobe output."""
    if not _file_has_content(source):
        raise RuntimeError(f"Media file is empty or unreadable: {source}")
    executable = require_ffprobe(bin_dir)
    try:
        result = subprocess.run(
            [str(executable), "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
            **no_console_options(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Media file is empty or unreadable: {source} ({exc})") from exc
    try:
        duration = float(result.stdout.strip())
        if duration <= 0:
            raise ValueError("duration must be positive")
        return duration
    except ValueError as exc:
        raise RuntimeError(f"Could not determine media duration for {source}") from exc


def validate_video_file(source: Path, bin_dir: Path | None = None, timeout_sec: float = 5) -> None:
    """Reject empty, unreadable, or non-video files before native media decoding."""
    if not _file_has_content(source):
        raise RuntimeError(f"Video file is empty or unreadable: {source}")
    executable = require_ffprobe(bin_dir)
    try:
        result = subprocess.run(
            [
                str(executable), "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1",
                str(source),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            **no_console_options(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Video file is empty or unreadable: {source} ({exc})") from exc
    if result.returncode or "video" not in result.stdout.splitlines():
        detail = result.stderr.strip() or "no readable video stream found"
        raise RuntimeError(f"Video file is empty or unreadable: {source} ({detail})")


def _file_has_content(source: Path) -> bool:
    try:
        return source.is_file() and source.stat().st_size > 0
    except OSError:
        return False