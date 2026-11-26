"""Plan and extract timestamped frames for optional visual analysis."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from clipfinder.audio import require_ffmpeg, validate_video_file
from clipfinder.subprocess_utils import no_console_options

LOGGER = logging.getLogger(__name__)
_SCENE_TIMESTAMP = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def merge_ranges(
    ranges: list[tuple[float, float]], padding: float, duration: float
) -> list[tuple[float, float]]:
    """Expand ranges by padding, clamp to duration, and merge overlaps."""
    expanded = sorted(
        (max(0.0, start - padding), min(duration, end + padding))
        for start, end in ranges
        if end >= start and duration > 0
    )
    merged: list[list[float]] = []
    for start, end in expanded:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def sample_timestamps(
    ranges: list[tuple[float, float]], interval_seconds: float, max_frames: int
) -> list[float]:
    """Sample ranges at a regular interval, widening it to enforce a hard cap."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    valid_ranges = [(max(0.0, start), max(0.0, end)) for start, end in ranges if end >= start]
    estimated = sum(max(1, int((end - start) // interval_seconds) + 1) for start, end in valid_ranges)
    interval = interval_seconds * max(1, (estimated + max_frames - 1) // max_frames)
    timestamps = [
        round(start + index * interval, 3)
        for start, end in valid_ranges
        for index in range(max(1, int((end - start) // interval) + 1))
    ]
    if len(timestamps) > max_frames:
        selection = [round(index * (len(timestamps) - 1) / (max_frames - 1), 0) for index in range(max_frames)] if max_frames > 1 else [0]
        timestamps = [timestamps[int(index)] for index in selection]
    LOGGER.info(
        "Planned %d visual frames at %.1fs intervals (requested %.1fs, cap %d)",
        len(timestamps), interval, interval_seconds, max_frames,
    )
    return timestamps


def detect_scene_timestamps(video_path: Path, bin_dir: Path | None = None) -> list[float]:
    """Return ffmpeg scene-cut timestamps without loading video frames into memory."""
    validate_video_file(video_path, bin_dir)
    executable = require_ffmpeg(bin_dir)
    result = subprocess.run(
        [
            str(executable), "-hide_banner", "-i", str(video_path), "-vf",
            "select='gt(scene,0.3)',metadata=print", "-an", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
        **no_console_options(),
    )
    if result.returncode:
        LOGGER.warning("ffmpeg scene detection failed: %s", result.stderr.strip())
        return []
    return [float(value) for value in _SCENE_TIMESTAMP.findall(result.stderr)]


def extract_frames(
    video_path: Path,
    timestamps: list[float],
    output_dir: Path,
    max_width: int = 768,
    bin_dir: Path | None = None,
) -> list[tuple[float, Path]]:
    """Extract sampled JPEGs one at a time, keeping each source timestamp."""
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    validate_video_file(video_path, bin_dir)
    executable = require_ffmpeg(bin_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Path]] = []
    for index, timestamp in enumerate(timestamps):
        destination = output_dir / f"frame-{index:05d}-{round(timestamp * 1000):010d}.jpg"
        subprocess.run(
            [
                str(executable), "-y", "-ss", f"{timestamp:.3f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", f"scale='min({max_width},iw)':-2", "-q:v", "3",
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            **no_console_options(),
        )
        frames.append((timestamp, destination))
    return frames