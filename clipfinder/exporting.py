"""Reusable ffmpeg-based video clip export."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable

from clipfinder.audio import require_ffmpeg
from clipfinder.models import Clip
from clipfinder.subprocess_utils import no_console_options

ExportProgress = Callable[[int, str], None]


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def export_clips(
    video_path: Path,
    clips: list[Clip],
    output_dir: Path,
    fast: bool = False,
    ffmpeg: Path | None = None,
    on_progress: ExportProgress | None = None,
) -> list[Path]:
    """Export each clip using ffmpeg, re-encoding unless stream-copy is requested."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file for export was not found: {video_path}")
    executable = ffmpeg or require_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations: list[Path] = []
    clip_durations = [max(0.001, clip.end_seconds - clip.start_seconds) for clip in clips]
    total_duration = sum(clip_durations) or 1.0
    completed_duration = 0.0
    started_at = time.monotonic()
    for index, (clip, clip_duration) in enumerate(zip(clips, clip_durations), start=1):
        destination = output_dir / f"{clip.id}.mp4"
        command = [
            str(executable), "-y", "-ss", f"{clip.start_seconds:.3f}", "-to", f"{clip.end_seconds:.3f}",
            "-i", str(video_path),
        ]
        command.extend(["-c", "copy"] if fast else ["-c:v", "libx264", "-c:a", "aac"])
        command.extend(["-progress", "pipe:1", "-nostats", "-stats_period", "0.5", "-loglevel", "error"])
        command.append(str(destination))
        if on_progress:
            percent = round(completed_duration * 100 / total_duration)
            on_progress(percent, f"Starting clip {index} of {len(clips)}: {clip.title}")
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **no_console_options(),
        ) as process:
            output_time = 0.0
            if process.stdout is not None:
                for line in process.stdout:
                    key, separator, value = line.strip().partition("=")
                    if not separator:
                        continue
                    if key == "out_time_us":
                        try:
                            output_time = max(0.0, int(value) / 1_000_000)
                        except ValueError:
                            continue
                    elif key == "out_time" and output_time == 0.0:
                        try:
                            hours, minutes, seconds = value.split(":")
                            output_time = max(0.0, int(hours) * 3600 + int(minutes) * 60 + float(seconds))
                        except ValueError:
                            continue
                    elif key == "progress" and on_progress:
                        clip_fraction = min(1.0, output_time / clip_duration)
                        overall_fraction = min(
                            1.0, (completed_duration + clip_duration * clip_fraction) / total_duration,
                        )
                        elapsed = time.monotonic() - started_at
                        remaining = elapsed * (1.0 - overall_fraction) / overall_fraction if overall_fraction > 0 else 0.0
                        on_progress(
                            round(overall_fraction * 100),
                            f"Exporting clip {index} of {len(clips)}: {clip.title} "
                            f"({min(output_time, clip_duration):.0f}/{clip_duration:.0f}s) | "
                            f"Elapsed {_format_elapsed(elapsed)} | "
                            f"Remaining ~{_format_elapsed(remaining)}",
                        )
            return_code = process.wait()
            error_output = process.stderr.read() if process.stderr is not None else ""
        if return_code:
            raise subprocess.CalledProcessError(return_code, command, stderr=error_output)
        destinations.append(destination)
        completed_duration += clip_duration
        if on_progress:
            on_progress(round(completed_duration * 100 / total_duration), f"Finished clip {index} of {len(clips)}")
    return destinations