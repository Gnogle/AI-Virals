"""Validated, normalized evaluation labels; kept separate from all model inputs."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_HMS = re.compile(r"^(\d+):([0-5]?\d):([0-5]?\d(?:\.\d+)?)$")


def parse_time(value: Any, location: str) -> float:
    """Parse a seconds value or an HH:MM:SS(.fraction) timestamp."""
    if isinstance(value, bool):
        raise ValueError(f"{location} must be seconds or HH:MM:SS(.mmm)")
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        value = value.strip()
        match = _HMS.fullmatch(value)
        if match:
            hours, minutes, seconds_part = match.groups()
            seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds_part)
        else:
            try:
                seconds = float(value)
            except ValueError as error:
                raise ValueError(f"{location} must be seconds or HH:MM:SS(.mmm)") from error
    else:
        raise ValueError(f"{location} must be seconds or HH:MM:SS(.mmm)")
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{location} must be non-negative")
    return seconds


def load_labels(path: Path) -> list[dict[str, Any]]:
    """Load and validate labels with one-based, source-localized error paths."""
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read labels file {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("videos"), list):
        raise ValueError("Labels file must contain a 'videos' array")
    videos: list[dict[str, Any]] = []
    for video_index, video in enumerate(payload["videos"], 1):
        location = f"videos[{video_index}]"
        if not isinstance(video, dict):
            raise ValueError(f"{location} must be an object")
        source = video.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{location}.source must be a non-empty string")
        moments = video.get("good_moments")
        if not isinstance(moments, list):
            raise ValueError(f"{location}.good_moments must be an array")
        normalized_moments = []
        for moment_index, moment in enumerate(moments, 1):
            moment_location = f"{location}.good_moments[{moment_index}]"
            if not isinstance(moment, dict):
                raise ValueError(f"{moment_location} must be an object")
            start = parse_time(moment.get("start"), f"{moment_location}.start")
            end = parse_time(moment.get("end"), f"{moment_location}.end")
            if end <= start:
                raise ValueError(f"{moment_location}.end must be after start")
            normalized_moments.append({
                "start_seconds": start,
                "end_seconds": end,
                "note": str(moment.get("note", "")),
            })
        videos.append({
            "id": str(video.get("id") or ""),
            "source": source.strip(),
            "context": str(video.get("context", "")),
            "good_moments": normalized_moments,
        })
    return videos


def validate_label_durations(
    videos: list[dict[str, Any]], durations: Sequence[float | None] | Mapping[str, float]
) -> None:
    """Reject labels extending beyond known source durations, in place-free fashion."""
    for video_index, video in enumerate(videos, 1):
        if isinstance(durations, Mapping):
            duration = durations.get(str(video.get("id", "")))
        else:
            duration = durations[video_index - 1] if video_index <= len(durations) else None
        if duration is None:
            continue
        for moment_index, moment in enumerate(video["good_moments"], 1):
            if moment["end_seconds"] > duration:
                raise ValueError(
                    f"videos[{video_index}].good_moments[{moment_index}].end exceeds source duration "
                    f"({duration:.3f}s)"
                )


def skeleton_for_sources(sources: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Create empty annotation entries without consulting predictions or providers."""
    return {"videos": [{"source": source, "good_moments": []} for source in sources]}