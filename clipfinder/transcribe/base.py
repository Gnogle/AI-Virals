"""Interfaces and shared helpers for speech-to-text providers."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from clipfinder.models import Transcript


class Transcriber(Protocol):
    """Backend contract for producing source-relative transcript timestamps."""

    def transcribe(self, audio_path: Path, video_id: str, language: str | None = None) -> Transcript:
        """Transcribe audio into timestamped segments."""


def deduplicate_segments(segments: list[dict[str, object]], tolerance: float = 1.0) -> list[dict[str, object]]:
    """Remove near-identical segment text repeated in overlapping audio chunks."""
    result: list[dict[str, object]] = []
    seen: dict[str, list[tuple[float, float]]] = {}
    for segment in sorted(segments, key=lambda item: (float(item["start"]), float(item["end"]))):
        text = " ".join(str(segment.get("text", "")).casefold().split())
        start, end = float(segment["start"]), float(segment["end"])
        duplicates = any(
            start < prior_end
            and prior_start < end
            and abs(start - prior_start) <= tolerance
            and abs(end - prior_end) <= tolerance
            for prior_start, prior_end in seen.get(text, [])
        )
        if not duplicates:
            result.append(segment)
            seen.setdefault(text, []).append((start, end))
    return result