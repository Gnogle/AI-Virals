"""Time-bounded transcript windows for map-reduce analysis."""

from __future__ import annotations

from dataclasses import dataclass

from clipfinder.models import Segment, Transcript, format_timestamp


@dataclass(frozen=True)
class TranscriptWindow:
    """A transcript window with source-relative start/end times and prompt text."""

    index: int
    start: float
    end: float
    segments: tuple[Segment, ...]
    text: str


def chunk_transcript(transcript: Transcript, window_seconds: int = 600, overlap_seconds: int = 90) -> list[TranscriptWindow]:
    """Split a transcript into timestamped overlapping windows without loading prompt-wide text."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("overlap_seconds must be non-negative and smaller than window_seconds")
    if not transcript.segments:
        return []
    ordered = sorted(transcript.segments, key=lambda segment: (segment.start, segment.end))
    windows: list[TranscriptWindow] = []
    step = window_seconds - overlap_seconds
    start = 0.0
    index = 0
    while start <= ordered[-1].end:
        end = start + window_seconds
        selected = tuple(segment for segment in ordered if segment.end >= start and segment.start < end)
        if selected:
            lines = [f"[{format_timestamp(segment.start)}] {segment.text.strip()}" for segment in selected]
            windows.append(TranscriptWindow(index, start, end, selected, "\n".join(lines)))
            index += 1
        if end >= ordered[-1].end:
            break
        start += step
    return windows