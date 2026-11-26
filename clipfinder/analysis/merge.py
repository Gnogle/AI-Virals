"""Merge duplicate clip proposals from overlapping transcript windows."""

from __future__ import annotations

from clipfinder.llm.base import CandidateClip
from clipfinder.models import Clip


def overlap_ratio(first: CandidateClip, second: CandidateClip) -> float:
    """Return intersection length as a fraction of the shorter candidate."""
    return _interval_overlap_ratio(
        first.start_seconds, first.end_seconds, second.start_seconds, second.end_seconds,
    )


def deduplicate_snapped_clips(
    clips: list[Clip], threshold: float = 0.7,
) -> tuple[list[Clip], list[tuple[Clip, Clip, float]]]:
    """Keep the highest-scoring snapped clip for each high-overlap moment."""
    accepted: list[Clip] = []
    duplicates: list[tuple[Clip, Clip, float]] = []
    for _, clip in sorted(enumerate(clips), key=lambda item: (-item[1].score, item[0])):
        duplicate = next((
            previous for previous in accepted
            if _interval_overlap_ratio(
                clip.start_seconds, clip.end_seconds,
                previous.start_seconds, previous.end_seconds,
            ) >= threshold
        ), None)
        if duplicate is None:
            accepted.append(clip)
        else:
            duplicates.append((
                clip, duplicate,
                _interval_overlap_ratio(
                    clip.start_seconds, clip.end_seconds,
                    duplicate.start_seconds, duplicate.end_seconds,
                ),
            ))
    return sorted(accepted, key=lambda clip: (-clip.score, clip.start_seconds)), duplicates


def _interval_overlap_ratio(first_start: float, first_end: float, second_start: float, second_end: float) -> float:
    intersection = max(0.0, min(first_end, second_end) - max(first_start, second_start))
    shorter = min(first_end - first_start, second_end - second_start)
    return intersection / shorter if shorter > 0 else 0.0


def merge_candidates(candidates: list[CandidateClip], threshold: float = 0.7) -> list[CandidateClip]:
    """Keep the highest-scoring proposal where overlapping windows repeat a moment."""
    accepted: list[CandidateClip] = []
    for candidate in sorted(candidates, key=lambda item: (-item.score, item.start_seconds)):
        if candidate.end_seconds <= candidate.start_seconds:
            continue
        if not any(overlap_ratio(candidate, previous) >= threshold for previous in accepted):
            accepted.append(candidate)
    return sorted(accepted, key=lambda item: item.start_seconds)