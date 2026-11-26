"""Pure fusion helpers for time-aligned positive signal tracks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from clipfinder.analysis.chunking import TranscriptWindow
from clipfinder.models import Clip, SignalTrack
from clipfinder.scoring import apply_score_boosts


@dataclass(frozen=True)
class FusedSignalValue:
    """One fused grid bucket with the contributing source observations."""

    start_seconds: float
    end_seconds: float
    value: float
    evidence: dict[str, float]


def fuse_signal_tracks(
    tracks: list[SignalTrack],
    weights: Mapping[str, float] | None = None,
) -> list[FusedSignalValue]:
    """Combine available positive tracks without interpolating gaps or penalties."""
    usable = [
        track for track in tracks
        if track.available and track.role != "negative" and track.values and track.confidence > 0
        and (weights is None or float(weights.get(track.name, 1.0)) > 0)
    ]
    if not usable:
        return []
    grid_sec = usable[0].grid_sec
    if any(not math.isclose(track.grid_sec, grid_sec, rel_tol=0, abs_tol=1e-6) for track in usable):
        raise ValueError("signal tracks must use the same grid duration")

    confidence_by_name = {track.name: track.confidence for track in usable}
    buckets: dict[int, dict[str, tuple[float, float, float]]] = {}
    for track in usable:
        weight = (float(weights.get(track.name, 1.0)) if weights is not None else 1.0) * track.confidence
        if not math.isfinite(weight) or weight <= 0:
            continue
        for observation in track.values:
            index = round(observation.start_seconds / grid_sec)
            bucket = buckets.setdefault(index, {})
            bucket[track.name] = (observation.start_seconds, observation.end_seconds, observation.value)

    fused: list[FusedSignalValue] = []
    for index, observations in sorted(buckets.items()):
        weighted_values: list[tuple[float, float]] = []
        evidence: dict[str, float] = {}
        starts: list[float] = []
        ends: list[float] = []
        for name, (start, end, value) in observations.items():
            weight = (float(weights.get(name, 1.0)) if weights is not None else 1.0) * confidence_by_name[name]
            if not math.isfinite(weight) or weight <= 0:
                continue
            starts.append(start)
            ends.append(end)
            evidence[name] = value
            weighted_values.append((value, weight))
        if not weighted_values:
            continue
        total_weight = sum(weight for _, weight in weighted_values)
        fused.append(FusedSignalValue(
            start_seconds=min(starts),
            end_seconds=max(ends),
            value=sum(value * weight for value, weight in weighted_values) / total_weight,
            evidence=evidence,
        ))
    return fused


def score_signal_interval(
    fused: list[FusedSignalValue],
    start_seconds: float,
    end_seconds: float,
) -> float | None:
    """Return an overlap-weighted signal score, or ``None`` when no data overlaps."""
    if end_seconds <= start_seconds:
        raise ValueError("signal interval end must be greater than start")
    overlaps = [
        (value.value, min(end_seconds, value.end_seconds) - max(start_seconds, value.start_seconds))
        for value in fused
        if value.end_seconds > start_seconds and value.start_seconds < end_seconds
    ]
    overlaps = [(value, overlap) for value, overlap in overlaps if overlap > 0]
    if not overlaps:
        return None
    covered = sum(overlap for _, overlap in overlaps)
    return sum(value * overlap for value, overlap in overlaps) / covered


def apply_fused_signal_scores(
    clips: list[Clip],
    fused: list[FusedSignalValue],
    settings: Mapping[str, object],
    max_total_boost: float | None = None,
) -> list[Clip]:
    """Attach fused evidence and apply opt-in signal boosts through shared caps."""
    scoring = str(settings.get("scoring", "legacy"))
    if scoring not in {"legacy", "signal_boost"}:
        raise ValueError("signal scoring must be 'legacy' or 'signal_boost'")
    weight = max(0.0, float(settings.get("signal_boost_weight", 0.15)))
    cap = max(0.0, float(settings.get("signal_boost_cap", 5)))
    minimum_base = float(settings.get("min_transcript_score_for_signal_boost", 50))
    trend_cap = max(0.0, float(settings.get("trend_max_boost", 10)))
    trend_minimum = float(settings.get("min_transcript_score_for_boost", 0))
    scored: list[Clip] = []
    for clip in clips:
        score = score_signal_interval(fused, clip.start_seconds, clip.end_seconds)
        evidence = _score_signal_evidence(fused, clip.start_seconds, clip.end_seconds)
        base_score = clip.base_score if clip.base_score is not None else clip.score
        if scoring == "legacy":
            reason = (
                "No positive signal observations overlap this clip."
                if score is None else
                f"Fused positive signal score {score * 100:.1f}/100; legacy scoring leaves the score unchanged."
            )
            scored.append(clip.model_copy(update={
                "signal_score": None if score is None else score * 100,
                "signal_boost": 0.0,
                "signal_reason": reason,
                "signal_evidence": evidence,
            }))
            continue
        requests = [{
            "source": "signal",
            "raw_boost": 0.0 if score is None else score * 100 * weight,
            "cap": cap,
            "min_base_score": minimum_base,
        }]
        has_trend_boost = clip.trend_boost is not None
        if has_trend_boost:
            requests.append({
                "source": "trend",
                "raw_boost": clip.trend_boost or 0.0,
                "cap": trend_cap,
                "min_base_score": trend_minimum,
            })
        boosts, capped = apply_score_boosts(base_score, requests, max_total_boost)
        signal_boost = boosts["signal"]
        trend_boost = boosts.get("trend") if has_trend_boost else clip.trend_boost
        reason = (
            "No positive signal observations overlap this clip."
            if score is None else
            f"Fused positive signal score {score * 100:.1f}/100 produced a {signal_boost:.2f}-point boost."
        )
        if base_score < minimum_base:
            reason += f" Boost blocked below base-score threshold {minimum_base:.1f}."
        if capped:
            reason += " Shared boost cap applied (boost_capped=true)."
        trend_reason = clip.trend_reason
        if capped and has_trend_boost:
            trend_reason = f"{trend_reason or ''} Shared boost cap applied (boost_capped=true).".strip()
        scored.append(clip.model_copy(update={
            "score": min(100.0, base_score + sum(boosts.values())),
            "trend_boost": trend_boost,
            "signal_score": None if score is None else score * 100,
            "signal_boost": signal_boost,
            "signal_reason": reason,
            "signal_evidence": evidence,
            "boost_capped": capped or clip.boost_capped,
            "trend_reason": trend_reason,
        }))
    return sorted(scored, key=lambda clip: (-clip.score, clip.start_seconds))


def _score_signal_evidence(
    fused: list[FusedSignalValue],
    start_seconds: float,
    end_seconds: float,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    covered: dict[str, float] = {}
    for item in fused:
        overlap = min(end_seconds, item.end_seconds) - max(start_seconds, item.start_seconds)
        if overlap <= 0:
            continue
        for name, value in item.evidence.items():
            totals[name] = totals.get(name, 0.0) + value * overlap
            covered[name] = covered.get(name, 0.0) + overlap
    return {name: totals[name] / covered[name] for name in sorted(totals)}


def order_signal_windows(
    windows: list[TranscriptWindow],
    fused: list[FusedSignalValue],
    tracks: list[SignalTrack],
    mode: str = "reorder",
    skip_fraction: float = 0.5,
) -> list[TranscriptWindow]:
    """Rank transcript windows by fusion score, optionally skipping low-signal windows.

    Viewer and chat peak windows are always retained when ``mode`` is ``skip``.
    """
    if mode not in {"reorder", "skip"}:
        raise ValueError("signal prefilter mode must be 'reorder' or 'skip'")
    if not 0 <= skip_fraction < 1:
        raise ValueError("signal prefilter skip_fraction must be in [0, 1)")
    if not fused:
        return list(windows)
    protected = [
        peak for track in tracks
        if track.available and track.name in {"viewer_heatmap", "chat_rate", "chat_reaction_share"}
        for peak in track.peaks
    ]
    scored = [
        (
            window,
            score_signal_interval(fused, window.start, window.end),
            any(peak.start_seconds < window.end and peak.end_seconds > window.start for peak in protected),
        )
        for window in windows
    ]
    ranked = sorted(
        scored,
        key=lambda item: (
            item[1] is None,
            -(item[1] or 0.0),
            item[0].index,
        ),
    )
    if mode == "reorder":
        return [item[0] for item in ranked]
    keep_count = max(1, math.ceil(len(windows) * (1 - skip_fraction)))
    kept = {item[0].index for item in ranked[:keep_count]}
    kept.update(item[0].index for item in ranked if item[2])
    return [item[0] for item in ranked if item[0].index in kept]


def format_signal_hints(
    fused: list[FusedSignalValue],
    start_seconds: float,
    end_seconds: float,
    limit: int = 5,
) -> str:
    """Format compact, timestamped signal peaks for an LLM prompt."""
    if limit <= 0:
        return ""
    values = [
        item for item in fused
        if item.end_seconds > start_seconds and item.start_seconds < end_seconds
    ]
    selected = sorted(values, key=lambda item: (-item.value, item.start_seconds))[:limit]
    lines = []
    for item in sorted(selected, key=lambda value: value.start_seconds):
        timestamp = max(0, int(item.start_seconds))
        hours, remainder = divmod(timestamp, 3600)
        minutes, seconds = divmod(remainder, 60)
        evidence = ", ".join(f"{name}={value:.2f}" for name, value in sorted(item.evidence.items()))
        lines.append(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] fused={item.value:.2f}; {evidence}")
    return "\n".join(lines)


def _clip_signal_evidence(
    tracks: list[SignalTrack],
    start_seconds: float,
    end_seconds: float,
) -> dict[str, float]:
    evidence: dict[str, float] = {}
    for track in tracks:
        if not track.available or track.role == "negative":
            continue
        observations = [
            (item.value, min(end_seconds, item.end_seconds) - max(start_seconds, item.start_seconds))
            for item in track.values
            if item.end_seconds > start_seconds and item.start_seconds < end_seconds
        ]
        observations = [(value, overlap) for value, overlap in observations if overlap > 0]
        if observations:
            covered = sum(overlap for _, overlap in observations)
            evidence[track.name] = sum(value * overlap for value, overlap in observations) / covered
    return evidence