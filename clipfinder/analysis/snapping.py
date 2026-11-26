"""Snap LLM proposals to transcript boundaries and create final clips."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from bisect import bisect_left, bisect_right
from urllib.parse import parse_qs, urlparse

from clipfinder.llm.base import CandidateClip
from clipfinder.models import Clip, Segment, Transcript, Word, format_timestamp


def snap_candidate(
    candidate: CandidateClip,
    transcript: Transcript,
    video_id: str,
    video_duration: float,
    min_len: float = 20,
    max_len: float = 90,
    padding: float = 0.5,
    source_url: str | None = None,
    on_rejected: Callable[[str, dict[str, float | str | None]], None] | None = None,
    min_padding: float = 0.0,
    on_diagnostic: Callable[[dict[str, float | str | None]], None] | None = None,
) -> Clip | None:
    """Snap times to word/segment boundaries, pad, clamp, and validate clip length."""
    starts, ends = _boundaries(transcript.segments)
    if not starts or not ends or video_duration <= 0 or candidate.end_seconds <= candidate.start_seconds:
        reason = "missing transcript boundaries or invalid candidate range"
        details = {
            "candidate_start": candidate.start_seconds,
            "candidate_end": candidate.end_seconds,
        }
        if on_rejected:
            on_rejected(reason, details)
        if on_diagnostic:
            on_diagnostic({**details, "status": "rejected", "reason": reason})
        return None
    duration_limit = float(video_duration)
    starts = sorted({min(duration_limit, max(0.0, value)) for value in starts})
    ends = sorted({min(duration_limit, max(0.0, value)) for value in ends})
    target_start = min(duration_limit, max(0.0, candidate.start_seconds))
    target_end = min(duration_limit, max(0.0, candidate.end_seconds))
    snapped_start = min(starts, key=lambda value: abs(value - target_start))
    snapped_end = min(ends, key=lambda value: abs(value - target_end))
    if snapped_start > snapped_end:
        options: list[tuple[float, float]] = []
        earlier_start_index = bisect_right(starts, snapped_end) - 1
        if earlier_start_index >= 0:
            options.append((starts[earlier_start_index], snapped_end))
        later_end_index = bisect_left(ends, snapped_start)
        if later_end_index < len(ends):
            options.append((snapped_start, ends[later_end_index]))
        if not options:
            reason = "no ordered transcript boundaries for candidate"
            details = {
                "candidate_start": candidate.start_seconds,
                "candidate_end": candidate.end_seconds,
                "snapped_start": snapped_start,
                "snapped_end": snapped_end,
            }
            if on_rejected:
                on_rejected(reason, details)
            if on_diagnostic:
                on_diagnostic({**details, "status": "rejected", "reason": reason})
            return None
        snapped_start, snapped_end = min(
            options,
            key=lambda pair: abs(pair[0] - target_start) + abs(pair[1] - target_end),
        )
    configured_padding = max(0.0, padding)
    min_padding = max(0.0, min_padding)
    active_padding = max(configured_padding, min_padding)
    original_snapped_start, original_snapped_end = snapped_start, snapped_end
    snapped_start, snapped_end = _fit_length_range(
        snapped_start, snapped_end, starts, ends, duration_limit, min_len, max_len, active_padding,
    )
    start, end = _padded_bounds(snapped_start, snapped_end, duration_limit, active_padding)
    if end - start > max_len and active_padding > min_padding:
        active_padding = min_padding
        snapped_start, snapped_end = _fit_length_range(
            original_snapped_start, original_snapped_end,
            starts, ends, duration_limit, min_len, max_len, active_padding,
        )
        start, end = _padded_bounds(snapped_start, snapped_end, duration_limit, active_padding)
    start = round(start, 3)
    end = round(end, 3)
    duration = round(end - start, 3)
    if duration < min_len or duration > max_len or end <= start:
        rule = (
            f"duration {duration:.3f}s is below min_len {min_len:.3f}s"
            if duration < min_len
            else f"duration {duration:.3f}s exceeds max_len {max_len:.3f}s"
            if duration > max_len
            else "snapped end is not after snapped start"
        )
        details = {
            "candidate_start": candidate.start_seconds,
            "candidate_end": candidate.end_seconds,
            "snapped_start": snapped_start,
            "snapped_end": snapped_end,
            "final_start": start,
            "final_end": end,
            "duration": duration,
            "min_len": min_len,
            "max_len": max_len,
            "padding": active_padding,
        }
        if on_rejected:
            on_rejected(rule, details)
        if on_diagnostic:
            on_diagnostic({**details, "status": "rejected", "reason": rule})
        return None
    if on_diagnostic:
        on_diagnostic({
            "candidate_start": candidate.start_seconds,
            "candidate_end": candidate.end_seconds,
            "snapped_start": snapped_start,
            "snapped_end": snapped_end,
            "final_start": start,
            "final_end": end,
            "duration": duration,
            "min_len": min_len,
            "max_len": max_len,
            "padding": active_padding,
            "status": "accepted",
            "reason": None,
        })
    excerpt = " ".join(
        segment.text.strip()
        for segment in transcript.segments
        if segment.end >= start and segment.start <= end
    ).strip()
    identifier = hashlib.sha1(f"{video_id}:{start:.3f}:{end:.3f}".encode("utf-8")).hexdigest()[:12]
    return Clip(
        id=identifier,
        video_id=video_id,
        start_seconds=start,
        end_seconds=end,
        start_hms=format_timestamp(start),
        end_hms=format_timestamp(end),
        duration=duration,
        score=candidate.score,
        title=candidate.title,
        hook=candidate.hook,
        reason=candidate.reason,
        transcript_excerpt=candidate.transcript_excerpt or excerpt,
        url_with_timestamp=timestamp_url(source_url, video_id, start),
    )


def _fit_length_range(
    snapped_start: float,
    snapped_end: float,
    starts: list[float],
    ends: list[float],
    video_duration: float,
    min_len: float,
    max_len: float,
    padding: float,
) -> tuple[float, float]:
    """Adjust only to transcript boundaries when padding puts a clip out of range."""
    current_start, current_end = _padded_bounds(snapped_start, snapped_end, video_duration, padding)
    current_duration = current_end - current_start
    if min_len <= current_duration <= max_len:
        return snapped_start, snapped_end

    if current_duration > max_len:
        first_start = bisect_left(starts, snapped_start)
        last_start = bisect_right(starts, snapped_start + current_duration - min_len)
        best: tuple[tuple[float, float, float], float, float] | None = None
        for start_boundary in starts[first_start:last_start]:
            final_start, _ = _padded_bounds(start_boundary, start_boundary, video_duration, padding)
            latest_end = min(snapped_end, final_start + max_len - padding)
            end_index = bisect_right(ends, latest_end) - 1
            if end_index < 0:
                continue
            end_boundary = ends[end_index]
            if end_boundary < snapped_start or end_boundary < start_boundary:
                continue
            final_start, final_end = _padded_bounds(start_boundary, end_boundary, video_duration, padding)
            duration = final_end - final_start
            if min_len <= duration <= max_len:
                shift = (start_boundary - snapped_start) + (snapped_end - end_boundary)
                key = (shift, start_boundary - snapped_start, snapped_end - end_boundary)
                if best is None or key < best[0]:
                    best = (key, start_boundary, end_boundary)
        if best is not None:
            return best[1], best[2]
    else:
        first_start = bisect_left(starts, snapped_start - max_len)
        last_start = bisect_right(starts, snapped_start)
        best = None
        for start_boundary in reversed(starts[first_start:last_start]):
            start_shift = snapped_start - start_boundary
            if best is not None and start_shift > best[0][0]:
                break
            final_start, _ = _padded_bounds(start_boundary, start_boundary, video_duration, padding)
            earliest_end = max(snapped_end, final_start + min_len - padding)
            end_index = bisect_left(ends, earliest_end)
            if end_index >= len(ends):
                continue
            end_boundary = ends[end_index]
            if end_boundary < snapped_end or end_boundary < start_boundary:
                continue
            final_start, final_end = _padded_bounds(start_boundary, end_boundary, video_duration, padding)
            duration = final_end - final_start
            if min_len <= duration <= max_len:
                end_shift = end_boundary - snapped_end
                key = (start_shift + end_shift, start_shift, end_shift)
                if best is None or key < best[0]:
                    best = (key, start_boundary, end_boundary)
        if best is not None:
            return best[1], best[2]

    return snapped_start, snapped_end


def _padded_bounds(start: float, end: float, duration: float, padding: float) -> tuple[float, float]:
    return max(0.0, start - padding), min(duration, end + padding)


def _boundaries(segments: list[Segment]) -> tuple[list[float], list[float]]:
    starts: list[float] = []
    ends: list[float] = []
    for segment in segments:
        if segment.words:
            starts.extend(word.start for word in segment.words)
            ends.extend(word.end for word in segment.words)
        else:
            starts.append(segment.start)
            ends.append(segment.end)
    return starts, ends


def timestamp_url(source_url: str | None, video_id: str, start_seconds: float) -> str | None:
    """Create a YouTube timestamp deep link; return None for unknown formats."""
    if not source_url:
        return None
    parsed = urlparse(source_url)
    host = parsed.netloc.casefold().removeprefix("www.")
    youtube_hosts = {"youtube.com", "m.youtube.com", "youtu.be"}
    if host not in youtube_hosts:
        return None
    resolved_id = video_id
    if host == "youtu.be" and parsed.path.strip("/"):
        resolved_id = parsed.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com") and parsed.path == "/watch":
        resolved_id = parse_qs(parsed.query).get("v", [video_id])[0]
    return f"https://youtu.be/{resolved_id}?t={int(start_seconds)}"


def _candidate_boundaries(segment: Segment) -> tuple[list[Word], list[Word]]:
    return segment.words, segment.words