"""Grid projection and compact peak summaries for signal tracks."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from clipfinder.models import SignalPeak, SignalTrack, SignalValue


@dataclass(frozen=True)
class TrackAlignment:
    best_lag_sec: float
    correlation_at_zero: float | None
    correlation_at_best: float | None
    sample_count_at_zero: int
    sample_count_at_best: int


def correlate_tracks(track_a: SignalTrack, track_b: SignalTrack, max_lag_sec: float) -> TrackAlignment:
    """Correlate tracks on their shared grid; positive lag means B follows A."""
    if max_lag_sec < 0:
        raise ValueError("max_lag_sec must not be negative")
    if not math.isclose(track_a.grid_sec, track_b.grid_sec, rel_tol=0, abs_tol=1e-6):
        raise ValueError("signal tracks must use the same grid duration")
    grid_sec = track_a.grid_sec
    max_steps = int(math.floor(max_lag_sec / grid_sec + 1e-9))
    values_a = {round(item.start_seconds / grid_sec): item.value for item in track_a.values}
    values_b = {round(item.start_seconds / grid_sec): item.value for item in track_b.values}

    def correlation(lag: int) -> tuple[float | None, int]:
        pairs = [(value, values_b[index + lag]) for index, value in values_a.items() if index + lag in values_b]
        if len(pairs) < 2:
            return None, len(pairs)
        first = [pair[0] for pair in pairs]
        second = [pair[1] for pair in pairs]
        mean_first = statistics.mean(first)
        mean_second = statistics.mean(second)
        centered_first = [value - mean_first for value in first]
        centered_second = [value - mean_second for value in second]
        denominator = math.sqrt(
            sum(value * value for value in centered_first)
            * sum(value * value for value in centered_second)
        )
        if denominator <= 1e-12:
            return None, len(pairs)
        coefficient = sum(a * b for a, b in zip(centered_first, centered_second)) / denominator
        return max(-1.0, min(1.0, coefficient)), len(pairs)

    zero_correlation, zero_count = correlation(0)
    measurements = [(lag, *correlation(lag)) for lag in range(-max_steps, max_steps + 1)]
    valid = [(lag, value, count) for lag, value, count in measurements if value is not None]
    if not valid:
        return TrackAlignment(0.0, zero_correlation, None, zero_count, 0)
    best_lag, best_correlation, best_count = min(
        valid,
        key=lambda item: (-item[1], abs(item[0]), item[0]),
    )
    return TrackAlignment(
        best_lag_sec=best_lag * grid_sec,
        correlation_at_zero=zero_correlation,
        correlation_at_best=best_correlation,
        sample_count_at_zero=zero_count,
        sample_count_at_best=best_count,
    )


def resample_track(track: SignalTrack, duration: float, grid_sec: float) -> SignalTrack:
    """Project observations onto the common grid without interpolating gaps.

    A coarse source bucket contributes its value to each overlapping grid cell,
    while retaining the original bucket width and boundaries on every cell.
    """
    if grid_sec <= 0:
        raise ValueError("Signal grid duration must be positive")
    if not track.available or duration <= 0:
        return track.model_copy(update={"grid_sec": grid_sec, "values": []})
    count = math.ceil(duration / grid_sec)
    ordered = sorted(track.values, key=lambda item: (item.start_seconds, item.end_seconds))
    values: list[SignalValue] = []
    cursor = 0
    for index in range(count):
        start = index * grid_sec
        end = min(duration, (index + 1) * grid_sec)
        while cursor < len(ordered) and ordered[cursor].end_seconds <= start:
            cursor += 1
        overlaps = []
        position = cursor
        while position < len(ordered) and ordered[position].start_seconds < end:
            item = ordered[position]
            overlap = max(0.0, min(end, item.end_seconds) - max(start, item.start_seconds))
            if overlap:
                overlaps.append((item, overlap))
            position += 1
        if not overlaps:
            continue
        covered = sum(overlap for _, overlap in overlaps)
        value = sum(item.value * overlap for item, overlap in overlaps) / covered
        native = max(item.native_bucket_sec for item, _ in overlaps)
        native_start = min(
            item.native_start_seconds if item.native_start_seconds is not None else item.start_seconds
            for item, _ in overlaps
        )
        native_end = max(
            item.native_end_seconds if item.native_end_seconds is not None else item.end_seconds
            for item, _ in overlaps
        )
        values.append(SignalValue(
            start_seconds=start,
            end_seconds=end,
            value=min(1.0, max(0.0, value)),
            native_bucket_sec=native,
            native_start_seconds=native_start,
            native_end_seconds=native_end,
        ))
    native_resolution = track.native_resolution_sec or max(
        (item.native_bucket_sec for item in ordered), default=0.0,
    )
    return track.model_copy(update={
        "grid_sec": grid_sec,
        "native_resolution_sec": native_resolution,
        "values": values,
    })


def detect_peaks(
    track: SignalTrack,
    baseline_window_sec: float,
    minimum_prominence: float,
    minimum_separation_sec: float,
) -> list[SignalPeak]:
    """Find separated local maxima using a rolling-median baseline.

    Prominence is the positive local contrast ``max(0, peak - baseline)``.
    """
    values = track.values
    if not track.available or len(values) < 3:
        return []
    radius = max(1, round(baseline_window_sec / track.grid_sec / 2))
    segment_starts = [0] * len(values)
    segment_start = 0
    for index in range(len(values)):
        if index and values[index - 1].end_seconds < values[index].start_seconds - 1e-6:
            segment_start = index
        segment_starts[index] = segment_start
    segment_ends = [len(values)] * len(values)
    segment_end = len(values)
    for index in range(len(values) - 1, -1, -1):
        if index + 1 < len(values) and values[index].end_seconds < values[index + 1].start_seconds - 1e-6:
            segment_end = index + 1
        segment_ends[index] = segment_end
    candidates: list[SignalPeak] = []
    for index in range(len(values)):
        current = values[index]
        left = max(segment_starts[index], index - radius)
        right = min(segment_ends[index], index + radius + 1)
        neighborhood = [values[pos].value for pos in range(left, right)]
        if not neighborhood:
            continue
        neighborhood.sort()
        midpoint = len(neighborhood) // 2
        baseline = (
            neighborhood[midpoint]
            if len(neighborhood) % 2
            else (neighborhood[midpoint - 1] + neighborhood[midpoint]) / 2
        )
        prominence = max(0.0, current.value - baseline)
        previous = (
            values[index - 1].value
            if index and values[index - 1].end_seconds >= current.start_seconds - 1e-6 else -1.0
        )
        following = (
            values[index + 1].value
            if index + 1 < len(values) and values[index + 1].start_seconds <= current.end_seconds + 1e-6
            else -1.0
        )
        if current.value < previous or current.value < following or prominence < minimum_prominence:
            continue
        native_start = current.native_start_seconds
        native_end = current.native_end_seconds
        candidates.append(SignalPeak(
            start_seconds=current.start_seconds,
            end_seconds=current.end_seconds,
            value=current.value,
            prominence=min(1.0, prominence),
            native_start_seconds=current.start_seconds if native_start is None else native_start,
            native_end_seconds=current.end_seconds if native_end is None else native_end,
        ))
    selected: list[SignalPeak] = []
    for peak in sorted(candidates, key=lambda item: (-item.prominence, item.start_seconds)):
        duplicate_native_bucket = lambda existing: (
            abs(peak.native_start_seconds - existing.native_start_seconds) < 1e-6
            and abs(peak.native_end_seconds - existing.native_end_seconds) < 1e-6
        )
        if all(
            not duplicate_native_bucket(existing)
            and abs(peak.start_seconds - existing.start_seconds) >= minimum_separation_sec
            for existing in selected
        ):
            selected.append(peak)
    return sorted(selected, key=lambda item: item.start_seconds)