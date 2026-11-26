"""YouTube's relative per-video engagement heatmap provider."""

from __future__ import annotations

import statistics
from typing import Any

from clipfinder.models import SignalTrack, SignalValue
from clipfinder.progress import check_cancelled
from clipfinder.signals.tracks import detect_peaks, resample_track

HEATMAP_MIN_PEAK_PROMINENCE = 0.12
HEATMAP_MIN_PEAK_SEPARATION_SEC = 30.0


class YouTubeHeatmapProvider:
    name = "youtube_heatmap"
    requires = ("yt-dlp heatmap metadata",)

    def compute(self, context: Any, cancel_event=None) -> list[SignalTrack]:
        buckets = context.metadata.heatmap
        viewer = context.settings.get("viewer") or {}
        if not buckets:
            return [SignalTrack(
                name="viewer_heatmap",
                source=self.name,
                native_resolution_sec=0,
                grid_sec=context.grid_sec,
                available=False,
                confidence=0,
                reason="No yt-dlp viewer heatmap is available for this video.",
            )]

        values: list[SignalValue] = []
        clamped_count = 0
        widths: list[float] = []
        for index, bucket in enumerate(buckets):
            if index % 256 == 0:
                check_cancelled(cancel_event)
            if not isinstance(bucket, dict):
                continue
            try:
                start = float(bucket["start_time"])
                end = float(bucket["end_time"])
                value = float(bucket["value"])
            except (KeyError, TypeError, ValueError):
                continue
            if end <= start or end <= 0 or start >= context.duration:
                continue
            native_start = max(0.0, start)
            native_end = min(context.duration, end)
            clamped_value = min(1.0, max(0.0, value))
            clamped_count += int(clamped_value != value)
            width = end - start
            widths.append(width)
            values.append(SignalValue(
                start_seconds=native_start,
                end_seconds=native_end,
                value=clamped_value,
                native_bucket_sec=width,
                native_start_seconds=native_start,
                native_end_seconds=native_end,
            ))
        if not values:
            return [SignalTrack(
                name="viewer_heatmap",
                source=self.name,
                native_resolution_sec=0,
                grid_sec=context.grid_sec,
                available=False,
                confidence=0,
                reason="yt-dlp returned no valid viewer heatmap buckets.",
            )]

        native_resolution = statistics.median(widths)
        track = SignalTrack(
            name="viewer_heatmap",
            source=self.name,
            native_resolution_sec=native_resolution,
            grid_sec=context.grid_sec,
            values=sorted(values, key=lambda item: (item.start_seconds, item.end_seconds)),
            confidence=0.8 if clamped_count else 1.0,
        )
        if clamped_count:
            context.warnings.append({
                "stage": "signals",
                "level": "warning",
                "message": f"Clamped {clamped_count} out-of-range heatmap value(s) to 0..1.",
            })
        aligned = resample_track(track, context.duration, context.grid_sec)
        aligned.peaks = detect_peaks(
            aligned,
            float(viewer.get("baseline_window_sec", 600)),
            HEATMAP_MIN_PEAK_PROMINENCE,
            HEATMAP_MIN_PEAK_SEPARATION_SEC,
        )
        return [aligned]