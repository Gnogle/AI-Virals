"""Streaming CPU audio-energy signals and transcript-derived speech signals."""

from __future__ import annotations

import math
import queue
import statistics
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from clipfinder.audio import probe_duration, require_ffmpeg
from clipfinder.models import Segment, SignalTrack, SignalValue, Transcript
from clipfinder.progress import AnalysisCancelled, check_cancelled, report_progress
from clipfinder.signals.audio_constants import (
    DEAD_AIR_MIN_DYNAMIC_RANGE_DB,
    DEAD_AIR_ABSOLUTE_FLOOR_DB,
    ENERGY_DB_FLOOR,
    ENERGY_SURGE_IGNORE_DB,
    ENERGY_SURGE_RANGE_DB,
    PAUSE_DENSITY_WINDOW_SEC,
    SPEECH_SURGE_BASELINE_RATIO,
    SPEECH_SURGE_FULL_SCALE_RATIO,
    SPEECH_WINDOW_SEC,
)
from clipfinder.subprocess_utils import no_console_options

SAMPLE_RATE = 16_000
READ_CHUNK_SECONDS = 5
_READER_DONE = object()


class AudioEnergyProvider:
    """Decode one PCM stream and produce normalized loudness/dead-air tracks."""

    name = "audio_energy"
    requires = ("ffmpeg", "ffprobe", "prepared audio file")

    def compute(self, context: Any, cancel_event=None) -> list[SignalTrack]:
        audio_path = Path(context.audio_path)
        duration = probe_duration(audio_path)
        start = max(0.0, float(getattr(context, "range_start_seconds", 0.0) or 0.0))
        range_end = getattr(context, "range_end_seconds", None)
        end = min(
            duration,
            duration if range_end is None else float(range_end),
        )
        if end <= start:
            raise ValueError("audio range end must be greater than range start")
        decode_duration = end - start
        levels = decode_rms_db(
            audio_path, decode_duration, context.on_progress, cancel_event,
            seek_start_seconds=start,
            duration_limit_seconds=decode_duration,
        )
        if not levels:
            raise RuntimeError("ffmpeg decoded no audio samples")
        audio_settings = context.settings.get("audio") or {}
        tracks = build_energy_tracks(
            levels,
            decode_duration,
            context.grid_sec,
            float(audio_settings.get("baseline_window_sec", 300)),
            float(audio_settings.get("dead_air_min_sec", 2.0)),
            float(audio_settings.get("dead_air_percentile", 15)),
        )
        if start:
            tracks = [
                track.model_copy(update={
                    "values": [item.model_copy(update={
                        "start_seconds": item.start_seconds + start,
                        "end_seconds": item.end_seconds + start,
                        "native_start_seconds": item.native_start_seconds + start
                        if item.native_start_seconds is not None else None,
                        "native_end_seconds": item.native_end_seconds + start
                        if item.native_end_seconds is not None else None,
                    }) for item in track.values]
                })
                for track in tracks
            ]
        return tracks


class SpeechRateProvider:
    """Build local speech-rate and pause-density tracks from transcript timing."""

    name = "speech_rate"
    requires = ("transcript timestamps",)

    def compute(self, context: Any, _cancel_event=None) -> list[SignalTrack]:
        transcript: Transcript | None = context.transcript
        if transcript is None:
            return [
                _unavailable_track("speech_rate", context.grid_sec, "No transcript is available yet."),
                _unavailable_track("pause_density", context.grid_sec, "No transcript is available yet."),
            ]
        segments = transcript.segments
        words = [word for segment in segments for word in segment.words if word.text.strip()]
        if words:
            return _word_speech_tracks(context.duration, context.grid_sec, words, context.settings)
        if segments:
            return _segment_speech_tracks(context.duration, context.grid_sec, segments, context.settings)
        return [_unavailable_track("speech_rate", context.grid_sec, "Transcript has no timed speech.")]


def decode_rms_db(
    audio_path: Path,
    duration: float,
    on_progress=None,
    cancel_event=None,
    chunk_seconds: int = READ_CHUNK_SECONDS,
    seek_start_seconds: float = 0.0,
    duration_limit_seconds: float | None = None,
) -> list[float]:
    """Decode mono 16 kHz PCM in bounded blocks and return one RMS dB value per second."""
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    executable = require_ffmpeg()
    command = [
        str(executable), "-v", "error",
        *( ["-ss", f"{seek_start_seconds:.3f}"] if seek_start_seconds > 0 else [] ),
        "-i", str(audio_path),
        *( ["-t", f"{duration_limit_seconds:.3f}"] if duration_limit_seconds is not None else [] ),
        "-vn", "-ac", "1",
        "-ar", str(SAMPLE_RATE), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        **no_console_options(),
    )
    if process.stdout is None:
        _stop_process(process)
        raise RuntimeError("ffmpeg did not provide a PCM output pipe")

    block_size = SAMPLE_RATE * 2 * chunk_seconds
    blocks: queue.Queue[bytes | object | BaseException] = queue.Queue(maxsize=2)
    stop_reader = threading.Event()

    def read_stdout() -> None:
        try:
            while not stop_reader.is_set():
                block = process.stdout.read(block_size)
                if not block:
                    break
                while not stop_reader.is_set():
                    try:
                        blocks.put(block, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as error:
            while not stop_reader.is_set():
                try:
                    blocks.put(error, timeout=0.1)
                    break
                except queue.Full:
                    continue
        finally:
            while not stop_reader.is_set():
                try:
                    blocks.put(_READER_DONE, timeout=0.1)
                    break
                except queue.Full:
                    continue

    reader = threading.Thread(target=read_stdout, name="clipfinder-ffmpeg-pcm", daemon=True)
    reader.start()
    bytes_per_second = SAMPLE_RATE * 2
    pending = bytearray()
    levels: list[float] = []
    completed = False
    try:
        while True:
            check_cancelled(cancel_event)
            try:
                item = blocks.get(timeout=0.1)
            except queue.Empty:
                if process.poll() is not None and not reader.is_alive():
                    break
                continue
            if item is _READER_DONE:
                break
            if isinstance(item, BaseException):
                raise RuntimeError(f"Could not read ffmpeg PCM output: {item}") from item
            pending.extend(item)
            while len(pending) >= bytes_per_second:
                pcm = np.frombuffer(pending, dtype="<i2", count=SAMPLE_RATE)
                levels.append(_rms_db(pcm))
                del pcm
                del pending[:bytes_per_second]
                report_progress(
                    on_progress,
                    "signals",
                    min(99, round(100 * len(levels) / max(duration, 1e-9))),
                    f"Decoded audio: {len(levels)}s / {duration:.0f}s",
                )
        if len(pending) >= 2:
            sample_count = len(pending) // 2
            levels.append(_rms_db(np.frombuffer(pending, dtype="<i2", count=sample_count)))
        return_code = process.wait()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        completed = True
        if return_code:
            raise RuntimeError(f"ffmpeg audio decode failed ({return_code}): {stderr.strip() or 'no detail'}")
        report_progress(on_progress, "signals", 100, "Audio decode complete")
        return levels
    except AnalysisCancelled:
        raise
    finally:
        stop_reader.set()
        if not completed:
            _stop_process(process)
        if process.stdout:
            process.stdout.close()
        reader.join(timeout=1.0)


def build_energy_tracks(
    levels_db: list[float],
    duration: float,
    grid_sec: float,
    baseline_window_sec: float,
    dead_air_min_sec: float,
    dead_air_percentile: float,
) -> list[SignalTrack]:
    """Normalize loudness against local median and mark sustained low-energy spans."""
    if not levels_db:
        raise ValueError("RMS levels cannot be empty")
    if baseline_window_sec <= 0 or dead_air_min_sec <= 0:
        raise ValueError("audio baseline window and dead-air minimum must be positive")
    if not 0 <= dead_air_percentile <= 100:
        raise ValueError("dead_air_percentile must be between 0 and 100")
    baseline = _rolling_medians(levels_db, baseline_window_sec)
    surges = [
        min(1.0, max(0.0, (level - local - ENERGY_SURGE_IGNORE_DB) / ENERGY_SURGE_RANGE_DB))
        for level, local in zip(levels_db, baseline)
    ]
    level_range = max(levels_db) - min(levels_db)
    threshold = float(np.percentile(np.asarray(levels_db), dead_air_percentile))
    if level_range >= DEAD_AIR_MIN_DYNAMIC_RANGE_DB:
        dead_mask = [level <= threshold for level in levels_db]
    else:
        dead_mask = [level <= DEAD_AIR_ABSOLUTE_FLOOR_DB for level in levels_db]
    minimum_samples = max(1, math.ceil(dead_air_min_sec))
    dead = [False] * len(dead_mask)
    index = 0
    while index < len(dead_mask):
        if not dead_mask[index]:
            index += 1
            continue
        end = index + 1
        while end < len(dead_mask) and dead_mask[end]:
            end += 1
        if end - index >= minimum_samples:
            dead[index:end] = [True] * (end - index)
        index = end
    count = math.ceil(duration)
    return [
        _track_from_seconds("loudness", "audio_energy", surges, count, duration, grid_sec, "positive"),
        _track_from_seconds("dead_air", "audio_energy", [float(item) for item in dead], count, duration, grid_sec, "negative"),
    ]


def _word_speech_tracks(duration: float, grid_sec: float, words: list[Any], settings: dict[str, Any]) -> list[SignalTrack]:
    audio_settings = settings.get("audio") or {}
    count = math.ceil(duration)
    starts = [0] * count
    ordered_words = sorted((word for word in words if 0 <= word.start < duration), key=lambda word: word.start)
    word_times = [float(word.start) for word in ordered_words]
    for start in word_times:
        starts[min(count - 1, int(start))] += 1
    rates = _trailing_window_rates(starts, SPEECH_WINDOW_SEC)
    rate_track = _surge_track(
        "speech_rate", "speech_rate", rates, duration, grid_sec,
        float(audio_settings.get("baseline_window_sec", 300)), 0.8, 1,
    )
    pause_gap = float(audio_settings.get("pause_gap_sec", 0.8))
    gaps = [0] * count
    pair_count = [0] * count
    for previous, current in zip(ordered_words, ordered_words[1:]):
        bucket = min(count - 1, int(current.start))
        pair_count[bucket] += 1
        if current.start - previous.end >= pause_gap:
            gaps[bucket] += 1
    pause_values = []
    radius = PAUSE_DENSITY_WINDOW_SEC
    for index in range(count):
        start = max(0, index - radius + 1)
        total = sum(pair_count[start:index + 1])
        pauses = sum(gaps[start:index + 1])
        pause_values.append(pauses / total if total else 0.0)
    pause_track = _track_from_seconds(
        "pause_density", "speech_rate", pause_values, count, duration, grid_sec, "context", 0.8,
    )
    return [rate_track, pause_track]


def _segment_speech_tracks(
    duration: float, grid_sec: float, segments: list[Segment], settings: dict[str, Any],
) -> list[SignalTrack]:
    audio_settings = settings.get("audio") or {}
    resolution = float(SPEECH_WINDOW_SEC)
    count = math.ceil(duration / resolution)
    character_rates = [0.0] * count
    for segment in segments:
        span = segment.end - segment.start
        if span <= 0:
            continue
        first = max(0, int(segment.start // resolution))
        last = min(count, math.ceil(segment.end / resolution))
        for bucket in range(first, last):
            overlap = max(0.0, min(segment.end, (bucket + 1) * resolution) - max(segment.start, bucket * resolution))
            if overlap:
                character_rates[bucket] += len(segment.text) * overlap / span / resolution
    baseline = _rolling_medians(character_rates, float(audio_settings.get("baseline_window_sec", 300)) / resolution)
    values = [_ratio_surge(rate, local) for rate, local in zip(character_rates, baseline)]
    track_values = [
        SignalValue(
            start_seconds=index * resolution,
            end_seconds=min(duration, (index + 1) * resolution),
            value=value,
            native_bucket_sec=resolution,
            native_start_seconds=index * resolution,
            native_end_seconds=min(duration, (index + 1) * resolution),
        )
        for index, value in enumerate(values)
    ]
    return [SignalTrack(
        name="speech_rate", source="speech_rate", native_resolution_sec=resolution,
        grid_sec=grid_sec, values=track_values, confidence=0.4, role="positive",
    ), _unavailable_track(
        "pause_density", grid_sec, "Pause density requires word-level timestamps.",
    )]


def _surge_track(
    name: str, source: str, rates: list[float], duration: float, grid_sec: float,
    baseline_window_sec: float, confidence: float, resolution: float,
) -> SignalTrack:
    baseline = _rolling_medians(rates, baseline_window_sec / resolution)
    values = [_ratio_surge(rate, local) for rate, local in zip(rates, baseline)]
    count = min(len(values), math.ceil(duration / resolution))
    track_values = [
        SignalValue(
            start_seconds=index * resolution,
            end_seconds=min(duration, (index + 1) * resolution),
            value=values[index],
            native_bucket_sec=resolution,
            native_start_seconds=index * resolution,
            native_end_seconds=min(duration, (index + 1) * resolution),
        )
        for index in range(count)
    ]
    return SignalTrack(
        name=name, source=source, native_resolution_sec=resolution, grid_sec=grid_sec,
        values=track_values, confidence=confidence, role="positive",
    )


def _track_from_seconds(
    name: str, source: str, values: list[float], count: int, duration: float,
    grid_sec: float, role: str, confidence: float = 1.0,
) -> SignalTrack:
    clipped = values[:count]
    track_values = [
        SignalValue(
            start_seconds=index,
            end_seconds=min(duration, index + 1),
            value=min(1.0, max(0.0, value)),
            native_bucket_sec=1,
            native_start_seconds=index,
            native_end_seconds=min(duration, index + 1),
        )
        for index, value in enumerate(clipped)
    ]
    return SignalTrack(
        name=name, source=source, native_resolution_sec=1, grid_sec=grid_sec,
        values=track_values, role=role, confidence=confidence,
    )


def _trailing_window_rates(counts: list[int], window_seconds: int) -> list[float]:
    rates = []
    for index in range(len(counts)):
        start = max(0, index - window_seconds + 1)
        elapsed = min(window_seconds, index + 1)
        rates.append(sum(counts[start:index + 1]) / elapsed)
    return rates


def _rolling_medians(values: list[float], window_seconds: float) -> list[float]:
    radius = max(1, round(window_seconds / 2))
    return [
        statistics.median(values[max(0, index - radius):min(len(values), index + radius + 1)])
        for index in range(len(values))
    ]


def _ratio_surge(value: float, baseline: float) -> float:
    if baseline <= 0:
        return 1.0 if value > 0 else 0.0
    ratio = value / baseline
    return min(1.0, max(0.0, (ratio - SPEECH_SURGE_BASELINE_RATIO) / (
        SPEECH_SURGE_FULL_SCALE_RATIO - SPEECH_SURGE_BASELINE_RATIO
    )))


def _rms_db(pcm: np.ndarray) -> float:
    normalized = pcm.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(normalized * normalized))) if normalized.size else 0.0
    return max(ENERGY_DB_FLOOR, 20 * math.log10(max(rms, 1e-6)))


def _unavailable_track(name: str, grid_sec: float, reason: str) -> SignalTrack:
    return SignalTrack(
        name=name, source="speech_rate", native_resolution_sec=0, grid_sec=grid_sec,
        confidence=0, available=False, reason=reason,
    )


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()