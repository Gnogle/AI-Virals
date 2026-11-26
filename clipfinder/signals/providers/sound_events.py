"""Optional, bounded-memory YAMNet inference for laughter and applause events."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Callable
from urllib.request import urlopen

import numpy as np

from clipfinder.audio import require_ffmpeg
from clipfinder.models import SignalTrack, SignalValue
from clipfinder.paths import application_model_dir
from clipfinder.progress import check_cancelled, report_progress
from clipfinder.subprocess_utils import no_console_options

YAMNET_MODEL_URL = (
    "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/"
    "ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf/yamnet.onnx"
)
YAMNET_MODEL_SHA256 = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"
YAMNET_MODEL_LICENSE = "Apache-2.0"
YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/"
    "c14bf9ad91962cf189f9f58db2132c06247fcd53/research/audioset/yamnet/yamnet_class_map.csv"
)
YAMNET_CLASS_MAP_SHA256 = "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"
YAMNET_PATCH_SAMPLES = 15_360
YAMNET_HOP_SAMPLES = 7_680
YAMNET_SAMPLE_RATE = 16_000
YAMNET_BATCH_FRAMES = 32
PCM_CHUNK_SECONDS = 5


class YamnetSoundEventsProvider:
    """Produce normalized laughter and applause/cheering tracks with ONNX CPU."""

    name = "sound_events"
    requires = ("optional onnxruntime", "downloaded YAMNet model", "ffmpeg")

    def compute(self, context: Any, cancel_event=None) -> list[SignalTrack]:
        settings = context.settings.get("audio", {}).get("sound_events", {})
        model_dir = Path(settings.get("model_dir") or application_model_dir())
        model_path = model_dir / "yamnet.onnx"
        class_map_path = model_dir / "yamnet_class_map.csv"
        if not model_path.is_file():
            return _unavailable_tracks(context.grid_sec, "YAMNet model is missing; run `python clipfinder.py signals-fetch-model yamnet`.")
        if not class_map_path.is_file():
            return _unavailable_tracks(context.grid_sec, "YAMNet class map is missing; run `python clipfinder.py signals-fetch-model yamnet`.")
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as error:
            context.warnings.append({
                "stage": "signals",
                "level": "warning",
                "message": f"YAMNet sound events need optional onnxruntime; install with `python -m pip install onnxruntime` ({error}).",
            })
            return _unavailable_tracks(context.grid_sec, "onnxruntime is not installed; run `python -m pip install onnxruntime`.")

        model_hash = _sha256_file(model_path)
        if model_hash != YAMNET_MODEL_SHA256:
            return _unavailable_tracks(context.grid_sec, "YAMNet model SHA-256 does not match the pinned model.")
        if _sha256_file(class_map_path) != YAMNET_CLASS_MAP_SHA256:
            return _unavailable_tracks(context.grid_sec, "YAMNet class-map SHA-256 does not match the pinned file.")
        labels = _read_class_map(class_map_path)
        settings_laughter = settings.get("laughter_classes", ["Laughter", "Baby laughter", "Belly laugh"])
        settings_applause = settings.get("applause_cheer_classes", ["Applause", "Clapping", "Cheering", "Crowd"])
        laughter_indices = _class_indices(labels, settings_laughter)
        applause_indices = _class_indices(labels, settings_applause)
        low = float(settings.get("low_threshold", 0.1))
        high = float(settings.get("high_threshold", 0.5))
        smoothing_sec = float(settings.get("smoothing_sec", 1.0))
        if high <= low or smoothing_sec < 0:
            raise ValueError("sound-event high_threshold must exceed low_threshold and smoothing_sec cannot be negative")

        audio_path = Path(context.audio_path)
        media_duration = float(context.duration)
        range_start = max(0.0, float(getattr(context, "range_start_seconds", 0.0) or 0.0))
        range_end = min(media_duration, float(getattr(context, "range_end_seconds", None) or media_duration))
        if range_end <= range_start:
            raise ValueError("sound-event range end must be greater than range start")
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        laughter_scores: list[float] = []
        applause_scores: list[float] = []
        frames = 0
        for scores in _iter_yamnet_scores(
            audio_path, session, input_name, range_start, range_end - range_start, cancel_event,
        ):
            check_cancelled(cancel_event)
            laughter_scores.append(float(np.max(scores[laughter_indices])))
            applause_scores.append(float(np.max(scores[applause_indices])))
            frames += 1
            if frames % 128 == 0:
                report_progress(
                    context.on_progress, "signals",
                    min(99, round(100 * frames * YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE / max(range_end - range_start, 1))),
                    f"Scored {frames} YAMNet frames",
                )
        if not laughter_scores:
            raise RuntimeError("YAMNet inference produced no frames for the requested audio range")
        frame_values = [
            _normalise_scores(laughter_scores, low, high, smoothing_sec),
            _normalise_scores(applause_scores, low, high, smoothing_sec),
        ]
        names = ("laughter", "applause_cheer")
        output: list[SignalTrack] = []
        for name, values in zip(names, frame_values):
            observations = [
                SignalValue(
                    start_seconds=range_start + index * YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE,
                    end_seconds=min(
                        range_end,
                        range_start + index * YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE
                        + YAMNET_PATCH_SAMPLES / YAMNET_SAMPLE_RATE,
                    ),
                    value=value,
                    native_bucket_sec=YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE,
                    native_start_seconds=range_start + index * YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE,
                    native_end_seconds=min(
                        range_end,
                        range_start + index * YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE
                        + YAMNET_PATCH_SAMPLES / YAMNET_SAMPLE_RATE,
                    ),
                )
                for index, value in enumerate(values)
            ]
            output.append(SignalTrack(
                name=name,
                source="yamnet_onnx",
                native_resolution_sec=YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE,
                grid_sec=context.grid_sec,
                values=observations,
                confidence=0.8,
                available=True,
                role="positive",
            ))
        report_progress(context.on_progress, "signals", 100, "YAMNet sound-event tracks ready")
        return output


def fetch_yamnet_model(
    yes: bool = False,
    model_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
    on_progress: Callable[[int, str], None] | None = None,
    cancel_event=None,
) -> Path | None:
    """Download pinned model assets, verify hashes, then ask before installation."""
    destination_dir = model_dir or application_model_dir()
    destination_dir.mkdir(parents=True, exist_ok=True)
    assets = (
        ("yamnet.onnx", YAMNET_MODEL_URL, YAMNET_MODEL_SHA256, YAMNET_MODEL_LICENSE),
        ("yamnet_class_map.csv", YAMNET_CLASS_MAP_URL, YAMNET_CLASS_MAP_SHA256, "Apache-2.0 (TensorFlow Models repository)"),
    )
    staged: list[tuple[Path, Path, str, str]] = []
    temporary_paths: list[Path] = []
    try:
        for asset_index, (filename, url, expected_hash, license_name) in enumerate(assets):
            check_cancelled(cancel_event)
            destination = destination_dir / filename
            temporary = destination.with_suffix(destination.suffix + ".download")
            temporary_paths.append(temporary)
            digest = hashlib.sha256()
            with urlopen(url, timeout=90) as response, temporary.open("wb") as output:
                total_size = int(getattr(response, "headers", {}).get("Content-Length", 0) or 0)
                downloaded = 0
                while block := response.read(1024 * 1024):
                    check_cancelled(cancel_event)
                    output.write(block)
                    digest.update(block)
                    downloaded += len(block)
                    if on_progress:
                        fraction = downloaded / total_size if total_size else 0
                        on_progress(
                            min(95, round(95 * (asset_index + fraction) / len(assets))),
                            f"Downloading {filename} ({downloaded:,} bytes)",
                        )
            actual_hash = digest.hexdigest()
            if actual_hash != expected_hash:
                temporary.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}")
            staged.append((temporary, destination, url, license_name))
        total_bytes = sum(path.stat().st_size for path, *_ in staged)
        print(f"YAMNet model and class map: {total_bytes:,} bytes (model: {staged[0][0].stat().st_size:,} bytes)")
        print(f"Model source: {YAMNET_MODEL_URL}")
        print(f"Model license: {YAMNET_MODEL_LICENSE}; original Google release: Apache-2.0")
        print(f"Class-map source: {YAMNET_CLASS_MAP_URL}")
        print("Class-map license: Apache-2.0 (TensorFlow Models); AudioSet ontology: CC BY-SA 4.0")
        check_cancelled(cancel_event)
        if not yes and input_fn("Install verified model assets? [y/N] ").strip().casefold() not in {"y", "yes"}:
            return None
        for temporary, destination, _url, _license in staged:
            check_cancelled(cancel_event)
            os.replace(temporary, destination)
        if on_progress:
            on_progress(100, "YAMNet model and class map installed")
        return destination_dir / "yamnet.onnx"
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


def _iter_yamnet_scores(audio_path: Path, session: Any, input_name: str, start: float, duration: float, cancel_event):
    """Yield score rows from bounded waveform batches, retaining only one hop."""
    required_samples = YAMNET_PATCH_SAMPLES + (YAMNET_BATCH_FRAMES - 1) * YAMNET_HOP_SAMPLES
    consume_samples = YAMNET_BATCH_FRAMES * YAMNET_HOP_SAMPLES
    buffer = np.empty(0, dtype=np.float32)
    frame_index = 0
    for block in _iter_float_pcm(audio_path, start, duration, cancel_event):
        buffer = np.concatenate((buffer, block)) if len(buffer) else block
        while len(buffer) >= required_samples:
            check_cancelled(cancel_event)
            scores = session.run(None, {input_name: buffer[:required_samples]})[0]
            if scores.shape[0] < YAMNET_BATCH_FRAMES:
                raise RuntimeError(f"YAMNet returned {scores.shape[0]} frames for a {YAMNET_BATCH_FRAMES}-frame batch")
            for row in scores[:YAMNET_BATCH_FRAMES]:
                yield row
            frame_index += YAMNET_BATCH_FRAMES
            buffer = buffer[consume_samples:]
    check_cancelled(cancel_event)
    if len(buffer) >= YAMNET_PATCH_SAMPLES:
        valid_frames = 1 + (len(buffer) - YAMNET_PATCH_SAMPLES) // YAMNET_HOP_SAMPLES
        scores = session.run(None, {input_name: buffer})[0]
        for row in scores[:valid_frames]:
            yield row


def _iter_float_pcm(audio_path: Path, start: float, duration: float, cancel_event):
    """Yield bounded mono 16 kHz float PCM blocks from ffmpeg."""
    executable = require_ffmpeg()
    command = [
        str(executable), "-v", "error",
        *( ["-ss", f"{start:.3f}"] if start > 0 else [] ),
        "-i", str(audio_path), "-t", f"{duration:.3f}", "-vn", "-ac", "1",
        "-ar", str(YAMNET_SAMPLE_RATE), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, **no_console_options(),
    )
    completed = False
    try:
        if process.stdout is None:
            raise RuntimeError("ffmpeg did not provide a PCM output pipe")
        block_bytes = YAMNET_SAMPLE_RATE * 4 * PCM_CHUNK_SECONDS
        while block := process.stdout.read(block_bytes):
            check_cancelled(cancel_event)
            byte_length = len(block) - len(block) % 4
            if byte_length:
                yield np.frombuffer(block[:byte_length], dtype="<f4").copy()
        return_code = process.wait()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        completed = True
        if return_code:
            raise RuntimeError(f"ffmpeg YAMNet audio decode failed ({return_code}): {stderr.strip() or 'no detail'}")
    finally:
        if not completed:
            process.kill()
            process.wait()
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()


def _normalise_scores(values: list[float], low: float, high: float, smoothing_sec: float) -> list[float]:
    radius = max(0, round(smoothing_sec / (YAMNET_HOP_SAMPLES / YAMNET_SAMPLE_RATE) / 2))
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        average = math.fsum(values[start:end]) / (end - start)
        smoothed.append(min(1.0, max(0.0, (average - low) / (high - low))))
    return smoothed


def _read_class_map(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return {row["display_name"]: int(row["index"]) for row in csv.DictReader(file)}


def _class_indices(class_map: dict[str, int], class_names: list[str]) -> list[int]:
    missing = sorted(set(class_names) - class_map.keys())
    if missing:
        raise ValueError(f"Unknown YAMNet class name(s): {', '.join(missing)}")
    if not class_names:
        raise ValueError("YAMNet event class lists cannot be empty")
    return [class_map[name] for name in class_names]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _unavailable_tracks(grid_sec: float, reason: str) -> list[SignalTrack]:
    return [
        SignalTrack(
            name=name, source="yamnet_onnx", native_resolution_sec=0.48, grid_sec=grid_sec,
            confidence=0, available=False, reason=reason, role="positive",
        )
        for name in ("laughter", "applause_cheer")
    ]