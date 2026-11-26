"""Fail-soft orchestration for opt-in viewer-signal providers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from clipfinder.models import SignalTrack, SourceMetadata, Transcript
from clipfinder.progress import AnalysisCancelled, ProgressCallback, check_cancelled, report_progress
from clipfinder.signals.cache import SignalCache
from clipfinder.signals.registry import SignalProvider, create_signal_provider
from clipfinder.signals.tracks import resample_track
from clipfinder.warnings import make_stage_warning


@dataclass
class SignalRunContext:
    metadata: SourceMetadata
    source: str
    duration: float
    settings: dict[str, Any]
    grid_sec: float
    cache_dir: Path
    downloader: Any
    on_progress: ProgressCallback | None
    warnings: list[dict[str, str]]
    audio_path: Path | None
    transcript: Transcript | None
    range_start_seconds: float
    range_end_seconds: float | None


def source_fingerprint(source: str, metadata: SourceMetadata) -> str:
    path = Path(source).expanduser()
    try:
        stat = path.stat()
    except OSError:
        material = f"{metadata.video_id}\0{metadata.duration}\0{metadata.webpage_url or source}"
    else:
        material = f"{metadata.video_id}\0{metadata.duration}\0{stat.st_size}\0{stat.st_mtime_ns}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def run_signal_stage(
    metadata: SourceMetadata,
    source: str,
    settings: dict[str, Any],
    cache_dir: Path,
    downloader: Any,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    audio_path: Path | None = None,
    transcript: Transcript | None = None,
    range_start_seconds: float = 0.0,
    range_end_seconds: float | None = None,
) -> tuple[list[SignalTrack], list[dict[str, str]]]:
    """Compute/cache configured aggregate tracks; provider failures stay optional."""
    from clipfinder.signals.providers.chat import ChatImportProvider, YouTubeChatReplayProvider
    from clipfinder.signals.providers.heatmap import YouTubeHeatmapProvider

    _register_defaults(ChatImportProvider, YouTubeChatReplayProvider, YouTubeHeatmapProvider)
    viewer = settings.get("viewer") or {}
    requested: list[str] = []
    if settings.get("enabled") and viewer.get("enabled", True):
        if viewer.get("heatmap", True):
            requested.append("youtube_heatmap")
        if viewer.get("chat_replay", True):
            requested.append("youtube_chat_replay")
        if viewer.get("chat_log_path"):
            requested.append("chat_import")
    fingerprint = source_fingerprint(source, metadata)
    cache = SignalCache(cache_dir / "signals.json", metadata.video_id, fingerprint)
    tracks: list[SignalTrack] = []
    warnings: list[dict[str, str]] = []
    context = SignalRunContext(
        metadata=metadata,
        source=source,
        duration=metadata.duration,
        settings=settings,
        grid_sec=float(settings.get("grid_sec", 1)),
        cache_dir=cache_dir,
        downloader=downloader,
        on_progress=on_progress,
        warnings=warnings,
        audio_path=audio_path,
        transcript=transcript,
        range_start_seconds=range_start_seconds,
        range_end_seconds=range_end_seconds,
    )
    for index, name in enumerate(requested):
        check_cancelled(cancel_event)
        provider: SignalProvider = create_signal_provider(name)
        provider_settings = {"viewer": viewer, "grid_sec": context.grid_sec}
        signature = cache.signature(name, provider_settings, metadata.video_id, fingerprint)
        cached = cache.load(name, signature)
        if cached is not None:
            tracks.extend(cached)
            warnings.extend(cache.load_warnings(name))
            for track in cached:
                if not track.available and track.reason:
                    warnings.append(make_stage_warning("signals", track.reason, "info"))
            report_progress(on_progress, "signals", round(100 * (index + 1) / len(requested)), f"Loaded {name} cache")
            continue
        report_progress(on_progress, "signals", round(100 * index / max(1, len(requested))), f"Collecting {name}")
        warning_count = len(warnings)
        try:
            provider_tracks = provider.compute(context, cancel_event)
            check_cancelled(cancel_event)
            aligned = [resample_track(track, context.duration, context.grid_sec) for track in provider_tracks]
            cache.store(name, signature, aligned, warnings[warning_count:])
            tracks.extend(aligned)
            for track in aligned:
                if not track.available and track.reason:
                    warnings.append(make_stage_warning("signals", track.reason, "info"))
        except AnalysisCancelled:
            raise
        except Exception as error:
            warnings.append(make_stage_warning("signals", f"{name} unavailable: {error}"))
        report_progress(on_progress, "signals", round(100 * (index + 1) / len(requested)), f"Finished {name}")
    audio_settings = settings.get("audio") or {}
    if settings.get("enabled") and audio_settings.get("enabled", False):
        tracks.extend(_run_audio_providers(context, cache, fingerprint, audio_settings, cancel_event))
    warnings.extend(cache.warnings)
    if not requested:
        report_progress(on_progress, "signals", 100, "No viewer signal providers are enabled")
    return tracks, warnings


def _run_audio_providers(
    context: SignalRunContext,
    cache: SignalCache,
    fingerprint: str,
    settings: dict[str, Any],
    cancel_event: Event | None,
) -> list[SignalTrack]:
    from clipfinder.signals.providers.audio import AudioEnergyProvider, SpeechRateProvider

    track_settings: dict[str, dict[str, Any]] = {}
    if settings.get("loudness", True):
        track_settings["loudness"] = {
            "grid_sec": context.grid_sec,
            "baseline_window_sec": settings.get("baseline_window_sec", 300),
            "range_start_seconds": context.range_start_seconds,
            "range_end_seconds": context.range_end_seconds,
        }
    if settings.get("silence", True):
        track_settings["dead_air"] = {
            "grid_sec": context.grid_sec,
            "dead_air_min_sec": settings.get("dead_air_min_sec", 2.0),
            "dead_air_percentile": settings.get("dead_air_percentile", 15),
            "range_start_seconds": context.range_start_seconds,
            "range_end_seconds": context.range_end_seconds,
        }
    if settings.get("speech_rate", True):
        transcript_payload = context.transcript.model_dump_json().encode("utf-8") if context.transcript else b"no-transcript"
        track_settings["speech_rate"] = {
            "grid_sec": context.grid_sec,
            "baseline_window_sec": settings.get("baseline_window_sec", 300),
            "pause_gap_sec": settings.get("pause_gap_sec", 0.8),
            "transcript_fingerprint": hashlib.sha256(transcript_payload).hexdigest(),
        }
    sound_events = settings.get("sound_events") or {}
    if sound_events.get("enabled", False):
        from clipfinder.signals.providers.sound_events import _sha256_file
        from clipfinder.paths import application_model_dir

        model_dir = Path(sound_events.get("model_dir") or application_model_dir())
        model_path = model_dir / "yamnet.onnx"
        class_map_path = model_dir / "yamnet_class_map.csv"
        model_hash = _sha256_file(model_path) if model_path.is_file() else None
        class_map_hash = _sha256_file(class_map_path) if class_map_path.is_file() else None
        track_settings["sound_events"] = {
            "grid_sec": context.grid_sec,
            "model_sha256": model_hash,
            "class_map_sha256": class_map_hash,
            "laughter_classes": sound_events.get("laughter_classes", []),
            "applause_cheer_classes": sound_events.get("applause_cheer_classes", []),
            "low_threshold": sound_events.get("low_threshold", 0.1),
            "high_threshold": sound_events.get("high_threshold", 0.5),
            "smoothing_sec": sound_events.get("smoothing_sec", 1.0),
            "range_start_seconds": context.range_start_seconds,
            "range_end_seconds": context.range_end_seconds,
        }
    if not track_settings:
        return []

    tracks: dict[str, SignalTrack] = {}
    signatures: dict[str, str] = {}
    missing: set[str] = set()
    for name, provider_settings in track_settings.items():
        provider_key = f"audio:{name}"
        signature = cache.signature(provider_key, provider_settings, context.metadata.video_id, fingerprint)
        signatures[name] = signature
        cached = cache.load(provider_key, signature)
        if cached:
            tracks.update({track.name: track for track in cached})
            context.warnings.extend(cache.load_warnings(provider_key))
        else:
            missing.add(name)

    if missing & {"loudness", "dead_air"}:
        check_cancelled(cancel_event)
        try:
            computed = AudioEnergyProvider().compute(context, cancel_event)
            by_name = {track.name: track for track in computed}
            for name in ("loudness", "dead_air"):
                if name not in missing:
                    continue
                aligned = resample_track(by_name[name], context.duration, context.grid_sec)
                tracks[name] = aligned
                cache.store(f"audio:{name}", signatures[name], [aligned])
        except AnalysisCancelled:
            raise
        except Exception as error:
            context.warnings.append(make_stage_warning("signals", f"audio_energy unavailable: {error}"))
    if "speech_rate" in missing:
        check_cancelled(cancel_event)
        try:
            computed = SpeechRateProvider().compute(context, cancel_event)
            aligned_tracks = [resample_track(track, context.duration, context.grid_sec) for track in computed]
            tracks.update({track.name: track for track in aligned_tracks})
            cache.store("audio:speech_rate", signatures["speech_rate"], aligned_tracks)
        except AnalysisCancelled:
            raise
        except Exception as error:
            context.warnings.append(make_stage_warning("signals", f"speech_rate unavailable: {error}"))
    if "sound_events" in missing:
        check_cancelled(cancel_event)
        warning_count = len(context.warnings)
        try:
            from clipfinder.signals.providers.sound_events import YamnetSoundEventsProvider

            computed = YamnetSoundEventsProvider().compute(context, cancel_event)
            aligned_tracks = [resample_track(track, context.duration, context.grid_sec) for track in computed]
            tracks.update({track.name: track for track in aligned_tracks})
            cache.store(
                "audio:sound_events", signatures["sound_events"], aligned_tracks,
                context.warnings[warning_count:],
            )
        except AnalysisCancelled:
            raise
        except Exception as error:
            context.warnings.append(make_stage_warning("signals", f"sound_events unavailable: {error}"))
    for track in tracks.values():
        if not track.available and track.reason:
            context.warnings.append(make_stage_warning("signals", track.reason, "info"))
    report_progress(
        context.on_progress, "signals", 100,
        f"Audio tracks ready: {', '.join(sorted(tracks)) or 'none'}",
    )
    return list(tracks.values())


def _register_defaults(*provider_types: type[SignalProvider]) -> None:
    from clipfinder.signals.registry import SIGNAL_PROVIDER_REGISTRY, register_signal_provider

    for provider_type in provider_types:
        if provider_type.name not in SIGNAL_PROVIDER_REGISTRY:
            register_signal_provider(provider_type)