"""Shared end-to-end analysis entry point used by CLI and GUI clients."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
from pathlib import Path
from threading import Event
from typing import Any
from urllib.parse import urlparse

from clipfinder.analysis.runner import analyze_transcript
from clipfinder.audio import extract_audio, extract_thumbnail, probe_duration
from clipfinder.config import DEFAULTS, load_config
from clipfinder.downloader import YtDlp
from clipfinder.llm.anthropic_provider import AnthropicProvider
from clipfinder.llm.google_ai_studio import GoogleAIStudioProvider
from clipfinder.llm.openai_compatible import OpenAICompatibleProvider
from clipfinder.models import SourceMetadata, Transcript
from clipfinder.progress import ProgressCallback, check_cancelled, report_progress
from clipfinder.storage import ClipStorage, deduplicate_clips_by_id
from clipfinder.transcribe.local_whisper import FasterWhisperTranscriber
from clipfinder.transcribe.google_ai_studio import DEFAULT_TRANSCRIPTION_MODEL, GoogleAIStudioTranscriber
from clipfinder.transcribe.openai_api import OpenAITranscriber
from clipfinder.warnings import make_stage_warning

LOGGER = logging.getLogger(__name__)
MEDIA_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".mp4", ".mkv", ".mov", ".webm", ".avi"}


def run_analysis(
    config: dict[str, Any],
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Run all analysis stages and return metadata, transcript, clips, and output paths.

    The input mapping must include ``source``. Per-video audio, transcript, and
    analysis-window caches are reused when available.
    """
    settings = load_config(Path(config["config_path"])) if config.get("config_path") else load_config()
    settings.update(config)
    source = str(settings.get("source", ""))
    if not source:
        raise ValueError("Analysis configuration must include a source URL or file path")
    output_dir = Path(settings.get("output_dir", "output"))
    cache_root = Path(settings.get("cache_dir", output_dir))
    trend_warnings: list[str] = []
    signal_warnings: list[dict[str, str]] = []
    analysis_warnings: list[dict[str, str]] = []
    candidate_diagnostics: list[dict[str, object]] = []
    snapping_settings = {**DEFAULTS["snapping"], **(settings.get("snapping") or {})}
    min_len = int(settings.get("min_len", 20))
    max_len = int(settings.get("max_len", 90))
    if max_len - min_len < 15:
        warning = (
            f"Clip length range is narrow ({min_len}-{max_len}s); map-stage headroom is disabled. "
            "Widen the range to at least 15 seconds for more reliable boundary snapping."
        )
        LOGGER.warning("%s", warning)
        analysis_warnings.append({"stage": "analyze", "level": "warning", "message": warning})
        report_progress(on_progress, "analyze", 0, warning)
    signal_tracks = []
    signal_settings = {**DEFAULTS["signals"], **(settings.get("signals") or {})}
    signal_settings["viewer"] = {
        **DEFAULTS["signals"]["viewer"],
        **(signal_settings.get("viewer") or {}),
    }
    signal_settings["audio"] = {
        **DEFAULTS["signals"]["audio"],
        **(signal_settings.get("audio") or {}),
    }
    signal_settings["audio"]["sound_events"] = {
        **DEFAULTS["signals"]["audio"]["sound_events"],
        **((signal_settings["audio"].get("sound_events") or {})),
    }
    signal_settings["analysis"] = {
        **DEFAULTS["signals"]["analysis"],
        **(signal_settings.get("analysis") or {}),
    }
    visual_settings = {**DEFAULTS["visual_analysis"], **(settings.get("visual_analysis") or {})}
    is_url = urlparse(source).scheme.lower() in {"http", "https"}
    downloader = YtDlp()
    try:
        check_cancelled(cancel_event)
        report_progress(on_progress, "download", 0, "Reading source information")
        if is_url:
            if settings.get("update_ytdlp"):
                downloader.ensure_installed(force=True)
            metadata = downloader.metadata(source)
        else:
            source_path = Path(source).expanduser().resolve()
            if not source_path.is_file():
                raise FileNotFoundError(f"Input file does not exist: {source_path}")
            if source_path.suffix.lower() not in MEDIA_EXTENSIONS:
                raise ValueError(f"Unsupported media file extension: {source_path.suffix}")
            digest = hashlib.sha256(f"{source_path}\0{source_path.stat().st_size}".encode("utf-8")).hexdigest()[:16]
            duration = probe_duration(source_path)
            metadata = SourceMetadata(
                video_id=digest,
                title=source_path.stem,
                duration=duration,
                source_url=str(source_path),
                is_local=True,
            )
        video_dir = cache_root / metadata.video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        if not is_url and source_path.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}:
            extract_thumbnail(source_path, video_dir / "thumbnail.jpg")
        check_cancelled(cancel_event)
        report_progress(on_progress, "download", 100, "Source information ready")

        report_progress(on_progress, "audio", 0, "Preparing audio")
        if is_url:
            audio_path = downloader.download_audio(source, metadata.video_id, video_dir)
            if settings.get("download_video"):
                check_cancelled(cancel_event)
                downloader.download_video(source, metadata.video_id, video_dir)
        else:
            source_path = Path(source).expanduser().resolve()
            audio_path = video_dir / f"{metadata.video_id}-audio.mp3"
            if not audio_path.is_file():
                extract_audio(source_path, audio_path)
        check_cancelled(cancel_event)
        report_progress(on_progress, "audio", 100, "Audio ready")

        transcript_path = video_dir / "transcript.json"
        report_progress(on_progress, "transcribe", 0, "Checking transcript cache")
        if transcript_path.is_file():
            transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
            LOGGER.info("Using cached transcript for %s", metadata.video_id)
            report_progress(on_progress, "transcribe", 100, "Loaded cached transcript")
        else:
            check_cancelled(cancel_event)
            transcriber = _make_transcriber(settings)
            try:
                transcript = transcriber.transcribe(
                    audio_path,
                    metadata.video_id,
                    str(settings.get("language", "auto")),
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                )
            finally:
                if str(settings.get("transcriber", "local")) == "local":
                    del transcriber
                    gc.collect()
                    _release_cuda_cache()
            check_cancelled(cancel_event)
            transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
            report_progress(on_progress, "transcribe", 100, "Transcript cached")

        check_cancelled(cancel_event)
        if signal_settings["enabled"]:
            from clipfinder.signals.runner import run_signal_stage

            try:
                signal_tracks, signal_warnings = run_signal_stage(
                    metadata,
                    source,
                    signal_settings,
                    video_dir,
                    downloader,
                    on_progress,
                    cancel_event,
                    audio_path=audio_path,
                    transcript=transcript,
                )
            except AnalysisCancelled:
                raise
            except Exception as error:
                warning = make_stage_warning("signals", f"Optional signal stage failed: {error}")
                LOGGER.warning("%s", warning["message"])
                signal_warnings.append(warning)
        check_cancelled(cancel_event)
        provider = _make_provider(settings)
        padding = float(settings.get("padding_sec", 0.5))
        configured_headroom = snapping_settings.get("length_headroom_sec")
        length_headroom = (
            2 * padding + 2
            if configured_headroom is None
            else max(0.0, float(configured_headroom))
        )
        visual_analyzer = None
        if visual_settings["enabled"]:
            visual_analyzer = lambda candidates: _run_visual_analysis(
                candidates,
                visual_settings,
                settings,
                metadata,
                source,
                is_url,
                downloader,
                video_dir,
                on_progress,
                cancel_event,
            )
        clips = analyze_transcript(
            transcript,
            metadata,
            provider,
            Path(settings.get("analysis_cache_dir", video_dir / "analysis-cache")),
            top_n=int(settings.get("top_n", 10)),
            min_len=min_len,
            max_len=max_len,
            window_seconds=int(settings.get("window_min", 10)) * 60,
            overlap_seconds=int(settings.get("overlap_sec", 90)),
            padding=padding,
            min_padding=float(snapping_settings.get("min_padding_sec", 0.1)),
            length_headroom=length_headroom,
            on_progress=on_progress,
            cancel_event=cancel_event,
            visual_analyzer=visual_analyzer,
            visual_weight=float(visual_settings.get("visual_weight", 0.3)),
            visual_mode=str(visual_settings.get("mode", "candidates")),
            context=str(settings.get("analysis_context", "")).strip(),
            trends_settings={
                **DEFAULTS["trends"],
                **(settings.get("trends") or {}),
                "signals": signal_settings,
            },
            trend_warnings=trend_warnings,
            context_settings=settings,
            signal_tracks=signal_tracks,
            signal_warnings=signal_warnings,
            analysis_warnings=analysis_warnings,
            candidate_diagnostics=candidate_diagnostics,
        )
        clips = deduplicate_clips_by_id(clips)
        check_cancelled(cancel_event)
        report_progress(on_progress, "store", 0, "Saving clip results")
        saved_path = ClipStorage(output_dir).save(metadata, clips)
        report_progress(on_progress, "store", 100, f"Saved {len(clips)} clips")
        report_progress(on_progress, "rank", 100, "Ranking complete")
        candidates_path = output_dir / metadata.video_id / "rejected_candidates.json"
        candidates_path.parent.mkdir(parents=True, exist_ok=True)
        candidates_path.write_text(json.dumps({
            "video_id": metadata.video_id,
            "title": metadata.title,
            "duration": metadata.duration,
            "candidates": candidate_diagnostics,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "metadata": metadata,
            "transcript": transcript,
            "clips": clips,
            "clips_path": saved_path,
            "candidates_path": candidates_path,
            "warnings": [
                *(make_stage_warning("trends", warning) for warning in trend_warnings),
                *signal_warnings,
                *analysis_warnings,
            ],
        }
    finally:
        downloader.close()


def _make_transcriber(settings: dict[str, Any]) -> Any:
    transcriber_name = str(settings.get("transcriber", "local"))
    if transcriber_name == "google":
        api_keys = [
            str(settings[key]).strip()
            for key in ("google_api_key", *(f"google_api_key_{index}" for index in range(2, 11)))
            if settings.get(key) and str(settings[key]).strip()
        ]
        api_keys.extend(
            str(key).strip() for key in settings.get("google_api_keys", []) if key and str(key).strip()
        )
        environment_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if environment_key:
            api_keys.append(environment_key)
        api_keys = list(dict.fromkeys(api_keys))
        if not api_keys:
            raise ValueError("Set GOOGLE_API_KEY in the environment or GUI settings for Google AI Studio transcription")
        model = settings.get("transcription_model")
        if model in (None, "", "whisper-1"):
            model = DEFAULT_TRANSCRIPTION_MODEL
        return GoogleAIStudioTranscriber(
            model=str(model),
            api_keys=api_keys,
            timeout_sec=int(settings.get("google_transcription_timeout_sec", 300)),
        )
    if transcriber_name in {"api", "custom"}:
        custom = transcriber_name == "custom"
        api_key = (
            settings.get("custom_transcription_api_key") or os.environ.get("CUSTOM_WHISPER_API_KEY")
            if custom
            else settings.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
        )
        model = settings.get("transcription_model")
        if custom and model in (None, "", "whisper-1"):
            model = "large-v3-turbo"
        return OpenAITranscriber(
            model=str(model or "whisper-1"),
            api_key=api_key or ("clipfinder-local" if custom else None),
            base_url=(
                str(settings.get("transcription_base_url", "http://127.0.0.1:8000/v1"))
                if custom else None
            ),
            unload_after_transcription=custom,
        )
    if transcriber_name != "local":
        raise ValueError(f"Unsupported transcriber: {transcriber_name}")
    return FasterWhisperTranscriber(
        model_size=str(settings.get("whisper_model", "large-v3")),
        device=str(settings.get("device", "auto")),
        compute_type=str(settings.get("compute_type", "default")),
        vad_filter=bool(settings.get("vad_filter", True)),
    )


def _release_cuda_cache() -> None:
    """Release cached Torch CUDA allocations without making Torch a dependency."""
    try:
        import torch
    except (ImportError, OSError):
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (AttributeError, RuntimeError) as error:
        LOGGER.debug("Could not release Torch CUDA cache: %s", error)


def _make_visual_provider(visual_settings: dict[str, Any], settings: dict[str, Any]) -> Any:
    """Build an image-capable provider lazily for an enabled visual run."""
    provider_name = str(visual_settings.get("provider", "local"))
    model = str(visual_settings.get("model", "")).strip()
    if not model:
        raise ValueError("Set visual_analysis.model to a vision-capable model")
    LOGGER.info("Initializing visual provider %s with model %s", provider_name, model)
    if provider_name in {"local", "openai"}:
        api_key = settings.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
        if provider_name == "openai" and not api_key:
            raise ValueError("Set OPENAI_API_KEY for OpenAI visual analysis")
        base_url = None
        if provider_name == "local":
            base_url = str(visual_settings.get("base_url") or settings.get("llm_base_url", "http://localhost:1234/v1"))
        from clipfinder.visual.providers import OpenAIVisionProvider

        return OpenAIVisionProvider(model=model, base_url=base_url, api_key=api_key)
    if provider_name == "anthropic":
        api_key = settings.get("anthropic_api_key") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Set ANTHROPIC_API_KEY for Anthropic visual analysis")
        from clipfinder.visual.providers import AnthropicVisionProvider

        return AnthropicVisionProvider(model=model, api_key=str(api_key))
    if provider_name == "google":
        api_keys = [
            str(key).strip()
            for key in [
                settings.get("google_api_key"),
                *(settings.get("google_api_keys", []) or []),
                os.environ.get("GOOGLE_API_KEY"),
                os.environ.get("GEMINI_API_KEY"),
            ]
            if key and str(key).strip()
        ]
        api_keys = list(dict.fromkeys(api_keys))
        if not api_keys:
            raise ValueError("Set GOOGLE_API_KEY for Google AI Studio visual analysis")
        from clipfinder.visual.providers import GoogleAIStudioVisionProvider

        return GoogleAIStudioVisionProvider(model=model, api_key=api_keys[0], api_keys=api_keys)
    raise ValueError(f"Unsupported visual provider: {provider_name}")


def _run_visual_analysis(
    candidates: list[Any],
    visual_settings: dict[str, Any],
    settings: dict[str, Any],
    metadata: SourceMetadata,
    source: str,
    is_url: bool,
    downloader: YtDlp,
    video_dir: Path,
    on_progress: ProgressCallback | None,
    cancel_event: Event | None,
) -> list[Any]:
    """Acquire the source video, plan/extract frames, and analyze them with a vision model."""
    from tempfile import TemporaryDirectory

    from clipfinder.progress import check_cancelled
    from clipfinder.visual.analysis import analyze_frames
    from clipfinder.visual.frames import (
        detect_scene_timestamps,
        extract_frames,
        merge_ranges,
        sample_timestamps,
    )
    from clipfinder.visual.models import FrameInput

    mode = str(visual_settings.get("mode", "candidates"))
    if mode == "candidates" and not candidates:
        LOGGER.info("Skipping candidates-mode visual analysis because no transcript candidates were produced")
        report_progress(on_progress, "visual", 100, "No transcript candidates to inspect")
        return []
    report_progress(
        on_progress,
        "visual",
        1,
        f"Initializing {visual_settings.get('provider', 'local')} vision model {visual_settings.get('model', '')}",
    )
    provider = _make_visual_provider(visual_settings, settings)
    duration = float(metadata.duration)
    if mode == "full":
        ranges = [(0.0, duration)]
    elif mode == "candidates":
        ranges = merge_ranges(
            [(item.start_seconds, item.end_seconds) for item in candidates],
            float(visual_settings.get("candidate_padding_sec", 10)),
            duration,
        )
    else:
        raise ValueError(f"Unsupported visual analysis mode: {mode}")
    max_frames = int(visual_settings.get("max_frames", 600))
    interval = float(visual_settings.get("frame_interval_sec", 5))
    timestamps = sample_timestamps(ranges, interval, max_frames)
    check_cancelled(cancel_event)
    video_path = Path(source).expanduser().resolve() if not is_url else None
    video_extensions = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
    if video_path is not None and (not video_path.is_file() or video_path.suffix.lower() not in video_extensions):
        raise ValueError("Visual analysis requires a local video file or a downloadable video URL")
    if is_url:
        video_path = downloader.download_video(
            source,
            metadata.video_id,
            video_dir,
            max_height=int(visual_settings.get("video_quality_max_height", 480)),
        )
    if mode == "full" and visual_settings.get("use_scene_detection"):
        scene_timestamps = detect_scene_timestamps(video_path)
        additions = [timestamp for timestamp in scene_timestamps if 0 <= timestamp <= duration]
        combined = sorted(set(timestamps).union(round(item, 3) for item in additions))
        if len(combined) > max_frames:
            indexes = [round(index * (len(combined) - 1) / (max_frames - 1)) for index in range(max_frames)] if max_frames > 1 else [0]
            combined = [combined[index] for index in indexes]
            LOGGER.info("Trimmed scene-enhanced frame plan to max_frames=%d", max_frames)
        timestamps = combined
    frames_per_request = int(visual_settings.get("frames_per_request", 6))
    request_count = (len(timestamps) + frames_per_request - 1) // max(1, frames_per_request)
    LOGGER.info(
        "Visual analysis estimate: %d frames, %d requests, approximately %d image tokens and %ds",
        len(timestamps), request_count, len(timestamps) * 1000, request_count * 5,
    )
    report_progress(
        on_progress,
        "visual",
        1,
        f"Estimate: {len(timestamps)} frames, {request_count} requests, ~{len(timestamps) * 1000:,} image tokens, ~{request_count * 5}s",
    )
    keep_frames = bool(settings.get("keep_frames", False))
    cache_path = video_dir / "visual.json"
    if keep_frames:
        frame_dir = video_dir / "visual-frames"
        sampled = extract_frames(video_path, timestamps, frame_dir, int(visual_settings.get("frame_max_width", 768)))
        frame_inputs = [FrameInput(timestamp=timestamp, path=str(path)) for timestamp, path in sampled]
        results = analyze_frames(
            metadata.video_id, frame_inputs, str(visual_settings["model"]), provider, cache_path,
            frames_per_request, on_progress=on_progress, cancel_event=cancel_event,
        )
    else:
        with TemporaryDirectory(prefix="clipfinder-frames-") as temporary:
            sampled = extract_frames(video_path, timestamps, Path(temporary), int(visual_settings.get("frame_max_width", 768)))
            frame_inputs = [FrameInput(timestamp=timestamp, path=str(path)) for timestamp, path in sampled]
            results = analyze_frames(
                metadata.video_id, frame_inputs, str(visual_settings["model"]), provider, cache_path,
                frames_per_request, on_progress=on_progress, cancel_event=cancel_event,
            )
    if not results:
        report_progress(on_progress, "visual", 100, "No visual frames were planned")
    return results


def _make_provider(settings: dict[str, Any]) -> Any:
    provider_name = str(settings.get("llm_provider", "local"))
    model = str(settings.get("llm_model", ""))
    if not model:
        raise ValueError("Set llm_model in config.yaml or GUI settings")
    if provider_name in {"local", "openai"}:
        api_key = settings.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
        if provider_name == "openai" and not api_key:
            raise ValueError("Set OPENAI_API_KEY in the environment or GUI settings for the OpenAI provider")
        base_url = str(settings.get("llm_base_url", "http://localhost:1234/v1")) if provider_name == "local" else None
        provider_options: dict[str, Any] = {"model": model, "base_url": base_url, "api_key": api_key}
        if provider_name == "local":
            provider_options.update({
                "timeout": float(settings.get("llm_timeout_sec", 900)),
                "max_retries": 0,
                "max_tokens": int(settings.get("llm_max_output_tokens", 32768)),
            })
            if model.lower().rsplit("/", 1)[-1].startswith("gpt-oss"):
                provider_options["reasoning_effort"] = str(
                    settings.get("llm_reasoning_effort", "low")
                )
        return OpenAICompatibleProvider(**provider_options)
    if provider_name == "anthropic":
        api_key = settings.get("anthropic_api_key") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Set ANTHROPIC_API_KEY in the environment or GUI settings for Anthropic")
        return AnthropicProvider(model=model, api_key=str(api_key))
    if provider_name == "google":
        api_keys = [
            str(key).strip()
            for key in [
                settings.get("google_api_key"),
                *(settings.get("google_api_keys", []) or []),
                os.environ.get("GOOGLE_API_KEY"),
                os.environ.get("GEMINI_API_KEY"),
            ]
            if key and str(key).strip()
        ]
        api_keys = list(dict.fromkeys(api_keys))
        if not api_keys:
            raise ValueError("Set GOOGLE_API_KEY in the environment or GUI settings for Google AI Studio")
        return GoogleAIStudioProvider(
            model=model,
            api_key=api_keys[0],
            api_keys=api_keys,
            timeout=float(settings.get("llm_timeout_sec", 900)),
        )
    raise ValueError(f"Unsupported LLM provider: {provider_name}")