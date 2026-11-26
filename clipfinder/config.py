"""Configuration loading and defaults for Clip Finder."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from clipfinder.presets import PRESETS, flatten_mapping, merge_mapping, preset_values

LOGGER = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "preset": "default",
    "output_dir": "output",
    "transcriber": "local",
    "whisper_model": "large-v3",
    "transcription_model": "whisper-1",
    "transcription_base_url": "http://127.0.0.1:8000/v1",
    "google_transcription_timeout_sec": 60,
    "device": "auto",
    "compute_type": "default",
    "vad_filter": True,
    "llm_provider": "local",
    "llm_model": "",
    "llm_base_url": "http://localhost:1234/v1",
    "llm_timeout_sec": 1800,
    "llm_max_output_tokens": 32768,
    "llm_reasoning_effort": "low",
    "local_llm": {"server_context_tokens": None},
    "context_estimate": {},
    "top_n": 10,
    "min_len": 20,
    "max_len": 90,
    "window_min": 10,
    "overlap_sec": 90,
    "padding_sec": 0.5,
    "snapping": {
        "min_padding_sec": 0.1,
        "length_headroom_sec": None,
    },
    "language": "auto",
    "trends": {
        "enabled": False,
        "provider": "wikipedia",
        "geo": "US",
        "language": "en",
        "timeframe": "7d",
        "max_terms": 40,
        "max_candidates_for_trends": 30,
        "extraction_batch_size": 4,
        "excerpt_chars": 800,
        "max_requests_per_run": 60,
        "cache_ttl_hours": 24,
        "negative_ttl_hours": 6,
        "baseline_days": 90,
        "min_request_interval_sec": 0.2,
        "request_timeout_sec": 8,
        "max_consecutive_failures": 3,
        "user_agent": "ClipFinder/0.1 (contact: REPLACE_WITH_CONTACT)",
        "google_auto_anchor": True,
        "google_anchor_term": "YouTube",
        "youtube_max_units_per_run": 40,
        "youtube_max_units_per_day": 80,
        "youtube_max_search_calls_per_day": 100,
        "trend_weight": 0.15,
        "trend_max_boost": 10,
        "min_transcript_score_for_boost": 50,
        "min_trend_relevance": 40,
        "term_stoplist": [],
    },
    "signals": {
        "enabled": False,
        "grid_sec": 1,
        "max_total_boost": None,
        "audio": {
            "enabled": True,
            "loudness": True,
            "silence": True,
            "speech_rate": True,
            "baseline_window_sec": 300,
            "dead_air_min_sec": 2.0,
            "dead_air_percentile": 15,
            "pause_gap_sec": 0.8,
            "sound_events": {
                "enabled": False,
                "laughter_classes": ["Laughter", "Baby laughter", "Belly laugh"],
                "applause_cheer_classes": ["Applause", "Clapping", "Cheering", "Crowd"],
                "low_threshold": 0.1,
                "high_threshold": 0.5,
                "smoothing_sec": 1.0,
            },
        },
        "analysis": {
            "prefilter_mode": "reorder",
            "prefilter_skip_fraction": 0.5,
            "prompt_hints": True,
            "scoring": "legacy",
            "signal_boost_weight": 0.15,
            "signal_boost_cap": 5,
            "min_transcript_score_for_signal_boost": 50,
            "fusion_weights": {},
        },
        "viewer": {
            "enabled": True,
            "heatmap": True,
            "chat_replay": True,
            "chat_log_path": None,
            "keep_raw_chat": False,
            "reaction_tokens": ["lol", "lmao", "kek", "pog", "omg", "haha"],
            "baseline_window_sec": 600,
        },
    },
    "visual_analysis": {
        "enabled": False,
        "mode": "candidates",
        "frame_interval_sec": 5,
        "use_scene_detection": True,
        "max_frames": 600,
        "frame_max_width": 768,
        "frames_per_request": 6,
        "provider": "local",
        "model": "",
        "base_url": "",
        "video_quality_max_height": 480,
        "candidate_padding_sec": 10,
        "visual_weight": 0.3,
    },
}


def load_config(path: Path | None = None, preset_override: str | None = None) -> dict[str, Any]:
    """Load YAML defaults and environment variables from the current directory."""
    load_dotenv()
    config_path = path or Path("config.yaml")
    loaded: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    preset_name = preset_override or str(loaded.get("preset", "default"))
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose one of: {', '.join(PRESETS)}")
    selected_preset = preset_values(preset_name)
    config = deepcopy(DEFAULTS)
    merge_mapping(config, selected_preset)
    merge_mapping(config, loaded)
    config["preset"] = preset_name
    explicit_values = flatten_mapping(loaded)
    preset_flat = flatten_mapping(selected_preset)
    overridden = sorted(key for key in preset_flat if key in explicit_values)
    applied = sorted(key for key in preset_flat if key not in explicit_values)
    if preset_name != "default":
        LOGGER.info("Preset %s applied values: %s", preset_name, ", ".join(applied) or "none")
        if overridden:
            LOGGER.info("Preset %s values overridden by config: %s", preset_name, ", ".join(overridden))
    trend_config = loaded.get("trends", {})
    if trend_config is None:
        trend_config = {}
    if not isinstance(trend_config, dict):
        raise ValueError(f"The trends configuration must be a YAML mapping: {config_path}")
    config["trends"] = {**(config.get("trends") or DEFAULTS["trends"]), **trend_config}
    signal_config = loaded.get("signals", {})
    if signal_config is None:
        signal_config = {}
    if not isinstance(signal_config, dict):
        raise ValueError(f"The signals configuration must be a YAML mapping: {config_path}")
    config["signals"] = {**DEFAULTS["signals"], **(config.get("signals") or {}), **signal_config}
    viewer_config = signal_config.get("viewer", {})
    if viewer_config is None:
        viewer_config = {}
    if not isinstance(viewer_config, dict):
        raise ValueError(f"The signals.viewer configuration must be a YAML mapping: {config_path}")
    config["signals"]["viewer"] = {
        **DEFAULTS["signals"]["viewer"],
        **((config.get("signals") or {}).get("viewer") or {}),
        **viewer_config,
    }
    audio_config = signal_config.get("audio", {})
    if audio_config is None:
        audio_config = {}
    if not isinstance(audio_config, dict):
        raise ValueError(f"The signals.audio configuration must be a YAML mapping: {config_path}")
    config["signals"]["audio"] = {
        **DEFAULTS["signals"]["audio"],
        **((config.get("signals") or {}).get("audio") or {}),
        **audio_config,
    }
    sound_event_config = audio_config.get("sound_events", {})
    if sound_event_config is None:
        sound_event_config = {}
    if not isinstance(sound_event_config, dict):
        raise ValueError(f"The signals.audio.sound_events configuration must be a YAML mapping: {config_path}")
    config["signals"]["audio"]["sound_events"] = {
        **DEFAULTS["signals"]["audio"]["sound_events"],
        **((config.get("signals") or {}).get("audio") or {}).get("sound_events", {}),
        **sound_event_config,
    }
    analysis_config = signal_config.get("analysis", {})
    if analysis_config is None:
        analysis_config = {}
    if not isinstance(analysis_config, dict):
        raise ValueError(f"The signals.analysis configuration must be a YAML mapping: {config_path}")
    config["signals"]["analysis"] = {
        **DEFAULTS["signals"]["analysis"],
        **((config.get("signals") or {}).get("analysis") or {}),
        **analysis_config,
    }
    return config


def load_config_with_sources(
    path: Path | None = None,
    preset_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load effective values with their default, preset, file, or CLI provenance."""
    config_path = path or Path("config.yaml")
    loaded: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    preset_name = preset_override or str(loaded.get("preset", "default"))
    config = load_config(config_path, preset_override)
    sources = {key: "default" for key in flatten_mapping(DEFAULTS)}
    sources.update({key: "preset" for key in flatten_mapping(preset_values(preset_name))})
    for key in flatten_mapping({k: v for k, v in loaded.items() if k != "preset"}):
        sources[key] = "config file"
    sources["preset"] = "CLI" if preset_override is not None else "config file" if "preset" in loaded else "default"
    return config, sources