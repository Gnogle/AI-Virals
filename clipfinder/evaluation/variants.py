"""Evaluation variant definitions and effective-setting comparisons."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from clipfinder.config import load_config
from clipfinder.presets import merge_mapping

BUILT_IN_VARIANTS: dict[str, dict[str, Any]] = {
    "trends_off": {"trends": {"enabled": False}},
    "trends_on": {"trends": {"enabled": True}},
    "signals_off": {"signals": {"enabled": False}},
    "signals_on": {"signals": {"enabled": True, "analysis": {"scoring": "legacy"}}},
    "signal_boost": {"signals": {"enabled": True, "analysis": {"scoring": "signal_boost"}}},
}
_TREND_KEYS = {
    "provider", "geo", "language", "timeframe", "max_terms", "max_candidates_for_trends",
    "extraction_batch_size", "excerpt_chars", "max_requests_per_run", "cache_ttl_hours",
    "negative_ttl_hours", "baseline_days", "min_request_interval_sec", "request_timeout_sec",
    "max_consecutive_failures", "user_agent", "trend_weight", "trend_max_boost",
    "min_transcript_score_for_boost", "min_trend_relevance", "term_stoplist",
    "google_auto_anchor", "google_anchor_term", "youtube_max_units_per_run", "youtube_max_units_per_day",
    "youtube_max_search_calls_per_day",
}
_SCORING_ONLY_TREND_KEYS = {
    "trend_weight", "trend_max_boost", "min_transcript_score_for_boost", "min_trend_relevance",
}
_SIGNAL_ANALYSIS_KEYS = {
    "signal_scoring": "scoring",
    "signal_boost_weight": "signal_boost_weight",
    "signal_boost_cap": "signal_boost_cap",
    "min_transcript_score_for_signal_boost": "min_transcript_score_for_signal_boost",
    "signal_prefilter": "prefilter_mode",
    "signal_skip_fraction": "prefilter_skip_fraction",
    "prompt_hints": "prompt_hints",
}


def load_variants(names: str | None, variants_file: Path | None) -> dict[str, dict[str, Any]]:
    """Resolve comma-separated built-in/custom names and optional YAML definitions."""
    available = deepcopy(BUILT_IN_VARIANTS)
    if variants_file:
        try:
            payload = yaml.safe_load(variants_file.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"Could not read variants file {variants_file}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("Variants file must contain a YAML mapping")
        definitions = payload.get("variants", payload)
        if not isinstance(definitions, dict):
            raise ValueError("The 'variants' value must be a YAML mapping")
        for name, overrides in definitions.items():
            if not isinstance(name, str) or not isinstance(overrides, dict):
                raise ValueError("Each custom variant must have a string name and mapping of overrides")
            available[name] = normalize_overrides(overrides)
    selected_names = [item.strip() for item in (names or "trends_off,trends_on").split(",") if item.strip()]
    if not selected_names:
        raise ValueError("Select at least one evaluation variant")
    unknown = [name for name in selected_names if name not in available]
    if unknown:
        raise ValueError(f"Unknown evaluation variant(s): {', '.join(unknown)}")
    return {name: deepcopy(available[name]) for name in selected_names}


def normalize_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Accept direct trend-knob aliases while retaining ordinary config mappings."""
    normalized: dict[str, Any] = {}
    for key, value in overrides.items():
        if key in _TREND_KEYS:
            merge_mapping(normalized, {"trends": {key: value}})
        elif key == "signals_enabled":
            merge_mapping(normalized, {"signals": {"enabled": value}})
        elif key in _SIGNAL_ANALYSIS_KEYS:
            merge_mapping(normalized, {"signals": {"analysis": {_SIGNAL_ANALYSIS_KEYS[key]: value}}})
        elif key == "model":
            normalized["llm_model"] = value
        else:
            normalized[key] = deepcopy(value)
    return normalized


def resolve_variant_config(
    base: dict[str, Any],
    overrides: dict[str, Any],
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Apply a variant to a loaded config, reapplying a requested preset first."""
    overrides = normalize_overrides(overrides)
    if "preset" in overrides:
        config = load_config(config_path, preset_override=str(overrides["preset"]))
    else:
        config = deepcopy(base)
    merge_mapping(config, {key: value for key, value in overrides.items() if key != "preset"})
    if "preset" in overrides:
        config["preset"] = str(overrides["preset"])
    return config


def base_analysis_signature(settings: dict[str, Any]) -> str:
    """Hash only inputs affecting transcript map/reduce, excluding trend settings."""
    comparable = {
        key: value for key, value in settings.items()
        if key not in {"trends", "preset", "source", "output_dir", "update_ytdlp", "analysis_cache_dir"}
    }
    import hashlib
    import json

    serialized = json.dumps(comparable, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def enrichment_signature(settings: dict[str, Any]) -> str:
    """Hash trend lookup/judgment settings while ignoring scoring-only knobs."""
    import hashlib
    import json

    trend_settings = {
        key: value for key, value in (settings.get("trends") or {}).items()
        if key not in _SCORING_ONLY_TREND_KEYS
    }
    return hashlib.sha256(json.dumps(trend_settings, sort_keys=True).encode("utf-8")).hexdigest()