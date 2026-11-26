"""Named resource presets; these tune sizes/counts, never prompt or score logic."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    "low_vram": {
        "top_n": 5,
        "window_min": 5,
        "overlap_sec": 45,
        "whisper_model": "small",
        "compute_type": "int8",
        "llm_max_output_tokens": 4096,
        "trends": {
            "max_candidates_for_trends": 15,
            "extraction_batch_size": 3,
            "excerpt_chars": 320,
            "max_terms": 20,
        },
        "visual_analysis": {
            "frames_per_request": 3,
            "frame_max_width": 512,
        },
    },
}


def preset_values(name: str) -> dict[str, Any]:
    """Return a defensive copy of a named preset, or reject unknown names."""
    try:
        return deepcopy(PRESETS[name])
    except KeyError as error:
        raise ValueError(f"Unknown preset {name!r}; choose one of: {', '.join(PRESETS)}") from error


def flatten_mapping(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested settings to dotted paths for concise precedence logging."""
    flattened: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_mapping(value, path))
        else:
            flattened[path] = value
    return flattened


def merge_mapping(target: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested configuration mappings into a mutable target."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_mapping(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target