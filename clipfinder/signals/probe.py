"""Metadata-only availability checks shared by CLI and GUI."""

from __future__ import annotations

from typing import Any


def inspect_signal_availability(metadata: dict[str, Any]) -> list[dict[str, str | bool]]:
    """Describe viewer-signal availability without downloading media."""
    heatmap = metadata.get("heatmap")
    has_heatmap = isinstance(heatmap, list) and any(isinstance(item, dict) for item in heatmap)
    subtitle_languages: set[str] = set()
    for field in ("subtitles", "automatic_captions"):
        values = metadata.get(field)
        if isinstance(values, dict):
            subtitle_languages.update(str(language) for language in values)
    has_chat = "live_chat" in subtitle_languages
    return [
        {
            "provider": "Viewer heatmap",
            "available": has_heatmap,
            "reason": "" if has_heatmap else "No replay heatmap for this video.",
        },
        {
            "provider": "Chat replay",
            "available": has_chat,
            "reason": "" if has_chat else "No archived live_chat subtitle is listed for this video.",
        },
    ]