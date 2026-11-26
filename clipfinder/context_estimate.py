"""Conservative context-window estimates for local analysis stages."""

from __future__ import annotations

import math
from typing import Any

TOKENS_PER_SPOKEN_WORD = 1.35
WORDS_PER_MINUTE = 150
PROMPT_OVERHEAD = {
    "map": 1400,
    "reduce": 1800,
    "trend_extraction": 1200,
    "trend_relevance": 1300,
    "visual": 900,
}
OUTPUT_RESERVE = {
    "map": 2048,
    "reduce": 4096,
    "trend_extraction": 2048,
    "trend_relevance": 2048,
    "visual": 2048,
}
SIGNAL_HINT_TOKEN_ESTIMATE = 160


def estimate_context(settings: dict[str, Any], transcript_text: str | None = None) -> dict[str, Any]:
    """Estimate the largest per-request context requirement, rounded to 1,024 tokens.

    Without transcript text this assumes 150 spoken words per minute at 1.35
    tokens per word. The 15% margin covers tokenizer and prompt variation.
    """
    window_minutes = max(1, int(settings.get("window_min", 10)))
    if transcript_text is None:
        transcript_tokens = math.ceil(window_minutes * WORDS_PER_MINUTE * TOKENS_PER_SPOKEN_WORD)
    else:
        transcript_tokens = math.ceil(len(transcript_text.split()) * TOKENS_PER_SPOKEN_WORD)
    context_tokens = math.ceil(len(str(settings.get("analysis_context", "")).split()) * TOKENS_PER_SPOKEN_WORD)
    trends = settings.get("trends") or {}
    visual = settings.get("visual_analysis") or {}
    signals = settings.get("signals") or {}
    signal_analysis = signals.get("analysis") or {}
    candidates = max(1, int(trends.get("max_candidates_for_trends", 30)))
    max_terms = max(1, int(trends.get("max_terms", 40)))
    excerpt_chars = max(100, int(trends.get("excerpt_chars", 800)))
    frames = max(1, int(visual.get("frames_per_request", 6)))

    inputs = {
        "map": transcript_tokens + context_tokens + PROMPT_OVERHEAD["map"],
        "reduce": min(candidates, max(3, int(settings.get("top_n", 10)) * 3)) * 180
        + context_tokens + PROMPT_OVERHEAD["reduce"],
    }
    if signals.get("enabled") and signal_analysis.get("prompt_hints", True):
        inputs["map"] += SIGNAL_HINT_TOKEN_ESTIMATE
    if trends.get("enabled"):
        inputs["trend_extraction"] = min(candidates, 5) * excerpt_chars // 4 + context_tokens + PROMPT_OVERHEAD["trend_extraction"]
        inputs["trend_relevance"] = min(max_terms, 5) * (excerpt_chars // 4 + 120) + context_tokens + PROMPT_OVERHEAD["trend_relevance"]
    if visual.get("enabled"):
        inputs["visual"] = frames * 300 + context_tokens + PROMPT_OVERHEAD["visual"]

    stages = {
        stage: {
            "input_tokens": value,
            "output_reserve_tokens": _output_reserve(stage, settings),
            "total_tokens": value + _output_reserve(stage, settings),
        }
        for stage, value in inputs.items()
    }
    largest = max(stage["total_tokens"] for stage in stages.values())
    recommended = math.ceil(largest * 1.15 / 1024) * 1024
    declared_context = (settings.get("local_llm") or {}).get("server_context_tokens")
    warning = None
    if declared_context is not None and recommended > int(declared_context):
        warning = (
            f"Estimated context requirement ({recommended:,} tokens) exceeds configured local server context "
            f"({int(declared_context):,}); increase server context or reduce window size."
        )
    return {
        "window_min": window_minutes,
        "transcript_tokens_per_window": transcript_tokens,
        "stages": stages,
        "recommended_context_tokens": recommended,
        "server_context_tokens": declared_context,
        "warning": warning,
    }


def _output_reserve(stage: str, settings: dict[str, Any]) -> int:
    if stage == "reduce":
        requested_clips = max(1, int(settings.get("top_n", 10)))
        return min(OUTPUT_RESERVE[stage], requested_clips * 512)
    return OUTPUT_RESERVE[stage]


def context_overflow_message(error: Exception, stage: str, settings: dict[str, Any]) -> str:
    """Describe an overflow with the conservative estimate and configured limit."""
    estimate = estimate_context(settings)
    declared = estimate["server_context_tokens"]
    declared_text = f"{int(declared):,}" if declared is not None else "not configured"
    return (
        f"Local LLM context overflow during {stage}: {error}. Estimated requirement is about "
        f"{estimate['recommended_context_tokens']:,} tokens; configured server context is {declared_text}. "
        "Increase the model server context or reduce the transcript window/prompt sizes."
    )