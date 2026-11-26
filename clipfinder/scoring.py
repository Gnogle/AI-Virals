"""Shared score-boost caps for independent ranking signals."""

from __future__ import annotations

from typing import TypedDict


class BoostRequest(TypedDict):
    source: str
    raw_boost: float
    cap: float
    min_base_score: float


def apply_score_boosts(
    base_score: float,
    sources: list[BoostRequest],
    max_total_boost: float | None = None,
) -> tuple[dict[str, float], bool]:
    """Apply source guardrails/caps, then a proportional shared cap.

    When ``max_total_boost`` is unset, the shared cap is the largest cap
    among the enabled boost sources passed to this call.
    """
    applied: dict[str, float] = {}
    for item in sources:
        if item.get("role") == "negative":
            raise ValueError("negative-role signals cannot be used as score boosts")
        source = item["source"]
        if source in applied:
            raise ValueError(f"Duplicate score boost source: {source}")
        raw_boost = max(0.0, float(item["raw_boost"]))
        cap = max(0.0, float(item["cap"]))
        threshold = float(item["min_base_score"])
        applied[source] = min(raw_boost, cap) if base_score >= threshold else 0.0

    total = sum(applied.values())
    total_cap = (
        max(0.0, float(max_total_boost))
        if max_total_boost is not None
        else max((max(0.0, float(item["cap"])) for item in sources), default=0.0)
    )
    capped = total > total_cap
    if capped and total > 0:
        scale = total_cap / total
        applied = {source: boost * scale for source, boost in applied.items()}
    return applied, capped