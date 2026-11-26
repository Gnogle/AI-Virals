"""Provider diagnostics shared by GUI tools and automated checks."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any

from clipfinder.trends.cache import TrendCache
from clipfinder.trends.registry import cache_provider_key, create_trend_provider


def test_trend_provider(
    settings: dict[str, Any],
    database_path: Path,
    term: str = "Python",
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Look up one sample term and report its cache, signal, and warning status."""
    provider_name = str(settings.get("provider", "wikipedia"))
    geo = str(settings.get("geo", "US"))
    language = str(settings.get("language", "en"))
    timeframe = str(settings.get("timeframe", "7d"))
    cache = TrendCache(
        database_path,
        ttl_hours=float(settings.get("cache_ttl_hours", 24)),
        negative_ttl_hours=float(settings.get("negative_ttl_hours", 6)),
    )
    was_cached = cache.get(
        provider_name, term, geo, language, timeframe,
        provider_key=cache_provider_key(provider_name, settings),
    ) is not None
    provider = create_trend_provider(provider_name, settings, cache)
    try:
        signals = provider.lookup([term], geo, language, timeframe, cancel_event)
        warnings = list(getattr(provider, "warnings", [])) + list(cache.warnings)
        if not signals:
            raise RuntimeError("The provider returned no trend signal.")
        signal = signals[0]
        return {
            "term": term,
            "cached": was_cached,
            "signal": signal.model_dump(mode="json"),
            "warnings": warnings,
            "requests_made": int(getattr(provider, "requests_made", 0)),
        }
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()