"""Registry of available trend providers and their construction rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from clipfinder.trends.base import TrendProvider
from clipfinder.trends.cache import TrendCache


@dataclass(frozen=True)
class TrendProviderDefinition:
    """UI-facing provider metadata with a deferred provider factory."""

    label: str
    requires_user_agent: bool
    factory: Callable[[dict[str, Any], TrendCache], TrendProvider]


def _wikipedia_factory(settings: dict[str, Any], cache: TrendCache) -> TrendProvider:
    from clipfinder.trends.wikipedia import WikipediaTrendProvider

    return WikipediaTrendProvider(
        user_agent=str(settings.get("user_agent", "")),
        max_requests_per_run=int(settings.get("max_requests_per_run", 60)),
        baseline_days=int(settings.get("baseline_days", 90)),
        min_request_interval_sec=float(settings.get("min_request_interval_sec", 0.2)),
        timeout_sec=float(settings.get("request_timeout_sec", 8)),
        cache=cache,
        max_consecutive_failures=int(settings.get("max_consecutive_failures", 3)),
    )


def _google_trends_factory(settings: dict[str, Any], cache: TrendCache) -> TrendProvider:
    from clipfinder.trends.google_trends import GoogleTrendsProvider

    return GoogleTrendsProvider(
        anchor_term=str(settings.get("google_anchor_term", "YouTube")),
        max_requests_per_run=int(settings.get("max_requests_per_run", 60)),
        min_request_interval_sec=float(settings.get("min_request_interval_sec", 2.0)),
        timeout_sec=float(settings.get("request_timeout_sec", 15)),
        max_consecutive_failures=int(settings.get("max_consecutive_failures", 3)),
        cache=cache,
    )


def _youtube_factory(settings: dict[str, Any], cache: TrendCache) -> TrendProvider:
    from clipfinder.trends.youtube import YouTubeTrendProvider, resolve_youtube_api_key

    return YouTubeTrendProvider(
        database_path=cache.database_path,
        api_key=resolve_youtube_api_key(settings.get("_youtube_api_key")),
        max_requests_per_run=int(settings.get("max_requests_per_run", 60)),
        max_units_per_run=int(settings.get("youtube_max_units_per_run", 40)),
        max_units_per_day=int(settings.get("youtube_max_units_per_day", 80)),
        max_search_calls_per_day=int(settings.get("youtube_max_search_calls_per_day", 100)),
        baseline_days=int(settings.get("baseline_days", 90)),
        min_request_interval_sec=float(settings.get("min_request_interval_sec", 0.2)),
        timeout_sec=float(settings.get("request_timeout_sec", 10)),
        max_consecutive_failures=int(settings.get("max_consecutive_failures", 3)),
        cache=cache,
    )


TREND_PROVIDER_REGISTRY: dict[str, TrendProviderDefinition] = {
    "wikipedia": TrendProviderDefinition("Wikipedia Pageviews", True, _wikipedia_factory),
    "google_trends": TrendProviderDefinition("Google Trends (unofficial)", False, _google_trends_factory),
    "youtube": TrendProviderDefinition("YouTube Data API v3", False, _youtube_factory),
}


def cache_provider_key(provider_name: str, settings: dict[str, Any]) -> str:
    """Return a signal-cache namespace that includes provider calibration inputs."""
    if provider_name == "google_trends":
        from clipfinder.trends.terms import normalize_term

        anchor = normalize_term(str(settings.get("google_anchor_term", "YouTube")))
        return f"{provider_name}:{anchor}"
    return provider_name


def validate_provider_settings(provider_name: str, settings: dict[str, Any]) -> None:
    """Reject provider-specific settings that prevent a safe request."""
    definition = TREND_PROVIDER_REGISTRY.get(provider_name)
    if definition is None:
        raise ValueError(f"Trend provider {provider_name!r} is not available")
    if definition.requires_user_agent:
        user_agent = str(settings.get("user_agent", "")).strip()
        if not user_agent or "REPLACE_WITH_CONTACT" in user_agent:
            raise ValueError(
                "Wikimedia requires a real contact in trends.user_agent; replace REPLACE_WITH_CONTACT "
                "with an email address or project contact URL."
            )
    if provider_name == "google_trends" and not str(settings.get("google_anchor_term", "YouTube")).strip():
        raise ValueError("Enter a non-blank trends.google_anchor_term for Google Trends calibration.")
    for key in (
        "youtube_max_units_per_run", "youtube_max_units_per_day",
        "youtube_max_search_calls_per_day",
    ):
        if provider_name == "youtube" and int(settings.get(key, 0)) < 0:
            raise ValueError(f"trends.{key} must be zero or greater.")


def create_trend_provider(
    provider_name: str, settings: dict[str, Any], cache: TrendCache,
) -> TrendProvider:
    """Build a configured provider from the shared registry."""
    validate_provider_settings(provider_name, settings)
    return TREND_PROVIDER_REGISTRY[provider_name].factory(settings, cache)