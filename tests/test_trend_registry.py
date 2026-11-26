from clipfinder.trends.cache import TrendCache
from clipfinder.trends.registry import (
    TREND_PROVIDER_REGISTRY,
    cache_provider_key,
    create_trend_provider,
    validate_provider_settings,
)


def test_registry_exposes_one_selected_provider_and_anchor_scoped_google_cache() -> None:
    assert set(TREND_PROVIDER_REGISTRY) == {"wikipedia", "google_trends", "youtube"}
    assert cache_provider_key("google_trends", {"google_anchor_term": "YouTube"}) == "google_trends:youtube"
    assert cache_provider_key("google_trends", {"google_anchor_term": "YOUTUBE"}) == "google_trends:youtube"
    assert cache_provider_key("youtube", {}) == "youtube"


def test_optional_provider_validation_does_not_require_wikipedia_user_agent() -> None:
    validate_provider_settings("google_trends", {"google_anchor_term": "YouTube"})
    validate_provider_settings("youtube", {
        "youtube_max_units_per_run": 40,
        "youtube_max_units_per_day": 80,
        "youtube_max_search_calls_per_day": 100,
    })


def test_registry_passes_youtube_caps_to_selected_provider(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
    cache = TrendCache(tmp_path / "clips.db")
    provider = create_trend_provider("youtube", {
        "youtube_max_units_per_run": 17,
        "youtube_max_units_per_day": 31,
        "youtube_max_search_calls_per_day": 9,
    }, cache)

    try:
        assert provider.name == "youtube"
        assert provider.max_units_per_run == 17
        assert provider.max_units_per_day == 31
        assert provider.max_search_calls_per_day == 9
    finally:
        provider.close()