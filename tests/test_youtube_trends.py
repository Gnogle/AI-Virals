from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipfinder.trends.base import TrendSignal
from clipfinder.trends.cache import TrendCache
from clipfinder.trends.youtube import (
    YouTubeQuotaLedger,
    YouTubeTrendProvider,
    score_youtube_attention,
)


FIXED_NOW = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


def _search_response(prefix: str, count: int, suffix: str) -> dict:
    ids = [f"{prefix}-{suffix}-{index}" for index in range(count)]
    return {
        "pageInfo": {"totalResults": count},
        "items": [{"id": {"videoId": item}} for item in ids],
    }


class FakeYouTubeClient:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params), timeout))
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if url.endswith("/search"):
            suffix = "recent" if "publishedAfter" in params and params["publishedAfter"] > "2026-10-03" else "baseline"
            return FakeResponse(_search_response(params["q"], 2, suffix))
        ids = params["id"].split(",")
        return FakeResponse({"items": [{"id": item, "statistics": {"viewCount": "1000"}} for item in ids]})

    def close(self):
        pass


def _provider(tmp_path: Path, client=None, **kwargs) -> YouTubeTrendProvider:
    return YouTubeTrendProvider(
        tmp_path / "clips.db", api_key="test-key", client=client or FakeYouTubeClient(),
        now=kwargs.pop("now", lambda: FIXED_NOW), min_request_interval_sec=0,
        **kwargs,
    )


def test_youtube_missing_key_returns_error_signal_and_single_warning(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("clipfinder.trends.youtube.resolve_youtube_api_key", lambda: None)
    provider = YouTubeTrendProvider(tmp_path / "clips.db", client=FakeYouTubeClient())

    signals = provider.lookup(["one", "two"], "US", "en", "7d")

    assert [signal.error for signal in signals] == ["missing_api_key", "missing_api_key"]
    assert all(not signal.ok for signal in signals)
    assert len(provider.warnings) == 1
    assert "YOUTUBE_API_KEY" in provider.warnings[0]


def test_youtube_queries_recent_and_baseline_and_saves_raw_counts(tmp_path) -> None:
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client)

    signal = provider.lookup(["sample phrase"], "US", "en", "7d")[0]

    assert signal.ok
    assert signal.provider == "youtube"
    assert signal.raw["recent_total_results_approx"] == 2
    assert signal.raw["baseline_total_results_approx"] == 2
    assert signal.raw["recent_aggregate_views_sampled"] == 2000
    assert signal.raw["baseline_aggregate_views_sampled"] == 2000
    assert signal.raw["quota_units_spent"] == 3
    assert len(client.calls) == provider.requests_made == provider.units_spent == 3
    assert YouTubeQuotaLedger(tmp_path / "clips.db", now=lambda: FIXED_NOW).current() == 3
    assert all(params["key"] == "test-key" for _url, params, _timeout in client.calls)


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ((0, 0, 7, 0, 0, 90), 0),
        ((50, 100000, 1, 0, 0, 90), 100),
    ],
)
def test_youtube_formula_boundaries(inputs, expected) -> None:
    score, details = score_youtube_attention(*inputs)
    assert score == expected
    assert details["all_zero"] is (expected == 0)


def test_youtube_quota_ledger_persists_and_resets_at_pacific_midnight(tmp_path) -> None:
    database_path = tmp_path / "clips.db"
    before_midnight = datetime(2026, 10, 4, 6, 59, tzinfo=timezone.utc)
    first = YouTubeQuotaLedger(database_path, now=lambda: before_midnight)
    second = YouTubeQuotaLedger(database_path, now=lambda: before_midnight)

    assert first.reserve(3, 10) == (True, 3, 0)
    assert second.current() == 3
    assert second.reserve(3, 5) == (False, 3, 0)

    after_midnight = before_midnight + timedelta(minutes=2)
    next_day = YouTubeQuotaLedger(database_path, now=lambda: after_midnight)
    assert next_day.current() == 0
    assert next_day.reserve(2, 5) == (True, 2, 0)
    assert next_day.current() == 2


def test_youtube_per_run_unit_cap_stops_before_unbudgeted_request(tmp_path) -> None:
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client, max_units_per_run=2)

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert not signal.ok
    assert "max_units_per_run" in (signal.error or "")
    assert len(client.calls) == provider.units_spent == 2
    assert "phrase" in provider.warnings[0]


def test_youtube_daily_cap_persists_across_provider_instances(tmp_path) -> None:
    database_path = tmp_path / "clips.db"
    ledger = YouTubeQuotaLedger(database_path, now=lambda: FIXED_NOW)
    assert ledger.reserve(2, 2) == (True, 2, 0)
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client, max_units_per_day=2)

    signal = provider.lookup(["phrase", "next phrase"], "US", "en", "7d")[0]

    assert not signal.ok
    assert provider.requests_made == 0
    assert client.calls == []
    assert "daily unit cap" in provider.warnings[0]
    assert "phrase" in provider.warnings[0]


def test_youtube_search_call_daily_cap_is_separate_from_units(tmp_path) -> None:
    database_path = tmp_path / "clips.db"
    ledger = YouTubeQuotaLedger(database_path, now=lambda: FIXED_NOW)
    assert ledger.reserve(1, 100, search_calls=1, search_daily_cap=1) == (True, 1, 1)
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client, max_search_calls_per_day=1)

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert not signal.ok
    assert provider.requests_made == provider.units_spent == 0
    assert client.calls == []
    assert "search.list cap" in provider.warnings[0]


def test_youtube_quota_exceeded_stops_without_retry_and_names_skipped_terms(tmp_path) -> None:
    quota = FakeResponse({"error": {"message": "Daily quota exceeded", "errors": [{"reason": "quotaExceeded"}]}}, 403)
    client = FakeYouTubeClient([quota])
    provider = _provider(tmp_path, client)

    signals = provider.lookup(["one", "two", "three"], "US", "en", "7d")

    assert len(client.calls) == provider.requests_made == 1
    assert [signal.error for signal in signals] == ["quota_exceeded"] * 3
    assert len(provider.warnings) == 1
    assert "two, three" in provider.warnings[0]


def test_youtube_nonquota_429_uses_fake_clock_backoff(tmp_path) -> None:
    delays = []
    client = FakeYouTubeClient([
        FakeResponse({"error": {"message": "try later"}}, 429),
        FakeResponse(_search_response("phrase", 0, "recent")),
        FakeResponse(_search_response("phrase", 0, "baseline")),
    ])
    provider = _provider(tmp_path, client, sleep=delays.append)

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert signal.ok
    assert delays == [1]
    assert provider.requests_made == 3
    assert provider.units_spent == 3


def test_youtube_cache_hit_spends_no_requests_or_units(tmp_path) -> None:
    database_path = tmp_path / "clips.db"
    cache = TrendCache(database_path)
    cache.set(TrendSignal(
        term="phrase", provider="youtube", geo="US", language="en", timeframe="7d",
        value_0_100=42, raw={"cached": True}, fetched_at=FIXED_NOW, ok=True,
    ), "en")
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client, cache=cache)

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert signal.value_0_100 == 42
    assert signal.raw["cached"] is True
    assert provider.requests_made == provider.units_spent == 0
    assert client.calls == []


def test_youtube_cache_hit_does_not_require_api_key(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "clips.db"
    cache = TrendCache(database_path)
    cache.set(TrendSignal(
        term="phrase", provider="youtube", geo="US", language="en", timeframe="7d",
        value_0_100=42, raw={"cached": True}, fetched_at=FIXED_NOW, ok=True,
    ), "en")
    monkeypatch.setattr("clipfinder.trends.youtube.resolve_youtube_api_key", lambda: None)
    provider = YouTubeTrendProvider(
        database_path, cache=cache, client=FakeYouTubeClient(), now=lambda: FIXED_NOW,
    )

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert signal.ok and signal.raw["cached"] is True
    assert provider.warnings == []
    assert provider.requests_made == provider.units_spent == 0


def test_youtube_request_cap_applies_in_addition_to_unit_cap(tmp_path) -> None:
    client = FakeYouTubeClient()
    provider = _provider(tmp_path, client, max_requests_per_run=1)

    signal = provider.lookup(["phrase"], "US", "en", "7d")[0]

    assert not signal.ok
    assert provider.requests_made == provider.units_spent == 1
    assert "max_requests_per_run" in provider.warnings[0]