from datetime import datetime, timezone

from clipfinder.trends.base import TrendSignal
from clipfinder.trends.cache import TrendCache
from clipfinder.trends.diagnostics import test_trend_provider as run_provider_diagnostic


def test_google_provider_diagnostic_checks_anchor_scoped_cache(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "clips.db"
    cache = TrendCache(database_path)
    cached_signal = TrendSignal(
        term="Python", provider="google_trends", geo="US", language="en", timeframe="7d",
        value_0_100=42, raw={"cached": True}, fetched_at=datetime.now(timezone.utc), ok=True,
    )
    cache.set(cached_signal, "en", provider_key="google_trends:youtube")

    class FakeProvider:
        warnings = []
        requests_made = 0

        def lookup(self, *_args):
            return [cached_signal]

        def close(self):
            pass

    monkeypatch.setattr("clipfinder.trends.diagnostics.create_trend_provider", lambda *_args: FakeProvider())

    result = run_provider_diagnostic(
        {"provider": "google_trends", "google_anchor_term": "YouTube"}, database_path,
    )

    assert result["cached"] is True
    assert result["signal"]["raw"]["cached"] is True
    assert result["requests_made"] == 0


def test_youtube_provider_diagnostic_reports_missing_key_warning(tmp_path, monkeypatch) -> None:
    warning = "YouTube trend lookup requires YOUTUBE_API_KEY or a saved YouTube credential in Settings."

    class FakeProvider:
        warnings = [warning]
        requests_made = 0

        def lookup(self, _terms, geo, language, timeframe, _cancel_event):
            return [TrendSignal(
                term="Python", provider="youtube", geo=geo, language=language, timeframe=timeframe,
                value_0_100=0, fetched_at=datetime.now(timezone.utc), ok=False,
                error="missing_api_key",
            )]

        def close(self):
            pass

    monkeypatch.setattr("clipfinder.trends.diagnostics.create_trend_provider", lambda *_args: FakeProvider())

    result = run_provider_diagnostic({"provider": "youtube"}, tmp_path / "clips.db")

    assert result["signal"]["error"] == "missing_api_key"
    assert result["warnings"] == [warning]