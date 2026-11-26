from __future__ import annotations

import builtins
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from clipfinder.analysis.chunking import TranscriptWindow
from clipfinder.analysis.runner import analyze_transcript
from clipfinder.llm.base import CandidateClip
from clipfinder.llm.base import ContextLengthError
from clipfinder.models import Segment, SourceMetadata, Transcript
from clipfinder.progress import AnalysisCancelled
from clipfinder.trends.base import TrendSignal
from clipfinder.trends.cache import TrendCache
from clipfinder.trends.extraction import candidate_id, extract_candidate_terms, parse_extraction_response
from clipfinder.trends.terms import filter_and_dedupe_terms, normalize_term, term_in_range
from clipfinder.trends.runner import run_trends_stage
from clipfinder.trends.wikipedia import WikipediaTrendProvider, score_pageviews


def make_candidate(index: int = 0, score: float = 80, excerpt: str = "A specific moment about GTA 6.") -> CandidateClip:
    return CandidateClip(
        start_seconds=index * 40,
        end_seconds=index * 40 + 30,
        score=score,
        title=f"Moment {index}",
        hook="A strong hook",
        reason="A payoff",
        transcript_excerpt=excerpt,
    )


def _transport(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _provider(client, **kwargs) -> WikipediaTrendProvider:
    return WikipediaTrendProvider(
        "ClipFinder/0.1 (contact: tests@example.invalid)",
        client=client,
        min_request_interval_sec=0,
        **kwargs,
    )


def test_normalize_dedupe_stoplist_and_term_caps() -> None:
    assert normalize_term("  ＧＴＡ 6!!! ") == "gta6"
    extracted = [
        ("a", 90, SimpleNamespace(term="GTA 6", kind="game", is_specific=True)),
        ("b", 70, SimpleNamespace(term="gta6", kind="game", is_specific=True)),
        ("c", 95, SimpleNamespace(term="Today", kind="topic", is_specific=True)),
        ("d", 100, SimpleNamespace(term="12345", kind="topic", is_specific=True)),
        ("e", 100, SimpleNamespace(term="Specific Entity", kind="topic", is_specific=False)),
        ("f", 88, SimpleNamespace(term="Custom Block", kind="topic", is_specific=True)),
        ("g", 50, SimpleNamespace(term="Rare Product", kind="product", is_specific=True)),
    ]

    records = filter_and_dedupe_terms(extracted, max_terms=1, stoplist=["custom block"])

    assert len(records) == 1
    assert records[0].normalized_term == "gta6"
    assert records[0].surface_forms == ["GTA 6", "gta6"]
    assert records[0].clip_ids == ["a", "b"]


def test_term_in_range_matches_normalized_surface_aliases_only_in_range() -> None:
    segments = [
        Segment(text="The GTA 6 trailer is here", start=10, end=15),
        Segment(text="Grand Theft Auto VI looks good", start=40, end=48),
    ]

    assert term_in_range("gta6", segments, 0, 20)
    assert term_in_range("GTA 6", segments, 35, 50, surface_forms=["Grand Theft Auto VI"])
    assert not term_in_range("gta6", segments, 20, 35)
    assert not term_in_range("GTA", [Segment(text="tangential", start=0, end=5)], 0, 5)


def test_extraction_validation_repair_retry() -> None:
    provider = Mock()
    provider.complete.side_effect = [
        "not json",
        '{"candidates":[{"candidate_id":"id","terms":['
        '{"term":"GTA 6","kind":"game","is_specific":true},'
        '{"term":"Rockstar Games","kind":"company","is_specific":true}]}]}',
    ]

    parsed = parse_extraction_response(provider, provider.complete("system", "prompt"), "rules")

    assert [term.term for term in parsed.candidates[0].terms] == ["GTA 6", "Rockstar Games"]
    assert provider.complete.call_count == 2
    assert "Repair this response" in provider.complete.call_args.args[1]


def test_extraction_batches_context_limits_excerpt_and_cache(tmp_path: Path) -> None:
    candidates = [make_candidate(i, excerpt=("x" * 120)) for i in range(5)]
    provider = Mock()

    def answer(_system: str, prompt: str) -> str:
        payload = json.loads(prompt)
        assert payload["analysis_context"] == "A game launch"
        assert all(len(item["transcript_excerpt"]) <= 32 for item in payload["candidates"])
        return json.dumps({
            "candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "terms": [
                        {"term": "GTA 6", "kind": "game", "is_specific": True},
                        {"term": "Rockstar Games", "kind": "company", "is_specific": True},
                    ],
                }
                for item in payload["candidates"]
            ]
        })

    provider.complete.side_effect = answer
    cache_dir = tmp_path / "analysis-cache"
    extracted = extract_candidate_terms(provider, candidates, "A game launch", cache_dir, 3, 32)
    again = extract_candidate_terms(provider, candidates, "A game launch", cache_dir, 3, 32)

    assert len(extracted) == len(candidates)
    assert extracted == again
    assert provider.complete.call_count == 2
    assert len(list(cache_dir.glob("trend-batch-*.json"))) == 2


def test_wikipedia_confident_match_fetches_pageviews_and_ignores_geo() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}})
        return httpx.Response(200, json={"items": []})

    client = _transport(handler)
    provider = _provider(client)
    signal = provider.lookup(["GTA 6"], "CA", "en", "7d")[0]

    assert signal.ok
    assert signal.raw["article_title"] == "GTA 6"
    assert len(requests) == 2
    assert "en.wikipedia.org" in str(requests[0].url)
    assert "CA" not in str(requests[0].url)
    assert requests[0].headers["user-agent"].startswith("python-httpx") is False
    client.close()


@pytest.mark.parametrize(
    ("page", "expected_error"),
    [
        ({"title": "GTA 6", "pageprops": {"disambiguation": ""}}, "no_confident_match"),
        ({"title": "Unrelated Topic"}, "no_confident_match"),
    ],
)
def test_wikipedia_rejects_disambiguation_and_unconfident_results(page, expected_error) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"query": {"pages": {"1": page}}})

    client = _transport(handler)
    provider = _provider(client)
    signal = provider.lookup(["GTA 6"], "US", "en", "7d")[0]

    assert not signal.ok
    assert signal.error == expected_error
    assert len(requests) == 1
    assert any("no confident article matches" in warning for warning in provider.warnings)
    client.close()


def test_pageview_formula_boundaries() -> None:
    assert score_pageviews(1, 1) == 0
    assert score_pageviews(100_000, 100_000) == 40
    assert score_pageviews(300_000, 100_000) == 100
    assert score_pageviews(300_000, 1) == 100


def test_wikipedia_requires_contact_user_agent() -> None:
    with pytest.raises(ValueError, match="replace REPLACE_WITH_CONTACT"):
        WikipediaTrendProvider("ClipFinder/0.1 (contact: REPLACE_WITH_CONTACT)")


def make_signal(
    term: str,
    fetched_at: datetime,
    ok: bool = True,
    error: str | None = None,
) -> TrendSignal:
    return TrendSignal(
        term=term,
        provider="wikipedia",
        geo="US",
        language="en",
        timeframe="7d",
        value_0_100=42 if ok else 0,
        raw={"recent_mean_daily_views": 123},
        fetched_at=fetched_at,
        ok=ok,
        error=error,
    )


def test_cache_hit_miss_expiry_and_negative_ttl(tmp_path: Path) -> None:
    cache = TrendCache(tmp_path / "clips.db", ttl_hours=24, negative_ttl_hours=6)
    fetched = datetime(2026, 10, 4, tzinfo=timezone.utc)
    assert cache.get("wikipedia", "GTA 6", "US", "en", "7d", fetched) is None
    cache.set(make_signal("GTA 6", fetched))
    cache.set(make_signal("No result", fetched, ok=False, error="no_confident_match"))
    cache.set(make_signal("Transient", fetched, ok=False, error="HTTP 503"))

    assert cache.get("wikipedia", "gta6", "US", "en", "7d", fetched + timedelta(hours=23)) is not None
    assert cache.get("wikipedia", "GTA 6", "US", "en", "7d", fetched + timedelta(hours=24)) is None
    assert cache.get("wikipedia", "No result", "US", "en", "7d", fetched + timedelta(hours=5)) is not None
    assert cache.get("wikipedia", "No result", "US", "en", "7d", fetched + timedelta(hours=6)) is None
    assert cache.get("wikipedia", "Transient", "US", "en", "7d", fetched) is None


def test_cache_database_error_disables_cache_and_records_warning(tmp_path: Path, monkeypatch) -> None:
    database = tmp_path / "clips.db"
    database.touch()
    cache = TrendCache(database)
    monkeypatch.setattr("clipfinder.trends.cache.sqlite3.connect", Mock(side_effect=sqlite3.OperationalError("locked")))

    assert cache.get("wikipedia", "GTA 6", "US", "en", "7d") is None
    cache.set(make_signal("GTA 6", datetime.now(timezone.utc)))

    assert cache.enabled is False
    assert len(cache.warnings) == 1
    assert "cache disabled" in cache.warnings[0]


def test_cached_terms_do_not_count_against_request_cap(tmp_path: Path) -> None:
    cache = TrendCache(tmp_path / "clips.db")
    cache.set(make_signal("Cached article", datetime.now(timezone.utc)))
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "New article"}}}})
        return httpx.Response(200, json={"items": []})

    client = _transport(handler)
    provider = _provider(client, cache=cache, max_requests_per_run=2)
    signals = provider.lookup(["Cached article", "New article"], "US", "en", "7d")

    assert [signal.term for signal in signals] == ["Cached article", "New article"]
    assert provider.requests_made == 2
    assert len(calls) == 2
    client.close()


def test_request_cap_stops_gracefully_and_logs_skipped_terms(caplog) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}})
        return httpx.Response(200, json={"items": []})

    client = _transport(handler)
    provider = _provider(client, max_requests_per_run=2)
    signals = provider.lookup(["GTA 6", "Minecraft"], "US", "en", "7d")

    assert len(signals) == 1
    assert provider.requests_made == 2
    assert "Minecraft" in caplog.text
    assert any("request cap reached" in warning for warning in provider.warnings)
    client.close()


def test_initial_connection_failure_stops_without_retrying_terms() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ConnectError("offline", request=request)

    client = _transport(handler)
    provider = _provider(client)
    signals = provider.lookup(["GTA 6", "Minecraft"], "US", "en", "7d")

    assert len(signals) == 1
    assert signals[0].ok is False
    assert provider.skipped_terms == ["Minecraft"]
    assert len(calls) == provider.requests_made == 1
    assert any("unreachable on the first request" in warning for warning in provider.warnings)
    client.close()


def test_circuit_breaker_skips_remaining_terms_after_consecutive_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("gsrsearch") == "Missing":
            return httpx.Response(200, json={"query": {"pages": {}}})
        raise httpx.ConnectError("network down", request=request)

    client = _transport(handler)
    provider = _provider(client, max_consecutive_failures=2, sleep=lambda _delay: None)
    signals = provider.lookup(["Missing", "GTA 6", "Minecraft"], "US", "en", "7d")

    assert [signal.term for signal in signals] == ["Missing", "GTA 6"]
    assert signals[0].error == "no_confident_match"
    assert provider.skipped_terms == ["Minecraft"]
    assert any("circuit breaker opened" in warning for warning in provider.warnings)
    client.close()


def test_individual_http_failure_does_not_prevent_later_term() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("gsrsearch") == "Broken":
            return httpx.Response(404, request=request)
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}})
        return httpx.Response(200, json={"items": []})

    client = _transport(handler)
    provider = _provider(client)
    signals = provider.lookup(["Broken", "GTA 6"], "US", "en", "7d")

    assert [signal.ok for signal in signals] == [False, True]
    assert any("term 'Broken'" in warning for warning in provider.warnings)
    client.close()


def test_exhausted_rate_limit_warns_and_continues_to_next_term() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("gsrsearch") == "Limited":
            return httpx.Response(429, headers={"Retry-After": "0"}, request=request)
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}})
        return httpx.Response(200, json={"items": []})

    client = _transport(handler)
    provider = _provider(client, sleep=lambda _delay: None)
    signals = provider.lookup(["Limited", "GTA 6"], "US", "en", "7d")

    assert [signal.ok for signal in signals] == [False, True]
    assert any("rate-limited term 'Limited'" in warning for warning in provider.warnings)
    client.close()


def test_429_retry_after_is_honored(monkeypatch) -> None:
    responses = iter([
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}}),
        httpx.Response(200, json={"items": []}),
    ])
    sleep = Mock()

    def handler(_request: httpx.Request) -> httpx.Response:
        return next(responses)

    monkeypatch.setattr("clipfinder.trends.wikipedia.time.monotonic", lambda: 100.0)
    client = _transport(handler)
    provider = _provider(client, sleep=sleep)
    signal = provider.lookup(["GTA 6"], "US", "en", "7d")[0]

    assert signal.ok
    assert provider.requests_made == 3
    sleep.assert_called_once_with(3.0)
    client.close()


def test_cancellation_between_search_and_pageviews() -> None:
    cancel = Event()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/w/api.php")
        cancel.set()
        return httpx.Response(200, json={"query": {"pages": {"1": {"title": "GTA 6"}}}})

    client = _transport(handler)
    provider = _provider(client)

    with pytest.raises(AnalysisCancelled):
        provider.lookup(["GTA 6"], "US", "en", "7d", cancel)

    assert provider.requests_made == 1
    client.close()


def test_disabled_trend_stage_never_imports_trend_modules(tmp_path: Path, monkeypatch) -> None:
    transcript = Transcript(video_id="video-1", segments=[Segment(text="A complete moment with a clear payoff.", start=0, end=60)])
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=60)
    window = TranscriptWindow(0, 0, 600, tuple(transcript.segments), "[00:00:00] A complete moment")
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [
        '{"clips":[{"start_seconds":5,"end_seconds":40,"score":80,"title":"Mapped",'
        '"hook":"Strong hook","reason":"Payoff","transcript_excerpt":"The moment lands"}]}',
        '{"clips":[{"start_seconds":5,"end_seconds":40,"score":95,"title":"Ranked",'
        '"hook":"Strong hook","reason":"Payoff","transcript_excerpt":"The moment lands"}]}',
    ]
    original_import = builtins.__import__

    def import_guard(name, *args, **kwargs):
        if name.startswith("clipfinder.trends"):
            raise AssertionError("trend modules were imported while trends were disabled")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_guard)

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "analysis-cache",
        min_len=20, max_len=90, trends_settings={"enabled": False},
    )

    assert clips[0].score == 95
    assert not (tmp_path / "trends.json").exists()


def test_trend_failure_keeps_ranking_and_writes_stage_data(tmp_path: Path, monkeypatch) -> None:
    transcript = Transcript(video_id="video-1", segments=[Segment(text="A complete moment with a clear payoff.", start=0, end=60)])
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=60)
    window = TranscriptWindow(0, 0, 600, tuple(transcript.segments), "[00:00:00] A complete moment")
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    mapped = make_candidate(excerpt="A complete moment with a clear payoff.")
    provider = Mock()
    provider.complete.side_effect = [
        json.dumps({"clips": [mapped.model_dump()]}),
        json.dumps({"candidates": [{
            "candidate_id": candidate_id(mapped),
            "terms": [
                {"term": "GTA 6", "kind": "game", "is_specific": True},
                {"term": "Rockstar Games", "kind": "company", "is_specific": True},
            ],
        }]}),
        json.dumps({"clips": [{
            "start_seconds": 5, "end_seconds": 40, "score": 95, "title": "Ranked",
            "hook": "Strong hook", "reason": "Payoff", "transcript_excerpt": "The moment lands",
        }]}),
    ]

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "video-1" / "analysis-cache",
        min_len=20,
        max_len=90,
        trends_settings={
            "enabled": True,
            "provider": "wikipedia",
            "user_agent": "ClipFinder/0.1 (contact: REPLACE_WITH_CONTACT)",
        },
    )

    trend_data = json.loads((tmp_path / "video-1" / "trends.json").read_text(encoding="utf-8"))
    assert clips[0].score == 95
    assert clips[0].base_score == 95
    assert clips[0].trend_boost is None
    assert clips[0].trend_score is None
    assert clips[0].title == "Moment 0"
    assert trend_data["terms"][0]["clip_ids"] == [candidate_id(mapped)]
    assert trend_data["signals"] == []
    assert "replace REPLACE_WITH_CONTACT" in trend_data["error"]


@pytest.mark.parametrize(
    ("cached_text", "warning_fragment"),
    [("{not json", "unreadable trend-stage cache"), ('{"version":1}', "corrupt or stale")],
)
def test_corrupt_stage_cache_is_warned_and_rebuilt(tmp_path: Path, monkeypatch, cached_text, warning_fragment) -> None:
    output_path = tmp_path / "trends.json"
    output_path.write_text(cached_text, encoding="utf-8")
    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", Mock(return_value={}))

    result = run_trends_stage(
        [make_candidate()], Mock(), "", {"provider": "wikipedia"}, tmp_path / "cache",
        output_path, tmp_path / "clips.db",
    )

    rebuilt = json.loads(output_path.read_text(encoding="utf-8"))
    assert rebuilt["version"] == 2
    assert any(warning_fragment in warning for warning in result["warnings"])


def test_relevance_failure_keeps_successfully_looked_up_signals(tmp_path: Path, monkeypatch) -> None:
    candidate = make_candidate()
    identifier = candidate_id(candidate)
    from clipfinder.trends.extraction import ExtractedTerm

    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", Mock(return_value={
        identifier: [
            ExtractedTerm(term="GTA 6", kind="game", is_specific=True),
            ExtractedTerm(term="Rockstar Games", kind="company", is_specific=True),
        ],
    }))

    class FakeProvider:
        warnings = ["provider skipped one lookup"]

        def __init__(self, **_kwargs):
            pass

        def lookup(self, terms, geo, language, timeframe, _cancel=None, on_progress=None):
            return [TrendSignal(
                term=term, provider="wikipedia", geo=geo, timeframe=timeframe,
                value_0_100=75, raw={}, fetched_at=datetime.now(timezone.utc), ok=True,
            ) for term in terms]

        def close(self):
            pass

    monkeypatch.setattr("clipfinder.trends.wikipedia.WikipediaTrendProvider", FakeProvider)
    monkeypatch.setattr(
        "clipfinder.trends.relevance.judge_relevance",
        Mock(side_effect=RuntimeError("relevance endpoint failed")),
    )

    result = run_trends_stage(
        [candidate], Mock(), "context", {
            "provider": "wikipedia",
            "user_agent": "ClipFinder/1.0 (contact: test@example.invalid)",
        }, tmp_path / "cache", tmp_path / "trends.json", tmp_path / "clips.db",
    )

    assert result["error"] == "relevance endpoint failed"
    assert len(result["signals"]) == 2
    assert any("provider skipped one lookup" in warning for warning in result["warnings"])
    assert any("baseline scores retained" in warning for warning in result["warnings"])


def test_term_extraction_context_overflow_reports_estimate_and_stage(tmp_path: Path) -> None:
    provider = Mock()
    provider.complete.side_effect = ContextLengthError("maximum context length exceeded")

    result = run_trends_stage(
        [make_candidate()], provider, "", {
            "provider": "wikipedia",
            "user_agent": "ClipFinder/1.0 (contact: test@example.invalid)",
        }, tmp_path / "cache", tmp_path / "trends.json", tmp_path / "clips.db",
        context_settings={"window_min": 5, "local_llm": {"server_context_tokens": 4096}},
    )

    warning = " ".join(result["warnings"])
    assert "context overflow during trend term extraction" in warning
    assert "Estimated requirement is about" in warning
    assert "configured server context is 4,096" in warning


def test_stage_caps_candidates_by_current_score(tmp_path: Path, monkeypatch) -> None:
    high = make_candidate(1, score=95)
    low = make_candidate(0, score=40)
    extraction = Mock(return_value={})
    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", extraction)

    run_trends_stage(
        [low, high],
        Mock(),
        "context",
        {"max_candidates_for_trends": 1, "provider": "wikipedia"},
        tmp_path / "analysis-cache",
        tmp_path / "trends.json",
        tmp_path / "clips.db",
    )

    assert len(extraction.call_args.args[1]) == 1
    assert extraction.call_args.args[1][0].score == 95


def test_trends_lookup_command_is_registered() -> None:
    from clipfinder.cli import build_parser

    args = build_parser().parse_args([
        "trends-lookup", "term one", "term two", "--provider", "wikipedia", "--language", "en",
    ])

    assert args.command == "trends-lookup"
    assert args.terms == ["term one", "term two"]
    assert args.language == "en"