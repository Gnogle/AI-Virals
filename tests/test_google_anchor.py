from clipfinder.trends.google_anchor import select_google_anchor


class FakeProvider:
    model = "test-model"
    base_url = "http://localhost/v1"
    max_tokens = 256
    reasoning_effort = "low"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.responses.pop(0)


def test_google_anchor_uses_topic_context_and_reuses_cache(tmp_path) -> None:
    provider = FakeProvider(['{"anchor_term":"indie horror games"}'])
    topics = [
        {"term": "Silent Hill f", "kind": "game", "clip_ids": ["a", "b"]},
        {"term": "Konami", "kind": "company", "clip_ids": ["a"]},
    ]

    anchor, cached = select_google_anchor(
        provider, topics, "A discussion of a new horror game", tmp_path, "YouTube",
    )
    cached_anchor, was_cached = select_google_anchor(
        provider, topics, "A discussion of a new horror game", tmp_path, "YouTube",
    )

    assert anchor == cached_anchor == "indie horror games"
    assert cached is False and was_cached is True
    assert len(provider.calls) == 1
    assert "Silent Hill f" in provider.calls[0][1]
    assert "new horror game" in provider.calls[0][1]


def test_google_anchor_repairs_invalid_json_once(tmp_path) -> None:
    provider = FakeProvider([
        "not json",
        '{"anchor_term":"women\'s basketball"}',
    ])

    anchor, cached = select_google_anchor(
        provider, [{"term": "WNBA playoffs", "kind": "sport", "clip_ids": ["a"]}],
        "Basketball analysis", tmp_path, "YouTube",
    )

    assert anchor == "women's basketball"
    assert cached is False
    assert len(provider.calls) == 2
    assert "Repair" in provider.calls[1][1]


def test_google_anchor_rejects_term_duplicates(tmp_path) -> None:
    import pytest

    provider = FakeProvider(['{"anchor_term":"WNBA playoffs"}'])

    with pytest.raises(ValueError, match="identical to an extracted trend term"):
        select_google_anchor(
            provider, [{"term": "WNBA playoffs", "kind": "sport", "clip_ids": ["a"]}],
            "Basketball analysis", tmp_path, "YouTube",
        )


def test_google_stage_uses_and_reuses_generated_anchor_cache(tmp_path, monkeypatch) -> None:
    from datetime import datetime, timezone
    from unittest.mock import Mock

    from clipfinder.llm.base import CandidateClip
    from clipfinder.trends.base import TrendSignal
    from clipfinder.trends.extraction import ExtractedTerm, candidate_id
    from clipfinder.trends.runner import run_trends_stage
    from clipfinder.trends.terms import normalize_term

    candidate = CandidateClip(
        start_seconds=0, end_seconds=30, score=80, title="A game reveal",
        hook="A reveal", reason="A payoff", transcript_excerpt="Elden Ring expansion news.",
    )
    extracted = Mock(return_value={candidate_id(candidate): [
        ExtractedTerm(term="Elden Ring", kind="game", is_specific=True),
        ExtractedTerm(term="Shadow of the Erdtree", kind="expansion", is_specific=True),
    ]})
    select_anchor = Mock(return_value=("Elden Ring expansion", False))
    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", extracted)
    monkeypatch.setattr("clipfinder.trends.google_anchor.select_google_anchor", select_anchor)
    monkeypatch.setattr("clipfinder.trends.relevance.judge_relevance", Mock(return_value={}))
    created = []

    class FakeTrendProvider:
        warnings = []
        requests_made = 1

        def __init__(self, cache, anchor):
            self.cache = cache
            self.anchor = anchor

        def lookup(self, terms, geo, language, timeframe, *_args, **_kwargs):
            signals = [TrendSignal(
                term=term, provider="google_trends", geo=geo, language=language,
                timeframe=timeframe, value_0_100=50, raw={},
                fetched_at=datetime.now(timezone.utc), ok=True,
            ) for term in terms]
            for signal in signals:
                self.cache.set(
                    signal, language,
                    provider_key=f"google_trends:{normalize_term(self.anchor)}",
                )
            return signals

        def close(self):
            pass

    def factory(provider_name, settings, cache):
        created.append((provider_name, settings["google_anchor_term"]))
        return FakeTrendProvider(cache, settings["google_anchor_term"])

    monkeypatch.setattr("clipfinder.trends.registry.create_trend_provider", factory)
    settings = {
        "provider": "google_trends", "google_auto_anchor": True,
        "google_anchor_term": "YouTube", "geo": "US", "language": "en",
        "timeframe": "7d",
    }
    cache_dir = tmp_path / "analysis-cache"
    output_path = tmp_path / "results" / "trends.json"
    llm_provider = Mock()

    first = run_trends_stage(
        [candidate], llm_provider, "A gaming video", settings, cache_dir, output_path,
        tmp_path / "clips.db",
    )
    second = run_trends_stage(
        [candidate], llm_provider, "A gaming video", settings, cache_dir, output_path,
        tmp_path / "clips.db",
    )

    assert first["google_anchor_term"] == "Elden Ring expansion"
    assert second["google_anchor_term"] == "Elden Ring expansion"
    assert created == [("google_trends", "Elden Ring expansion")]
    assert select_anchor.call_count == 1
    assert extracted.call_count == 1


def test_google_stage_falls_back_when_anchor_generation_fails(tmp_path, monkeypatch) -> None:
    from unittest.mock import Mock

    from clipfinder.llm.base import CandidateClip
    from clipfinder.trends.extraction import ExtractedTerm, candidate_id
    from clipfinder.trends.runner import run_trends_stage

    candidate = CandidateClip(
        start_seconds=0, end_seconds=30, score=80, title="A game reveal",
        hook="A reveal", reason="A payoff", transcript_excerpt="Elden Ring expansion news.",
    )
    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", Mock(return_value={
        candidate_id(candidate): [ExtractedTerm(term="Elden Ring", kind="game", is_specific=True)],
    }))
    monkeypatch.setattr(
        "clipfinder.trends.google_anchor.select_google_anchor",
        Mock(side_effect=RuntimeError("anchor endpoint failed")),
    )
    selected = []

    class FakeTrendProvider:
        warnings = []
        requests_made = 0

        def lookup(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    def factory(_provider_name, settings, _cache):
        selected.append(settings["google_anchor_term"])
        return FakeTrendProvider()

    monkeypatch.setattr("clipfinder.trends.registry.create_trend_provider", factory)
    result = run_trends_stage(
        [candidate], Mock(), "A gaming video", {
            "provider": "google_trends", "google_auto_anchor": True,
            "google_anchor_term": "YouTube",
        }, tmp_path / "cache", tmp_path / "trends.json", tmp_path / "clips.db",
    )

    assert selected == ["YouTube"]
    assert any("using configured fallback 'YouTube'" in warning for warning in result["warnings"])


def test_google_stage_can_disable_automatic_anchor_selection(tmp_path, monkeypatch) -> None:
    from unittest.mock import Mock

    from clipfinder.llm.base import CandidateClip
    from clipfinder.trends.extraction import ExtractedTerm, candidate_id
    from clipfinder.trends.runner import run_trends_stage

    candidate = CandidateClip(
        start_seconds=0, end_seconds=30, score=80, title="A game reveal",
        hook="A reveal", reason="A payoff", transcript_excerpt="Elden Ring expansion news.",
    )
    monkeypatch.setattr("clipfinder.trends.extraction.extract_candidate_terms", Mock(return_value={
        candidate_id(candidate): [ExtractedTerm(term="Elden Ring", kind="game", is_specific=True)],
    }))
    select_anchor = Mock(side_effect=AssertionError("automatic selector must be disabled"))
    monkeypatch.setattr("clipfinder.trends.google_anchor.select_google_anchor", select_anchor)
    monkeypatch.setattr("clipfinder.trends.relevance.judge_relevance", Mock(return_value={}))
    selected = []

    class FakeTrendProvider:
        warnings = []
        requests_made = 0

        def lookup(self, *_args, **_kwargs):
            return []

        def close(self):
            pass

    def factory(_provider_name, settings, _cache):
        selected.append(settings["google_anchor_term"])
        return FakeTrendProvider()

    monkeypatch.setattr("clipfinder.trends.registry.create_trend_provider", factory)
    result = run_trends_stage(
        [candidate], Mock(), "A gaming video", {
            "provider": "google_trends", "google_auto_anchor": False,
            "google_anchor_term": "Game releases",
        }, tmp_path / "cache", tmp_path / "trends.json", tmp_path / "clips.db",
    )

    assert selected == ["Game releases"]
    assert result["google_anchor_term"] == "Game releases"
    assert select_anchor.call_count == 0