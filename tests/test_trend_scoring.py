from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipfinder.llm.base import CandidateClip
from clipfinder.analysis.chunking import TranscriptWindow
from clipfinder.analysis.runner import analyze_transcript
from clipfinder.models import Clip, Segment, SourceMetadata, Transcript
from clipfinder.progress import AnalysisCancelled
from clipfinder.scoring import apply_score_boosts
from clipfinder.storage import ClipStorage
from clipfinder.trends.extraction import candidate_id
from clipfinder.trends.relevance import judge_relevance
from clipfinder.trends.scoring import apply_trend_scores
from clipfinder.trends.base import TrendSignal


def make_clip(clip_id: str, start: float, score: float) -> Clip:
    return Clip(
        id=clip_id,
        video_id="video-1",
        start_seconds=start,
        end_seconds=start + 30,
        start_hms=f"00:00:{int(start):02d}",
        end_hms=f"00:00:{int(start + 30):02d}",
        duration=30,
        score=score,
        title=clip_id,
        hook="Hook",
        reason="Payoff",
        transcript_excerpt="Alpha and Beta are discussed",
    )


def candidate(start: float, title: str = "Candidate", excerpt: str = "Alpha and Beta are discussed") -> CandidateClip:
    return CandidateClip(
        start_seconds=start,
        end_seconds=start + 30,
        score=80,
        title=title,
        hook="Hook",
        reason="Payoff",
        transcript_excerpt=excerpt,
    )


def build_data(
    clips: list[Clip],
    term_specs: list[dict],
    signals: list[dict] | None = None,
    relevances: list[dict] | None = None,
) -> dict:
    candidates = []
    for clip in clips:
        candidates.append({
            "candidate_id": clip.id,
            "start_seconds": clip.start_seconds,
            "end_seconds": clip.end_seconds,
        })
    terms = []
    for spec in term_specs:
        terms.append({
            "term": spec["term"],
            "normalized_term": spec.get("normalized_term", spec["term"].casefold()),
            "surface_forms": spec.get("surface_forms", [spec["term"]]),
            "is_specific": spec.get("is_specific", True),
            "clip_ids": spec.get("clip_ids", [clips[0].id]),
        })
    if signals is None:
        signals = [
            {
                "term": spec["term"], "provider": "wikipedia", "geo": "US", "timeframe": "7d",
                "value_0_100": spec.get("signal", 100), "raw": {"views": 42}, "ok": spec.get("ok", True),
            }
            for spec in term_specs if spec.get("has_signal", True)
        ]
    if relevances is None:
        relevances = [{
            "candidate_id": clip.id,
            "trend_reason": "The clip focuses on this subject.",
            "terms": [
                {"term": spec["term"], "trend_relevance": spec.get("relevance", 100)}
                for spec in term_specs
            ],
        } for clip in clips]
    return {"candidates": candidates, "terms": terms, "signals": signals, "relevance": relevances}


def settings(**overrides) -> dict:
    return {
        "enabled": True,
        "trend_weight": 1,
        "trend_max_boost": 100,
        "min_transcript_score_for_boost": 0,
        "min_trend_relevance": 40,
        "language": "en",
        **overrides,
    }


def test_scoring_uses_max_contribution_not_sum_and_records_winner() -> None:
    clip = make_clip("clip-a", 0, 60)
    data = build_data([clip], [
        {"term": "Alpha", "normalized_term": "alpha", "signal": 90, "relevance": 80},
        {"term": "Beta", "normalized_term": "beta", "signal": 100, "relevance": 60},
    ])

    scored = apply_trend_scores(
        [clip], [Segment(text="Alpha and Beta are discussed", start=0, end=30)], data, settings(trend_weight=0.5)
    )[0]

    assert scored.base_score == 60
    assert scored.trend_score == 72
    assert scored.trend_boost == 36
    assert scored.score == 96
    assert "Alpha" in scored.trend_reason
    assert sum(term.qualified for term in scored.trend_terms) == 2


def test_tie_break_is_relevance_then_normalized_alphabetical() -> None:
    clip = make_clip("clip-a", 0, 50)
    data = build_data([clip], [
        {"term": "Zulu", "normalized_term": "zulu", "signal": 100, "relevance": 80},
        {"term": "Beta", "normalized_term": "beta", "signal": 100, "relevance": 80},
    ])

    scored = apply_trend_scores([clip], [Segment(text="Beta and Zulu", start=0, end=30)], data, settings())[0]

    assert "Beta" in scored.trend_reason
    assert scored.trend_score == 80


def test_equal_contribution_prefers_higher_relevance_before_term_name() -> None:
    clip = make_clip("clip-a", 0, 50)
    data = build_data([clip], [
        {"term": "Alpha", "normalized_term": "alpha", "signal": 90, "relevance": 80},
        {"term": "Zulu", "normalized_term": "zulu", "signal": 80, "relevance": 90},
    ])

    scored = apply_trend_scores([clip], [Segment(text="Alpha and Zulu", start=0, end=30)], data, settings())[0]

    assert scored.trend_score == 72
    assert "Zulu" in scored.trend_reason


def test_trend_boost_cap_and_threshold_guardrail() -> None:
    segment = [Segment(text="Alpha", start=0, end=30)]
    for base_score, expected_boost in [(49.99, 0), (50, 7), (50.01, 7)]:
        clip = make_clip(f"clip-{base_score}", 0, base_score)
        data = build_data([clip], [{"term": "Alpha", "signal": 100, "relevance": 100}])
        scored = apply_trend_scores(
            [clip], segment, data,
            settings(trend_weight=1, trend_max_boost=7, min_transcript_score_for_boost=50),
        )[0]
        assert scored.trend_boost == expected_boost
        if base_score < 50:
            assert "blocked" in scored.trend_reason


def test_final_score_is_clamped_at_100() -> None:
    clip = make_clip("clip-a", 0, 95)
    data = build_data([clip], [{"term": "Alpha", "signal": 100, "relevance": 100}])

    scored = apply_trend_scores(
        [clip], [Segment(text="Alpha", start=0, end=30)], data, settings(trend_weight=1, trend_max_boost=20)
    )[0]

    assert scored.trend_boost == 20
    assert scored.score == 100


def test_trend_boost_obeys_shared_signal_cap() -> None:
    clip = make_clip("clip-a", 0, 60)
    data = build_data([clip], [{"term": "Alpha", "signal": 100, "relevance": 100}])

    scored = apply_trend_scores(
        [clip],
        [Segment(text="Alpha", start=0, end=30)],
        data,
        settings(trend_weight=1, trend_max_boost=20, signals={"max_total_boost": 5}),
    )[0]

    assert scored.trend_boost == 5
    assert scored.score == 65
    assert "boost_capped=true" in scored.trend_reason


def test_shared_boost_cap_scales_sources_proportionally() -> None:
    boosts, capped = apply_score_boosts(
        60,
        [
            {"source": "trend", "raw_boost": 8, "cap": 10, "min_base_score": 50},
            {"source": "signals", "raw_boost": 4, "cap": 10, "min_base_score": 50},
        ],
    )

    assert boosts["trend"] == pytest.approx(20 / 3)
    assert boosts["signals"] == pytest.approx(10 / 3)
    assert capped is True


@pytest.mark.parametrize(
    ("source", "expected"),
    [("trend", {"trend": 6}), ("signals", {"signals": 6})],
)
def test_shared_boost_cap_defaults_to_largest_enabled_source_cap(source: str, expected: dict[str, float]) -> None:
    boosts, capped = apply_score_boosts(60, [{
        "source": source, "raw_boost": 8, "cap": 6, "min_base_score": 50,
    }])

    assert boosts == expected
    assert capped is False


def test_boost_guardrail_applies_independently_per_source() -> None:
    boosts, capped = apply_score_boosts(49, [
        {"source": "trend", "raw_boost": 8, "cap": 10, "min_base_score": 50},
        {"source": "signals", "raw_boost": 8, "cap": 10, "min_base_score": 40},
    ])

    assert boosts == {"trend": 0, "signals": 8}
    assert capped is False


def test_trend_refactor_preserves_golden_ordering_and_exports(tmp_path: Path) -> None:
    clips = [make_clip("clip-a", 0, 60), make_clip("clip-b", 40, 85)]
    data = build_data(clips, [
        {"term": "Alpha", "normalized_term": "alpha", "signal": 90, "relevance": 80, "clip_ids": ["clip-a"]},
        {"term": "Beta", "normalized_term": "beta", "signal": 100, "relevance": 70, "clip_ids": ["clip-b"]},
    ])

    scored = apply_trend_scores(
        clips,
        [Segment(text="Alpha and Beta are discussed", start=0, end=90)],
        data,
        settings(trend_weight=0.5, trend_max_boost=10, min_transcript_score_for_boost=50),
    )
    metadata = SourceMetadata(
        video_id="video-1", title="Trend golden", duration=90, source_url="https://youtu.be/video-1",
    )
    csv_path = ClipStorage.export_csv(scored, tmp_path / "clips.csv")
    markdown_path = ClipStorage.export_markdown(metadata, scored, tmp_path / "clips.md")

    assert [(clip.id, clip.base_score, clip.trend_boost, clip.score) for clip in scored] == [
        ("clip-b", 85, 10, 95), ("clip-a", 60, 10, 70),
    ]
    assert csv_path.read_bytes().decode("utf-8-sig") == (
        "id,video_id,start_seconds,end_seconds,start_hms,end_hms,duration,score,title,hook,reason,"
        "transcript_excerpt,url_with_timestamp,visual_summary,visual_score,visual_tags,base_score,trend_boost,"
        "trend_score,trend_terms,trend_reason\r\n"
        "clip-b,video-1,40.0,70.0,00:00:40,00:00:70,30.0,95.0,clip-b,Hook,Payoff,"
        "Alpha and Beta are discussed,,,,[],85.0,10.0,70.0,Beta:100.0:70.0,"
        "Winning term 'Beta' contributed 70.00. The clip focuses on this subject.\r\n"
        "clip-a,video-1,0.0,30.0,00:00:00,00:00:30,30.0,70.0,clip-a,Hook,Payoff,"
        "Alpha and Beta are discussed,,,,[],60.0,10.0,72.0,Alpha:90.0:80.0,"
        "Winning term 'Alpha' contributed 72.00. The clip focuses on this subject.\r\n"
    )
    assert markdown_path.read_bytes().decode("utf-8") == (
        "# Clips: Trend golden\r\n\r\nVideo ID: `video-1`\r\n\r\n## clip-b\r\n"
        "**00:00:40 - 00:00:70** (30.0s) | Score: 95/100 (base 85.0 + trend 10.0)\r\n\r\n"
        "**Hook:** Hook\r\n**Why it works:** Payoff\r\n> Alpha and Beta are discussed\r\n"
        "**Trend:** Winning term 'Beta' contributed 70.00. The clip focuses on this subject.\r\n\r\n"
        "## clip-a\r\n**00:00:00 - 00:00:30** (30.0s) | Score: 70/100 (base 60.0 + trend 10.0)\r\n\r\n"
        "**Hook:** Hook\r\n**Why it works:** Payoff\r\n> Alpha and Beta are discussed\r\n"
        "**Trend:** Winning term 'Alpha' contributed 72.00. The clip focuses on this subject.\r\n"
    )


@pytest.mark.parametrize(
    ("spec", "transcript", "stoplist", "expected"),
    [
        ({"term": "Alpha", "relevance": 100}, "No related phrase", [], "term_not_in_clip_transcript_range"),
        ({"term": "Alpha", "is_specific": False, "relevance": 100}, "Alpha", [], "term_not_specific"),
        ({"term": "Alpha", "relevance": 39}, "Alpha", [], "relevance_below_minimum"),
        ({"term": "Alpha", "relevance": 100, "ok": False}, "Alpha", [], "trend_signal_unavailable"),
        ({"term": "Alpha", "relevance": 100}, "Alpha", ["alpha"], "term_in_stoplist"),
        ({"term": "Today", "relevance": 100}, "Today", [], "term_in_stoplist"),
    ],
)
def test_each_qualification_failure_is_recorded(spec, transcript, stoplist, expected) -> None:
    clip = make_clip("clip-a", 0, 60)
    data = build_data([clip], [spec])

    scored = apply_trend_scores(
        [clip], [Segment(text=transcript, start=0, end=30)], data,
        settings(min_trend_relevance=40, term_stoplist=stoplist),
    )[0]

    assert scored.score == scored.base_score == 60
    assert scored.trend_boost == 0
    assert scored.trend_terms[0].qualified is False
    assert scored.trend_terms[0].disqualify_reason == expected


def test_alias_presence_qualifies_and_no_qualifying_terms_has_zero_boost() -> None:
    clip = make_clip("clip-a", 0, 60)
    alias_data = build_data([clip], [{
        "term": "GTA6", "normalized_term": "gta6", "surface_forms": ["GTA 6"],
        "signal": 80, "relevance": 75,
    }])
    alias_score = apply_trend_scores(
        [clip], [Segment(text="The GTA 6 launch", start=0, end=30)], alias_data, settings()
    )[0]
    assert alias_score.trend_terms[0].qualified
    assert alias_score.trend_score == 60

    no_data = build_data([clip], [{"term": "Alpha", "relevance": 10}])
    no_score = apply_trend_scores(
        [clip], [Segment(text="Alpha", start=0, end=30)], no_data, settings()
    )[0]
    assert no_score.score == no_score.base_score == 60
    assert no_score.trend_boost == 0


def test_disabled_or_failed_scoring_preserves_input_order_and_null_boost() -> None:
    clips = [make_clip("first", 30, 70), make_clip("second", 0, 70)]
    for config, data in [(settings(enabled=False), build_data(clips, [])), (settings(), {"error": "offline"})]:
        scored = apply_trend_scores(clips, [], data, config)
        assert [clip.id for clip in scored] == ["first", "second"]
        assert [clip.score for clip in scored] == [70, 70]
        assert all(clip.base_score == 70 and clip.trend_boost is None for clip in scored)


def test_stable_equal_final_scores_and_legitimate_reordering() -> None:
    earlier = make_clip("earlier", 0, 80)
    later = make_clip("later", 40, 90)
    tie_data = build_data([earlier, later], [{
        "term": "Alpha", "signal": 100, "relevance": 100, "clip_ids": ["earlier"],
    }])
    tie_result = apply_trend_scores(
        [later, earlier],
        [Segment(text="Alpha", start=0, end=30)],
        tie_data,
        settings(trend_weight=0.1, trend_max_boost=10),
    )
    assert [clip.id for clip in tie_result] == ["later", "earlier"]

    reorder_data = build_data([earlier, later], [{
        "term": "Alpha", "signal": 100, "relevance": 100, "clip_ids": ["earlier"],
    }])
    reordered = apply_trend_scores(
        [later, earlier],
        [Segment(text="Alpha", start=0, end=30)],
        reorder_data,
        settings(trend_weight=1, trend_max_boost=30),
    )
    assert [clip.id for clip in reordered] == ["earlier", "later"]


def test_relevance_batches_context_repair_strict_output_and_cache(tmp_path: Path) -> None:
    candidates = [candidate(index * 40, title=f"Candidate {index}") for index in range(4)]
    terms_by_candidate = {
        candidate_id(item): [{"term": "Alpha", "surface_forms": ["Alpha"]}, {"term": "Beta", "surface_forms": ["Beta"]}]
        for item in candidates
    }
    provider = Mock()
    actual_calls: list[str] = []
    pending_judgments: list[dict] = []

    def complete(system: str, prompt: str) -> str:
        actual_calls.append(prompt)
        if "Repair this" in prompt:
            return json.dumps({"candidates": pending_judgments})
        data = json.loads(prompt)
        assert data["analysis_context"] == "Context matters"
        assert "boost" in system.lower()
        assert all(len(item["transcript_excerpt"]) <= 24 for item in data["candidates"])
        judgments = [{
            "candidate_id": item["candidate_id"],
            "terms": [{"term": term["term"], "trend_relevance": 80} for term in item["terms"]],
            "trend_reason": "The clip focuses on these terms.",
        } for item in data["candidates"]]
        pending_judgments[:] = judgments
        if not any("Repair this" in call for call in actual_calls[:-1]):
            first = judgments[0]
            return json.dumps({"candidates": [{**first, "boost": 999, "score": 100}]})
        return json.dumps({"candidates": judgments})

    provider.complete.side_effect = complete
    cache = tmp_path / "analysis-cache"
    signals = [{"term": "Alpha", "value_0_100": 80}, {"term": "Beta", "value_0_100": 70}]
    results = judge_relevance(
        provider, candidates, terms_by_candidate, signals, "Context matters", cache,
        batch_size=3, excerpt_chars=24,
    )
    second = judge_relevance(
        provider, candidates, terms_by_candidate, signals, "Context matters", cache,
        batch_size=3, excerpt_chars=24,
    )

    assert len(results) == len(candidates)
    assert results == second
    assert provider.complete.call_count == 3
    assert len(list(cache.glob("trend-relevance-*.json"))) == 2
    assert all("score" not in judgment and "boost" not in judgment for judgment in results.values())
    assert "Do not add scores or boosts" in actual_calls[1]


def test_relevance_promotes_per_term_reasons_to_candidate_reason(tmp_path: Path) -> None:
    clip = candidate(0, title="AI art discussion")
    identifier = candidate_id(clip)
    supplied_terms = [
        {"term": "Midjourney"},
        {"term": "Stable Diffusion"},
        {"term": "AI art generation"},
        {"term": "image models"},
    ]
    provider = Mock()
    provider.complete.return_value = json.dumps({"candidates": [{
        "candidate_id": identifier,
        "terms": [
            {
                "term": term["term"],
                "trend_relevance": 72,
                "trend_reason": f"The excerpt discusses {term['term']} as a main topic.",
            }
            for term in supplied_terms
        ],
    }]})

    results = judge_relevance(
        provider, [clip], {identifier: supplied_terms}, [], "", tmp_path / "cache",
    )

    judgment = results[identifier]
    assert "Midjourney:" in judgment["trend_reason"]
    assert "image models:" in judgment["trend_reason"]
    assert len(judgment["trend_reason"]) <= 300
    assert all(set(term) == {"term", "trend_relevance"} for term in judgment["terms"])
    assert provider.complete.call_count == 1


def test_relevance_checks_cancellation_between_batches(tmp_path: Path) -> None:
    candidates = [candidate(index * 40, title=f"Candidate {index}") for index in range(4)]
    terms = {
        candidate_id(item): [{"term": "Alpha"}, {"term": "Beta"}]
        for item in candidates
    }
    provider = Mock()
    provider.complete.side_effect = lambda _system, prompt: json.dumps({
        "candidates": [{
            "candidate_id": item["candidate_id"],
            "terms": [{"term": term["term"], "trend_relevance": 80} for term in item["terms"]],
            "trend_reason": "Central subject.",
        } for item in json.loads(prompt)["candidates"]],
    })
    from threading import Event

    cancel_event = Event()

    def on_progress(_stage: str, _percent: int, _message: str) -> None:
        cancel_event.set()

    with pytest.raises(AnalysisCancelled):
        judge_relevance(
            provider, candidates, terms, [], "", tmp_path / "cache", batch_size=3,
            on_progress=on_progress, cancel_event=cancel_event,
        )
    provider.complete.assert_called_once()


def test_pipeline_boosts_after_snapping_without_changing_timestamps(tmp_path: Path, monkeypatch) -> None:
    transcript = Transcript(video_id="video-1", segments=[
        Segment(text="We discuss GTA 6 and Rockstar Games in detail.", start=0, end=60),
    ])
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=60)
    window = TranscriptWindow(0, 0, 600, tuple(transcript.segments), "[00:00:00] We discuss GTA 6")
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    mapped = CandidateClip(
        start_seconds=5,
        end_seconds=45,
        score=82,
        title="Mapped",
        hook="Hook",
        reason="Mapped reason",
        transcript_excerpt="We discuss GTA 6 and Rockstar Games in detail.",
    )
    identifier = candidate_id(mapped)
    provider = Mock()
    provider.complete.side_effect = [
        json.dumps({"clips": [mapped.model_dump()]}),
        json.dumps({"candidates": [{
            "candidate_id": identifier,
            "terms": [
                {"term": "GTA 6", "kind": "game", "is_specific": True},
                {"term": "Rockstar Games", "kind": "company", "is_specific": True},
            ],
        }]}),
        json.dumps({"candidates": [{
            "candidate_id": identifier,
            "terms": [
                {"term": "GTA 6", "trend_relevance": 95},
                {"term": "Rockstar Games", "trend_relevance": 60},
            ],
            "trend_reason": "The clip is primarily about GTA 6.",
        }]}),
        json.dumps({"clips": [{
            "start_seconds": 5,
            "end_seconds": 45,
            "score": 70,
            "title": "Ranked",
            "hook": "Hook",
            "reason": "Fresh payoff",
            "transcript_excerpt": "We discuss GTA 6 and Rockstar Games in detail.",
        }]}),
    ]

    class FakeTrendProvider:
        name = "wikipedia"
        warnings: list[str] = []

        def __init__(self, **_kwargs):
            pass

        def lookup(self, terms, geo, language, timeframe, cancel_event=None, on_progress=None):
            return [TrendSignal(
                term=term, provider="wikipedia", geo=geo, timeframe=timeframe,
                value_0_100=100, raw={"recent_mean_daily_views": 10000},
                fetched_at=datetime.now(timezone.utc),
                ok=True,
            ) for term in terms]

        def close(self):
            pass

    monkeypatch.setattr("clipfinder.trends.wikipedia.WikipediaTrendProvider", FakeTrendProvider)
    result = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "video-1" / "analysis-cache",
        min_len=20,
        max_len=90,
        padding=0.5,
        context="A video about the GTA launch.",
        trends_settings={
            "enabled": True,
            "provider": "wikipedia",
            "user_agent": "ClipFinder/1.0 (contact: test@example.invalid)",
            "trend_weight": 0.2,
            "trend_max_boost": 10,
            "min_transcript_score_for_boost": 50,
            "min_trend_relevance": 40,
        },
    )

    clip = result[0]
    assert clip.base_score == 70
    assert clip.trend_score == 95
    assert clip.trend_boost == 10
    assert clip.score == 80
    assert (clip.start_seconds, clip.end_seconds) == (0, 60)
    assert "GTA 6" in clip.trend_reason