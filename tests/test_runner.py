import json
from pathlib import Path
import sys
from threading import Event
from unittest.mock import Mock

import pytest

from clipfinder.analysis.chunking import TranscriptWindow
from clipfinder.analysis.prompts import map_system_prompt, map_user_prompt
from clipfinder.analysis.runner import _rank_candidates_in_batches, _window_cache_path, analyze_transcript
from clipfinder.llm.base import CandidateClip, ContextLengthError
from clipfinder.models import Clip, Segment, SignalTrack, SignalValue, SourceMetadata, Transcript
from clipfinder.progress import AnalysisCancelled
from clipfinder.visual.models import VisualObservation


def response(title: str, score: int) -> str:
    return (
        '{"clips":[{"start_seconds":5,"end_seconds":40,"score":'
        f'{score},"title":"{title}","hook":"Strong hook","reason":"Payoff",'
        '"transcript_excerpt":"The moment lands"}]}'
    )


def make_inputs() -> tuple[Transcript, SourceMetadata, TranscriptWindow]:
    segment = Segment(text="A complete short moment with a clear payoff.", start=0, end=60)
    transcript = Transcript(video_id="video-1", segments=[segment])
    metadata = SourceMetadata(
        video_id="video-1", title="Test", duration=60, webpage_url="https://youtu.be/video-1"
    )
    window = TranscriptWindow(0, 0, 600, (segment,), "[00:00:00] A complete moment")
    return transcript, metadata, window


def test_analyze_transcript_maps_reduces_snaps_and_caches(
    tmp_path: Path, monkeypatch
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 95)]
    cache_dir = tmp_path / "cache"

    clips = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)

    assert len(clips) == 1
    assert clips[0].title == "Mapped"
    assert clips[0].score == 95
    assert clips[0].start_seconds == 0
    assert clips[0].end_seconds == 60
    assert clips[0].url_with_timestamp == "https://youtu.be/video-1?t=0"
    cache_files = list(cache_dir.glob("window-0000-*.json"))
    assert len(cache_files) == 1
    assert cache_files[0].read_text(encoding="utf-8") == response("Mapped", 80)
    assert provider.complete.call_count == 2
    reduce_system = provider.complete.call_args_list[1].args[0]
    assert '"ranked_candidates":[{"candidate_index":1,"score":90}]' in reduce_system
    assert "return at most 10" in reduce_system


def test_final_ranking_splits_candidate_groups_after_context_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments = [
        Segment(text="A complete moment with a clear payoff.", start=0, end=60),
        Segment(text="Another complete moment with a clear payoff.", start=100, end=160),
    ]
    transcript = Transcript(video_id="video-1", segments=segments)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=200)
    window = TranscriptWindow(0, 0, 200, tuple(segments), "Two separate moments")
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    mapped = json.dumps({"clips": [
        {
            "start_seconds": 5, "end_seconds": 40, "score": 80, "title": "Candidate A",
            "hook": "Hook A", "reason": "Reason A", "transcript_excerpt": "Evidence A",
        },
        {
            "start_seconds": 105, "end_seconds": 140, "score": 80, "title": "Candidate B",
            "hook": "Hook B", "reason": "Reason B", "transcript_excerpt": "Evidence B",
        },
    ]})
    ranking_prompts: list[str] = []
    visual_observations = [
        VisualObservation(timestamp=20, description="Relevant observation A", visual_interest=80),
        VisualObservation(timestamp=120, description="Relevant observation B", visual_interest=85),
        *[
            VisualObservation(
                timestamp=500 + index,
                description=f"irrelevant-{index} " + ("x" * 500),
                visual_interest=10,
            )
            for index in range(40)
        ],
    ]

    def complete(_system_prompt: str, user_prompt: str) -> str:
        if "Transcript:" in user_prompt:
            return mapped
        ranking_prompts.append(user_prompt)
        if len(user_prompt) > 4000:
            raise ContextLengthError("request exceeds available context size")
        return '{"ranked_candidates":[{"candidate_index":1,"score":95}]}'

    provider = Mock()
    provider.complete.side_effect = complete

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "cache",
        min_len=20,
        max_len=90,
        visual_analyzer=lambda _candidates: visual_observations,
    )

    assert {clip.title for clip in clips} == {"Candidate A", "Candidate B"}
    assert len(ranking_prompts) == 3
    assert len(ranking_prompts[0]) > 4000
    assert all(len(prompt) < 4000 for prompt in ranking_prompts[1:])
    assert all("irrelevant-" not in prompt for prompt in ranking_prompts[1:])


def test_single_candidate_ranking_retries_without_optional_context() -> None:
    candidate = CandidateClip(
        start_seconds=5,
        end_seconds=40,
        score=80,
        title="Candidate",
        hook="Strong hook",
        reason="Clear payoff",
        transcript_excerpt="A compact excerpt",
    )
    prompts: list[str] = []

    def complete(_system_prompt: str, user_prompt: str) -> str:
        prompts.append(user_prompt)
        if "User-provided video context" in user_prompt:
            raise ContextLengthError("request exceeds available context size")
        return '{"ranked_candidates":[{"candidate_index":1,"score":92}]}'

    provider = Mock()
    provider.complete.side_effect = complete

    ranked = _rank_candidates_in_batches(
        [candidate], 1, 20, 90, provider, [], "A large user context", [], None,
    )

    assert ranked[0].score == 92
    assert len(prompts) == 2
    assert "User-provided video context" in prompts[0]
    assert "User-provided video context" not in prompts[1]


def test_ranked_descriptions_cannot_move_between_candidate_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments = [
        Segment(text="Evidence for moment A.", start=0, end=60),
        Segment(text="Evidence for moment B.", start=100, end=160),
    ]
    transcript = Transcript(video_id="video-1", segments=segments)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=200)
    window = TranscriptWindow(0, 0, 200, tuple(segments), "Two separate moments")
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    mapped = json.dumps({"clips": [
        {
            "start_seconds": 5, "end_seconds": 40, "score": 80, "title": "Moment A",
            "hook": "Hook A", "reason": "Reason A", "transcript_excerpt": "Evidence A",
        },
        {
            "start_seconds": 105, "end_seconds": 140, "score": 80, "title": "Moment B",
            "hook": "Hook B", "reason": "Reason B", "transcript_excerpt": "Evidence B",
        },
    ]})
    ranked = json.dumps({"clips": [
        {
            "start_seconds": 5, "end_seconds": 40, "score": 95, "title": "Moment B",
            "hook": "Hook B", "reason": "Reason B", "transcript_excerpt": "Evidence B",
        },
        {
            "start_seconds": 105, "end_seconds": 140, "score": 90, "title": "Moment A",
            "hook": "Hook A", "reason": "Reason A", "transcript_excerpt": "Evidence A",
        },
    ]})
    provider = Mock()
    provider.complete.side_effect = [mapped, ranked]

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "cache", min_len=20, max_len=90,
    )

    by_start = {clip.start_seconds: clip for clip in clips}
    assert set(by_start) == {0, 99.5}
    assert (by_start[0].title, by_start[0].hook, by_start[0].reason) == (
        "Moment A", "Hook A", "Reason A",
    )
    assert (by_start[99.5].title, by_start[99.5].hook, by_start[99.5].reason) == (
        "Moment B", "Hook B", "Reason B",
    )


def test_map_prompt_uses_headroom_but_narrow_ranges_warn_and_keep_configured_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [
        response("Headroom mapped", 80), response("Headroom ranked", 90),
        response("Narrow mapped", 80), response("Narrow ranked", 90),
    ]
    warnings: list[dict[str, str]] = []

    analyze_transcript(
        transcript, metadata, provider, tmp_path / "headroom",
        min_len=20, max_len=90, length_headroom=4,
    )
    analyze_transcript(
        transcript, metadata, provider, tmp_path / "narrow",
        min_len=40, max_len=50, length_headroom=4, analysis_warnings=warnings,
    )

    headroom_system, headroom_user = provider.complete.call_args_list[0].args
    narrow_system, narrow_user = provider.complete.call_args_list[2].args
    assert "Clips must be 24-86 seconds" in headroom_system
    assert "candidate clips of 24-86 seconds" in headroom_user
    assert "Clips must be 40-50 seconds" in narrow_system
    assert "candidate clips of 40-50 seconds" in narrow_user
    assert len(warnings) == 2
    assert warnings[0]["stage"] == "analyze"
    assert "narrow (40-50s)" in warnings[0]["message"]
    assert warnings[1]["stage"] == "snap"
    assert "during transcript snapping/length validation" in warnings[1]["message"]


def test_rerun_preserves_mapped_metadata_while_reusing_window_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [
        response("Mapped title", 80),
        response("First title", 90),
        '{"clips":[{"start_seconds":5,"end_seconds":40,"score":95,"title":"Fresh title",'
        '"hook":"Fresh hook","reason":"Fresh reason","transcript_excerpt":"The moment lands"}]}',
    ]
    cache_dir = tmp_path / "cache"

    first = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)
    second = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)

    assert first[0].title == "Mapped title"
    assert second[0].title == "Mapped title"
    assert second[0].hook == "Strong hook"
    assert second[0].reason == "Payoff"
    assert provider.complete.call_count == 3
    reduce_prompt = provider.complete.call_args_list[2].args[0]
    assert "candidate_index and its score" in reduce_prompt
    assert "do not invent or rewrite clips" in reduce_prompt


def test_analysis_context_guides_mapping_and_ranking_and_invalidates_map_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [
        response("Mapped one", 80), response("Ranked one", 90),
        response("Mapped two", 81), response("Ranked two", 91),
    ]
    cache_dir = tmp_path / "cache"

    analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90,
        context="Focus on practical advice for new parents.",
    )
    analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90,
        context="Focus on funny stories.",
    )

    assert provider.complete.call_count == 4
    first_map_prompt = provider.complete.call_args_list[0].args[1]
    first_rank_prompt = provider.complete.call_args_list[1].args[1]
    second_map_prompt = provider.complete.call_args_list[2].args[1]
    assert "practical advice for new parents" in first_map_prompt
    assert "practical advice for new parents" in first_rank_prompt
    assert "funny stories" in second_map_prompt


def test_signal_hints_are_injected_and_signal_data_invalidates_map_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [
        response("Mapped one", 80), response("Ranked one", 90),
        response("Mapped two", 81), response("Ranked two", 91),
        response("Mapped three", 82), response("Ranked three", 92),
    ]
    cache_dir = tmp_path / "cache"
    settings = {"analysis": {"prefilter_mode": "reorder", "prompt_hints": True}}

    def track(value: float) -> SignalTrack:
        return SignalTrack(
            name="chat_rate", source="chat", native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=10, end_seconds=11, value=value, native_bucket_sec=1)],
        )

    analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90,
        trends_settings={"signals": settings}, signal_tracks=[track(.6)],
    )
    analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90,
        trends_settings={"signals": settings}, signal_tracks=[track(.9)],
    )
    changed_settings = {
        "analysis": {"prefilter_mode": "reorder", "prompt_hints": True},
        "audio": {"sound_events": {"low_threshold": .2}},
    }
    analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90,
        trends_settings={"signals": changed_settings}, signal_tracks=[track(.9)],
    )

    first_map_prompt = provider.complete.call_args_list[0].args[1]
    assert "Signal hints (supporting metadata only" in first_map_prompt
    assert "[00:00:10] fused=0.60; chat_rate=0.60" in first_map_prompt
    assert provider.complete.call_count == 6


def test_signal_window_reordering_preserves_final_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    segment = Segment(text="A complete short moment with a clear payoff.", start=0, end=120)
    transcript = Transcript(video_id="video-1", segments=[segment])
    metadata = SourceMetadata(
        video_id="video-1", title="Test", duration=120,
        webpage_url="https://youtu.be/video-1",
    )
    windows = [
        TranscriptWindow(0, 0, 60, (segment,), "[00:00:00] First window"),
        TranscriptWindow(1, 60, 120, (segment,), "[00:01:00] Second window"),
    ]
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: windows)

    def analyze(cache_name: str, signal_tracks: list[SignalTrack] | None) -> tuple[list[Clip], list[str]]:
        provider = Mock()
        map_order: list[str] = []

        def complete(_system_prompt: str, user_prompt: str, **_kwargs: object) -> str:
            if "First window" in user_prompt:
                map_order.append("first")
                return response("First candidate", 80)
            if "Second window" in user_prompt:
                map_order.append("second")
                return response("Second candidate", 85)
            return response("Ranked candidate", 95)

        provider.complete.side_effect = complete
        clips = analyze_transcript(
            transcript, metadata, provider, tmp_path / cache_name,
            min_len=20, max_len=90,
            trends_settings={"signals": {
                "analysis": {
                    "prefilter_mode": "reorder", "prompt_hints": False,
                    "scoring": "legacy",
                },
            }},
            signal_tracks=signal_tracks,
        )
        return clips, map_order

    baseline, baseline_order = analyze("baseline", None)
    signals = [SignalTrack(
        name="chat_rate", source="chat", native_resolution_sec=1, grid_sec=1,
        values=[SignalValue(start_seconds=70, end_seconds=71, value=.9, native_bucket_sec=1)],
    )]
    reordered, signal_order = analyze("reordered", signals)

    assert baseline_order == ["first", "second"]
    assert signal_order == ["second", "first"]
    assert [clip.model_dump(mode="json") for clip in reordered] == [
        clip.model_dump(mode="json") for clip in baseline
    ]


@pytest.mark.parametrize("failure", ["fusion", "ordering", "hints", "scoring"])
def test_optional_signal_errors_warn_without_aborting_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 90)]
    warning_list: list[dict[str, str]] = []
    if failure == "fusion":
        tracks = [
            SignalTrack(
                name="one", source="test", native_resolution_sec=1, grid_sec=1,
                values=[SignalValue(start_seconds=0, end_seconds=1, value=.5, native_bucket_sec=1)],
            ),
            SignalTrack(
                name="two", source="test", native_resolution_sec=2, grid_sec=2,
                values=[SignalValue(start_seconds=0, end_seconds=2, value=.8, native_bucket_sec=2)],
            ),
        ]
    else:
        tracks = [SignalTrack(
            name="chat_rate", source="chat", native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=0, end_seconds=1, value=.8, native_bucket_sec=1)],
        )]
    if failure == "hints":
        def fail_hints(*_args: object) -> str:
            raise RuntimeError("hint formatting failed")

        monkeypatch.setattr("clipfinder.signals.fusion.format_signal_hints", fail_hints)
    analysis_settings = {"scoring": "invalid-mode" if failure == "scoring" else "legacy"}
    if failure == "ordering":
        analysis_settings["prefilter_mode"] = "invalid-mode"

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / failure,
        min_len=20,
        max_len=90,
        trends_settings={"signals": {"analysis": analysis_settings}},
        signal_tracks=tracks,
        signal_warnings=warning_list,
    )

    assert clips[0].score == 90
    assert warning_list[0]["stage"] == "signals"
    assert warning_list[0]["level"] == "warning"


def test_analyze_transcript_runs_without_stderr_and_reports_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    monkeypatch.setattr(sys, "stderr", None)
    progress_updates: list[tuple[str, int, str]] = []
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 95)]

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "cache",
        min_len=20,
        max_len=90,
        on_progress=lambda *update: progress_updates.append(update),
    )

    assert clips[0].title == "Mapped"
    assert ("analyze", 0, "Analyzing window 1 of 1") in progress_updates
    assert ("analyze", 100, "Transcript windows analyzed") in progress_updates


def test_visual_observations_inform_ranking_and_blend_clip_score(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 80)]
    call_order: list[str] = []
    provider.complete.side_effect = lambda _system, prompt: (
        call_order.append("map" if "Transcript:" in prompt else "reduce")
        or (response("Mapped", 80) if "Transcript:" in prompt else response("Ranked", 80))
    )
    observation = VisualObservation(
        timestamp=20,
        description="Two people laughing",
        people_count=2,
        emotion_energy="high",
        on_screen_text="NO WAY",
        notable_action="They react together",
        visual_interest=100,
    )

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "cache",
        min_len=20,
        max_len=90,
        visual_analyzer=lambda _shortlist: (call_order.append("visual") or [observation]),
        visual_weight=0.25,
        visual_mode="full",
    )

    assert call_order == ["visual", "map", "reduce"]
    assert "Visual observations" in provider.complete.call_args_list[0].args[1]
    assert clips[0].score == 85
    assert clips[0].visual_score == 100
    assert "Two people laughing" in clips[0].visual_summary
    assert "energy:high" in clips[0].visual_tags
    assert "[00:00:20] [VISUAL]" in provider.complete.call_args.args[1]


def test_visual_stage_failure_falls_back_to_transcript_only(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 80)]

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "cache",
        min_len=20,
        max_len=90,
        visual_analyzer=lambda _shortlist: (_ for _ in ()).throw(RuntimeError("vision unavailable")),
    )

    assert clips[0].score == 80
    assert clips[0].visual_score is None
    assert clips[0].visual_summary is None


def test_full_visual_mode_can_rank_when_transcript_candidates_are_invalid(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    invalid_candidate = (
        '{"clips":[{"start_seconds":5,"end_seconds":40,"score":80,"title":"",'
        '"hook":"","reason":"","transcript_excerpt":""}]}'
    )
    provider = Mock()
    provider.complete.side_effect = [invalid_candidate, response("Visual lead", 85)]
    observation = VisualObservation(
        timestamp=20,
        description="A surprising visual reveal",
        people_count=1,
        emotion_energy="high",
        notable_action="An object appears",
        visual_interest=90,
    )
    analyzer = Mock(return_value=[observation])

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        tmp_path / "cache",
        min_len=20,
        max_len=90,
        visual_analyzer=analyzer,
    )

    analyzer.assert_called_once_with([])
    assert len(clips) == 1
    assert clips[0].title == "Visual lead"
    assert "Identify up to" in provider.complete.call_args.args[1]


def test_analyze_transcript_reuses_cache_only_when_provider_settings_match(
    tmp_path: Path, monkeypatch
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    cache_dir = tmp_path / "cache"
    provider = Mock()
    provider.model = "model-a"
    provider.max_tokens = 32768
    provider.reasoning_effort = "low"
    provider.complete.side_effect = [
        response("Mapped A", 80), response("Ranked A", 90), response("Ranked cached", 91),
        response("Mapped token change", 85), response("Ranked token change", 92),
        response("Mapped effort change", 86), response("Ranked effort change", 93),
        response("Mapped model change", 87), response("Ranked model change", 94),
    ]

    first = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)
    same_model = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)
    provider.max_tokens = 16384
    changed_token_limit = analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90
    )
    provider.reasoning_effort = "medium"
    changed_effort = analyze_transcript(
        transcript, metadata, provider, cache_dir, min_len=20, max_len=90
    )
    provider.model = "model-b"
    changed_model = analyze_transcript(transcript, metadata, provider, cache_dir, min_len=20, max_len=90)

    assert first[0].title == "Mapped A"
    assert same_model[0].title == "Mapped A"
    assert changed_token_limit[0].title == "Mapped token change"
    assert changed_effort[0].title == "Mapped effort change"
    assert changed_model[0].title == "Mapped model change"
    assert provider.complete.call_count == 9


def test_analyze_transcript_reports_when_model_finds_no_candidates(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.return_value = '{"clips":[]}'
    progress_updates: list[tuple[str, int, str]] = []

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "cache",
        on_progress=lambda *update: progress_updates.append(update),
    )

    assert clips == []
    assert any("No clip candidates were returned" in message for _, _, message in progress_updates)
    provider.complete.assert_called_once()


def test_analyze_transcript_records_rejection_and_stage_warning(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 90)]
    diagnostics: list[dict[str, object]] = []
    warnings: list[dict[str, str]] = []

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "cache",
        min_len=20, max_len=30,
        min_padding=0.5,
        candidate_diagnostics=diagnostics, analysis_warnings=warnings,
    )

    assert clips == []
    assert diagnostics == [{
        "candidate_id": "ranked-01", "stage": "snap", "candidate_start": 5,
        "candidate_end": 40, "snapped_start": 0, "snapped_end": 60,
        "final_start": 0, "final_end": 60, "duration": 60,
        "min_len": 20, "max_len": 30, "padding": 0.5,
        "status": "rejected", "reason": "duration 60.000s exceeds max_len 30.000s",
    }]
    assert warnings[-1] == {
        "stage": "snap", "level": "warning",
        "message": (
                "1 of 1 candidates rejected during transcript snapping/length validation: "
                "1 too long (max 30 s). "
            "See rejected_candidates.json for details."
        ),
    }


def test_trend_scoring_is_skipped_when_validation_leaves_no_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    monkeypatch.setattr("clipfinder.trends.runner.run_trends_stage", lambda *_args, **_kwargs: {
        "warnings": [],
    })
    scoring = Mock(side_effect=AssertionError("empty candidate lists must skip trend scoring"))
    monkeypatch.setattr("clipfinder.trends.scoring.apply_trend_scores", scoring)
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 90)]
    progress_updates: list[tuple[str, int, str]] = []

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "cache",
        min_len=20, max_len=30,
        trends_settings={"enabled": True},
        on_progress=lambda *update: progress_updates.append(update),
    )

    assert clips == []
    assert any(
        stage == "rank" and message == "No candidates survived validation; trend scoring skipped"
        for stage, _percent, message in progress_updates
    )
    scoring.assert_not_called()


def test_analyze_transcript_reports_candidates_rejected_by_length(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    provider.complete.side_effect = [response("Mapped", 80), response("Ranked", 90)]
    progress_updates: list[tuple[str, int, str]] = []

    clips = analyze_transcript(
        transcript, metadata, provider, tmp_path / "cache", min_len=61, max_len=90,
        on_progress=lambda *update: progress_updates.append(update),
    )

    assert clips == []
    assert any("timestamp snapping and length validation" in message for _, _, message in progress_updates)


def test_analyze_transcript_returns_empty_for_no_windows(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, _window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [])
    provider = Mock()

    assert analyze_transcript(transcript, metadata, provider, tmp_path) == []
    provider.complete.assert_not_called()


def test_analyze_transcript_deletes_invalid_window_cache(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    provider = Mock()
    system_prompt = map_system_prompt(20, 90)
    user_prompt = map_user_prompt(window, 20, 90)
    cache_path = _window_cache_path(cache_dir, window.index, provider, system_prompt, user_prompt)
    cache_path.write_text("invalid json", encoding="utf-8")
    provider.complete.return_value = "not valid repair json"
    warnings: list[dict[str, str]] = []

    clips = analyze_transcript(
        transcript, metadata, provider, cache_dir, analysis_warnings=warnings,
    )

    assert clips == []
    assert not cache_path.exists()
    assert provider.complete.call_count == 2
    assert warnings[0] == {
        "stage": "analyze", "level": "warning",
        "message": "Skipped malformed response for window 1 near 0.0-600.0s after repair",
    }


def test_malformed_map_window_retries_cached_timestamped_subwindows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments = tuple(
        Segment(text=f"segment-{index} " + ("word " * 100), start=index * 50, end=(index + 1) * 50)
        for index in range(4)
    )
    transcript = Transcript(video_id="video-1", segments=list(segments))
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=200)
    window = TranscriptWindow(
        7, 0, 200, segments,
        "\n".join(f"[{index:02d}:00:00] {segment.text}" for index, segment in enumerate(segments)),
    )
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window])
    provider = Mock()
    map_prompts: list[str] = []

    def complete(_system_prompt: str, user_prompt: str) -> str:
        if "Transcript:" in user_prompt:
            map_prompts.append(user_prompt)
            if "segment-0" in user_prompt and "segment-3" in user_prompt:
                return "invalid map json"
            title = "Recovered left" if "segment-0" in user_prompt else "Recovered right"
            return response(title, 80)
        if "Malformed response:" in user_prompt:
            return "invalid repaired json"
        return '{"ranked_candidates":[{"candidate_index":1,"score":90}]}'

    provider.complete.side_effect = complete
    cache_dir = tmp_path / "cache"
    warnings: list[dict[str, str]] = []

    clips = analyze_transcript(
        transcript,
        metadata,
        provider,
        cache_dir,
        min_len=20,
        max_len=90,
        analysis_warnings=warnings,
    )

    assert len(map_prompts) == 3
    assert len(map_prompts[0]) > len(map_prompts[1])
    assert len(map_prompts[0]) > len(map_prompts[2])
    assert len(list(cache_dir.glob("window-0007-*.json"))) == 2
    assert not warnings
    assert clips


def test_analyze_transcript_stops_when_cancelled_after_model_call(tmp_path: Path, monkeypatch) -> None:
    transcript, metadata, window = make_inputs()
    second = TranscriptWindow(1, 510, 1110, window.segments, window.text)
    monkeypatch.setattr("clipfinder.analysis.runner.chunk_transcript", lambda *_args: [window, second])
    cancel_event = Event()

    def complete(_system: str, _user: str) -> str:
        cancel_event.set()
        return response("Candidate", 80)

    provider = Mock()
    provider.complete.side_effect = complete

    with pytest.raises(AnalysisCancelled):
        analyze_transcript(transcript, metadata, provider, tmp_path, cancel_event=cancel_event)

    provider.complete.assert_called_once()