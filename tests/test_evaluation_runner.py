from pathlib import Path
from typing import Any
from unittest.mock import Mock

from clipfinder.config import DEFAULTS
from clipfinder.evaluation.runner import build_plan, run_evaluation
from clipfinder.models import Clip, Segment, SourceMetadata, Transcript


def _video(source: str, video_id: str = "video-a", context: str = "") -> dict[str, Any]:
    return {
        "id": video_id,
        "source": source,
        "context": context,
        "good_moments": [{"start_seconds": 10.0, "end_seconds": 30.0, "note": "gold label"}],
    }


def _clip() -> Clip:
    return Clip(
        id="clip-a", video_id="video-a", start_seconds=10, end_seconds=30,
        start_hms="00:00:10", end_hms="00:00:30", duration=20, score=90,
        base_score=90, title="A moment", hook="A hook", reason="A reason",
        transcript_excerpt="candidate text",
    )


def _pipeline_result(source: str) -> dict[str, Any]:
    return {
        "metadata": SourceMetadata(
            video_id="video-a", title="Video", duration=120, source_url=source,
        ),
        "transcript": Transcript(
            video_id="video-a", segments=[Segment(text="candidate text", start=0, end=120)],
        ),
        "clips": [_clip()],
    }


def test_build_plan_counts_shared_and_base_affecting_variants_per_video(tmp_path: Path) -> None:
    videos = [_video("https://youtu.be/a", "a"), _video("https://youtu.be/b", "b")]
    variants = {
        "base": {"trends": {"enabled": False}},
        "trend-only": {"trends": {"enabled": True}},
        "short-window": {"window_min": 5, "trends": {"enabled": False}},
    }

    plan = build_plan(videos, variants, DEFAULTS, [3], 2, tmp_path)

    assert plan["variants"]["trend-only"]["estimated_llm_calls"] > 0
    assert plan["variants"]["trend-only"]["shared_base_with"] == "base"
    assert plan["variants"]["short-window"]["estimated_llm_calls"] == 8
    assert plan["variants"]["base"]["estimated_llm_calls"] == 8
    assert plan["estimated_llm_calls"] == sum(
        item["estimated_llm_calls"] for item in plan["variants"].values()
    )


def test_run_evaluation_reuses_base_run_and_never_passes_labels_to_providers(
    tmp_path: Path, monkeypatch,
) -> None:
    import clipfinder.audio
    import clipfinder.pipeline
    import clipfinder.trends.runner
    import clipfinder.trends.scoring
    import clipfinder.downloader

    source = "https://youtu.be/video-a"
    video = _video(source)
    pipeline_calls: list[dict[str, Any]] = []
    trend_calls: list[tuple[list[Any], str, dict[str, Any]]] = []
    fake_pipeline = Mock(side_effect=lambda settings: pipeline_calls.append(settings) or _pipeline_result(source))
    provider = object()
    downloader = Mock()
    downloader.metadata.return_value = SourceMetadata(
        video_id="video-a", title="Video", duration=120, source_url=source,
    )
    monkeypatch.setattr(clipfinder.downloader, "YtDlp", lambda: downloader)
    monkeypatch.setattr(clipfinder.audio, "probe_duration", lambda _path: 120)
    monkeypatch.setattr(clipfinder.pipeline, "_make_provider", lambda _settings: provider)
    monkeypatch.setattr(clipfinder.trends.runner, "run_trends_stage", lambda candidates, _provider, context, settings, *_args, **_kwargs: (
        trend_calls.append((candidates, context, settings)) or {
            "signals": [], "warnings": ["Google Trends is blocked; try again later."],
        }
    ))
    monkeypatch.setattr(clipfinder.trends.scoring, "apply_trend_scores", lambda clips, *_args: clips)

    report, json_path, markdown_path = run_evaluation(
        [video],
        {"trends_off": {"trends": {"enabled": False}}, "trends_on": {"trends": {"enabled": True}}},
        DEFAULTS,
        [1],
        0.3,
        2,
        tmp_path,
        pipeline_runner=fake_pipeline,
    )

    assert len(pipeline_calls) == 2
    assert len(trend_calls) == 2
    assert all("good_moments" not in settings for settings in pipeline_calls)
    assert all("gold label" not in repr(settings) for settings in pipeline_calls)
    assert all("gold label" not in repr(call) for call in trend_calls)
    assert all(settings["cache_dir"] == str(tmp_path) for settings in pipeline_calls)
    assert all("evaluations" in settings["output_dir"] for settings in pipeline_calls)
    assert report["variants"]["trends_off"]["per_video"][0]["repeats"]
    assert report["labeled_video_count"] == 1
    assert report["warnings"] == [{
        "variant": "trends_on", "video_id": "video-a", "provider": "wikipedia",
        "message": "Google Trends is blocked; try again later.",
    }]
    assert json_path.is_file() and markdown_path.is_file()
    assert "Google Trends is blocked" in markdown_path.read_text(encoding="utf-8")


def test_run_evaluation_runs_separate_base_for_base_affecting_variant(
    tmp_path: Path, monkeypatch,
) -> None:
    import clipfinder.audio
    import clipfinder.downloader

    source = "https://youtu.be/video-a"
    video = _video(source)
    calls: list[dict[str, Any]] = []

    def pipeline(settings: dict[str, Any]) -> dict[str, Any]:
        calls.append(settings)
        return _pipeline_result(source)

    downloader = Mock()
    downloader.metadata.return_value = SourceMetadata(
        video_id="video-a", title="Video", duration=120, source_url=source,
    )
    monkeypatch.setattr(clipfinder.downloader, "YtDlp", lambda: downloader)
    monkeypatch.setattr(clipfinder.audio, "probe_duration", lambda _path: 120)
    run_evaluation(
        [video],
        {"default": {"window_min": 10}, "short-window": {"window_min": 5}},
        DEFAULTS,
        [1], 0.3, 2, tmp_path, pipeline_runner=pipeline,
    )

    assert len(calls) == 4
    assert len({call["analysis_cache_dir"] for call in calls}) == 4


def test_score_only_trend_variants_share_enrichment_cache(
    tmp_path: Path, monkeypatch,
) -> None:
    import clipfinder.audio
    import clipfinder.downloader
    import clipfinder.pipeline
    import clipfinder.trends.runner
    import clipfinder.trends.scoring

    source = "https://youtu.be/video-a"
    video = _video(source)
    pipeline_calls: list[dict[str, Any]] = []
    trend_paths: list[tuple[Path, Path]] = []
    downloader = Mock()
    downloader.metadata.return_value = SourceMetadata(
        video_id="video-a", title="Video", duration=120, source_url=source,
    )
    monkeypatch.setattr(clipfinder.downloader, "YtDlp", lambda: downloader)
    monkeypatch.setattr(clipfinder.audio, "probe_duration", lambda _path: 120)
    monkeypatch.setattr(clipfinder.pipeline, "_make_provider", lambda _settings: object())

    def fake_trends(_candidates, _provider, _context, _settings, cache_dir, output_path, *_args, **_kwargs):
        trend_paths.append((cache_dir, output_path))
        return {"signals": []}

    monkeypatch.setattr(clipfinder.trends.runner, "run_trends_stage", fake_trends)
    monkeypatch.setattr(clipfinder.trends.scoring, "apply_trend_scores", lambda clips, *_args: clips)

    run_evaluation(
        [video],
        {
            "light": {"trends": {"enabled": True, "trend_weight": 0.1}},
            "strong": {"trends": {"enabled": True, "trend_weight": 0.3}},
        },
        DEFAULTS,
        [1], 0.3, 1, tmp_path,
        pipeline_runner=lambda settings: pipeline_calls.append(settings) or _pipeline_result(source),
    )

    assert len(pipeline_calls) == 1
    assert len(trend_paths) == 2
    assert trend_paths[0] == trend_paths[1]


def test_build_plan_identifies_paid_api_and_repeats_without_network(tmp_path: Path) -> None:
    variants = {
        "api": {"llm_provider": "openai", "trends": {"enabled": False}},
    }
    video = _video("https://youtu.be/video-a")

    plan = build_plan([video], variants, DEFAULTS, [1, 3], 3, tmp_path)

    assert plan["paid_api_required"] is True
    assert plan["variants"]["api"]["estimated_llm_calls"] == 6
    assert plan["variants"]["api"]["paid_api"] is True


def test_build_plan_estimates_requests_for_optional_trend_providers() -> None:
    from clipfinder.evaluation.runner import _estimate_trend_calls

    common = {
        "max_candidates_for_trends": 5,
        "max_terms": 40,
        "max_requests_per_run": 60,
    }

    google_calls, google_requests = _estimate_trend_calls(
        {"trends": {**common, "provider": "google_trends"}}, 5,
    )
    youtube_calls, youtube_requests = _estimate_trend_calls(
        {"trends": {**common, "provider": "youtube"}}, 5,
    )

    assert (google_calls, google_requests) == (5, 9)
    assert (youtube_calls, youtube_requests) == (4, 45)