import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipfinder import cli
from clipfinder.cli import build_parser
from clipfinder.config import DEFAULTS
from clipfinder.models import Clip, SourceMetadata
from clipfinder.storage import CSV_FIELDS, ClipStorage


def test_analyze_cli_accepts_overrides() -> None:
    args = build_parser().parse_args([
        "analyze", "https://youtu.be/video", "--transcriber", "custom",
        "--transcription-model", "large-v3-turbo",
        "--transcription-base-url", "http://127.0.0.1:8000/v1", "--llm-provider", "anthropic",
        "--top-n", "4", "--window-min", "8", "--download-video", "--visual",
        "--visual-mode", "full", "--visual-interval", "2.5", "--visual-model", "vision-model",
        "--visual-provider", "openai", "--visual-max-frames", "120",
    ])

    assert args.command == "analyze"
    assert args.top_n == 4
    assert args.transcriber == "custom"
    assert args.transcription_model == "large-v3-turbo"
    assert args.window_min == 8
    assert args.download_video is True
    assert args.visual is True
    assert args.visual_interval == 2.5
    assert args.visual_max_frames == 120


def test_candidates_explain_prints_persisted_candidate_diagnostics(tmp_path: Path, capsys) -> None:
    video_dir = tmp_path / "video-1"
    video_dir.mkdir()
    (video_dir / "rejected_candidates.json").write_text(json.dumps({
        "video_id": "video-1", "title": "Test", "candidates": [{
            "candidate_id": "ranked-01", "status": "rejected",
            "candidate_start": 10, "candidate_end": 40,
            "snapped_start": 11, "snapped_end": 42,
            "final_start": 10.5, "final_end": 42.5,
            "duration": 32, "reason": "max length exceeded",
        }],
    }), encoding="utf-8")

    assert cli.main([
        "--config", str(tmp_path / "missing-config.yaml"),
        "candidates-explain", "video-1", "--output-dir", str(tmp_path),
    ]) == 0

    output = capsys.readouterr().out
    assert "ranked-01 REJECTED" in output
    assert "proposed=10.000s..40.000s" in output
    assert "reason=max length exceeded" in output


def test_signal_cli_flags_override_defaults_and_chat_log() -> None:
    args = build_parser().parse_args([
        "analyze", "input.mp4", "--signals", "--chat-log", "chat.csv",
    ])

    options = cli._options(args, {})

    assert options["signals"]["enabled"] is True
    assert options["signals"]["viewer"]["chat_log_path"] == "chat.csv"
    disabled = build_parser().parse_args(["analyze", "input.mp4", "--no-signals"])
    assert cli._options(disabled, {"signals": {"enabled": True}})["signals"]["enabled"] is False

    audio_disabled = build_parser().parse_args(["analyze", "input.mp4", "--signals", "--no-audio-signals"])
    audio_options = cli._options(audio_disabled, {})["signals"]
    assert audio_options["enabled"] is True
    assert audio_options["audio"]["enabled"] is False


def test_signal_analysis_cli_overrides_are_applied() -> None:
    args = build_parser().parse_args([
        "analyze", "input.mp4", "--signals", "--signal-scoring", "signal_boost",
        "--signal-prefilter", "skip", "--signal-skip-fraction", ".25",
    ])

    analysis = cli._options(args, {})["signals"]["analysis"]

    assert analysis["scoring"] == "signal_boost"
    assert analysis["prefilter_mode"] == "skip"
    assert analysis["prefilter_skip_fraction"] == .25


def test_analyze_and_context_estimate_register_presets() -> None:
    parser = build_parser()
    analyze = parser.parse_args(["analyze", "input.mp4", "--preset", "low_vram"])
    estimate = parser.parse_args(["context-estimate", "--window-min", "7"])

    assert analyze.preset == "low_vram"
    assert estimate.command == "context-estimate"
    assert estimate.preset is None
    assert estimate.window_min == 7


def test_config_show_labels_sources_and_redacts_credentials(tmp_path: Path, capsys) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "preset: default\nllm_provider: local\nopenai_api_key: never-print-this\nllm_max_output_tokens: 4096\n",
        encoding="utf-8",
    )

    assert cli.main(["--config", str(config_path), "config-show", "--preset", "low_vram"]) == 0

    output = capsys.readouterr().out
    assert "preset: \"low_vram\"  [CLI]" in output
    assert "window_min: 5  [preset]" in output
    assert "llm_provider: \"local\"  [config file]" in output
    assert "openai_api_key: [redacted]  [config file]" in output
    assert "llm_max_output_tokens: 4096  [config file]" in output
    assert "never-print-this" not in output


def test_config_show_includes_signal_settings_with_provenance(tmp_path: Path, capsys) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("signals:\n  enabled: true\n  viewer:\n    grid_sec: 2\n", encoding="utf-8")

    assert cli.main(["--config", str(config_path), "config-show"]) == 0

    output = capsys.readouterr().out
    assert 'signals.enabled: true  [config file]' in output
    assert 'signals.grid_sec: 1  [default]' in output
    assert 'signals.viewer.baseline_window_sec: 600  [default]' in output
    assert 'signals.audio.dead_air_percentile: 15  [default]' in output
    assert 'signals.audio.pause_gap_sec: 0.8  [default]' in output
    assert 'signals.analysis.scoring: "legacy"  [default]' in output


def test_context_estimate_prints_per_stage_breakdown(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")

    cli._print_context_estimate(DEFAULTS, detailed=True)

    assert "Estimated local LLM context: 13,312 tokens" in caplog.text
    assert "map: input" in caplog.text
    assert "reduce: input" in caplog.text


def test_analyze_cli_summarizes_pipeline_warnings(caplog: pytest.LogCaptureFixture, monkeypatch) -> None:
    args = build_parser().parse_args(["analyze", "input.mp4"])
    monkeypatch.setattr(cli, "_options", lambda _args, _config: {"source": "input.mp4"})
    monkeypatch.setattr(cli, "run_analysis", lambda _options: {
        "clips": [], "clips_path": Path("clips.json"), "warnings": ["trend lookup skipped"]
    })
    caplog.set_level("WARNING")

    cli._analyze(args, {})

    assert "Analysis completed with 1 warning(s): trend lookup skipped" in caplog.text


def test_analyze_cli_groups_stage_tagged_warnings_by_severity(caplog, monkeypatch) -> None:
    args = build_parser().parse_args(["analyze", "input.mp4"])
    monkeypatch.setattr(cli, "_options", lambda _args, _config: {"source": "input.mp4"})
    monkeypatch.setattr(cli, "run_analysis", lambda _options: {
        "clips": [], "clips_path": Path("clips.json"), "warnings": [
            {"stage": "signals", "level": "info", "message": "No heatmap."},
            {"stage": "trends", "level": "warning", "message": "Provider blocked."},
        ],
    })
    caplog.set_level("WARNING")

    cli._analyze(args, {})

    assert "signals (info): No heatmap." in caplog.text
    assert "trends (warning): Provider blocked." in caplog.text


def test_signals_probe_is_metadata_only_and_reports_bucket_stats(monkeypatch, capsys) -> None:
    class FakeDownloader:
        def metadata_payload(self, _source):
            return {
                "extractor_key": "Youtube", "duration": 120,
                "heatmap": [
                    {"start_time": 0, "end_time": 4, "value": .2},
                    {"start_time": 4, "end_time": 10, "value": 1.0},
                ],
                "subtitles": {"live_chat": [{}]},
            }

        def close(self):
            pass

        def download_audio(self, *_args):
            pytest.fail("signals-probe must not download audio")

        def download_video(self, *_args):
            pytest.fail("signals-probe must not download video")

    monkeypatch.setattr(cli, "YtDlp", FakeDownloader)

    assert cli.main(["signals-probe", "https://youtu.be/sample"]) == 0

    output = capsys.readouterr().out
    assert "extractor: Youtube" in output
    assert "bucket_count: 2" in output
    assert "min=4.000 median=5.000 max=6.000" in output
    assert "first_bucket_is_maximum: False" in output
    assert "live_chat: listed" in output


def test_signals_probe_continues_after_private_video(monkeypatch, capsys) -> None:
    import subprocess

    class FakeDownloader:
        def metadata_payload(self, source):
            if "private" in source:
                raise subprocess.CalledProcessError(1, ["yt-dlp"], stderr="ERROR: Private video")
            return {"extractor_key": "Youtube", "duration": 10}

        def close(self):
            pass

    monkeypatch.setattr(cli, "YtDlp", FakeDownloader)

    assert cli.main(["signals-probe", "private", "available"]) == 0

    output = capsys.readouterr().out
    assert "private, removed, or age-restricted" in output
    assert "extractor: Youtube" in output


def test_signals_show_reports_tracks_and_sparkline(tmp_path: Path, capsys) -> None:
    from clipfinder.models import SignalTrack, SignalValue

    track = SignalTrack(
        name="viewer_heatmap", source="youtube_heatmap", native_resolution_sec=4, grid_sec=1,
        values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=4,
                            native_start_seconds=0, native_end_seconds=4)
                for i, value in enumerate([.1, .2, .9, .2, .1])],
    )
    path = tmp_path / "video-1" / "signals.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"providers": {"heatmap": {"tracks": [track.model_dump(mode="json")]}}}), encoding="utf-8")
    args = build_parser().parse_args(["signals-show", "video-1", "--output-dir", str(tmp_path)])

    cli._signals_show(args, {"output_dir": str(tmp_path)})

    output = capsys.readouterr().out
    assert "native_resolution_sec: 4" in output
    assert "peak: 2.0-3.0s native=0.0-4.0s" in output
    assert "sparkline:" in output


def test_signals_show_filters_track_and_time_range(tmp_path: Path, capsys) -> None:
    from clipfinder.models import SignalTrack, SignalValue

    track = SignalTrack(
        name="loudness", source="audio_energy", native_resolution_sec=1, grid_sec=1,
        values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=1)
                for i, value in enumerate([0, .1, .9, .2, 0])],
    )
    other = SignalTrack(name="dead_air", source="audio_energy", native_resolution_sec=1, grid_sec=1)
    path = tmp_path / "video-1" / "signals.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"providers": {"audio": {"tracks": [
        track.model_dump(mode="json"), other.model_dump(mode="json"),
    ]}}}), encoding="utf-8")
    args = build_parser().parse_args([
        "signals-show", "video-1", "--output-dir", str(tmp_path),
        "--track", "loudness", "--from", "00:00:02", "--to", "4",
    ])

    cli._signals_show(args, {})

    output = capsys.readouterr().out
    assert "Track: loudness" in output
    assert "Track: dead_air" not in output
    assert "min/max/mean: 0.200/0.900/0.550" in output


def test_signals_show_labels_dead_air_as_negative_intervals(tmp_path: Path, capsys) -> None:
    from clipfinder.models import SignalTrack, SignalValue

    track = SignalTrack(
        name="dead_air", source="audio_energy", native_resolution_sec=1, grid_sec=1, role="negative",
        values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=1)
                for i, value in enumerate([0, 1, 1, 0])],
    )
    path = tmp_path / "video-1" / "signals.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"providers": {"audio": {"tracks": [track.model_dump(mode="json")]}}}), encoding="utf-8")
    args = build_parser().parse_args(["signals-show", "video-1", "--output-dir", str(tmp_path)])

    cli._signals_show(args, {})

    output = capsys.readouterr().out
    assert "role: negative" in output
    assert "negative interval: 1.0-3.0s" in output
    assert "not applicable (negative-role track)" in output
    assert "top peaks: none" not in output


def test_signals_align_parser_accepts_chat_alias_and_lag_limit(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "signals-align", "video-1", "--a", "chat", "--b", "loudness",
        "--max-lag-sec", "45", "--output-dir", str(tmp_path),
    ])

    assert args.command == "signals-align"
    assert args.a == "chat"
    assert args.b == "loudness"
    assert args.max_lag_sec == 45


def test_signals_align_reports_lag_and_plain_language(tmp_path: Path, capsys) -> None:
    from clipfinder.models import SignalTrack, SignalValue

    values_a = [0, .25, 0, .75, 0, .5, 0, 0, 1, 0]
    values_b = [0, 0, 0, *values_a[:-3]]
    tracks = [
        SignalTrack(
            name=name, source=name, native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=1)
                    for i, value in enumerate(values)],
        )
        for name, values in (("chat_rate", values_a), ("loudness", values_b))
    ]
    path = tmp_path / "video-1" / "signals.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"providers": {"test": {"tracks": [track.model_dump(mode="json") for track in tracks]}}}), encoding="utf-8")
    args = build_parser().parse_args([
        "signals-align", "video-1", "--a", "chat", "--b", "loudness", "--output-dir", str(tmp_path),
    ])

    cli._signals_align(args, {})

    output = capsys.readouterr().out
    assert "Best lag: +3.0s (positive means B follows A)" in output
    assert "Correlation at lag 0:" in output
    assert "Correlation at best lag: 1.000" in output
    assert "provider clock correction" in output


def test_signals_compute_runs_local_tracks_without_transcript_cache(tmp_path: Path, capsys, monkeypatch) -> None:
    from clipfinder.models import SignalTrack, SignalValue
    from clipfinder.signals import runner

    source = tmp_path / "local.wav"
    source.write_bytes(b"synthetic audio")
    captured = {}

    def fake_run(metadata, input_source, settings, cache_dir, downloader, **kwargs):
        captured.update({
            "metadata": metadata, "source": input_source, "settings": settings,
            "cache_dir": cache_dir, "downloader": downloader, **kwargs,
        })
        return [SignalTrack(
            name="loudness", source="audio_energy", native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=0, end_seconds=1, value=.5, native_bucket_sec=1)],
        )], []

    monkeypatch.setattr(cli, "probe_duration", lambda _path: 12)
    monkeypatch.setattr(runner, "run_signal_stage", fake_run)
    args = build_parser().parse_args([
        "signals-compute", str(source), "--tracks", "loudness", "--from", "0", "--to", "5",
        "--output-dir", str(tmp_path / "output"),
    ])

    cli._signals_compute(args, {})

    assert captured["settings"]["enabled"] is True
    assert captured["settings"]["viewer"]["enabled"] is False
    assert captured["settings"]["audio"]["loudness"] is True
    assert captured["settings"]["audio"]["speech_rate"] is False
    assert captured["audio_path"] == source.resolve()
    assert captured["transcript"] is None
    assert captured["range_start_seconds"] == 0
    assert captured["range_end_seconds"] == 5
    assert captured["cache_dir"].name.startswith("clipfinder-signals-compute-")
    assert "Track: loudness" in capsys.readouterr().out


def test_parse_time_value_accepts_seconds_and_hms() -> None:
    assert cli._parse_time_value("12.5") == 12.5
    assert cli._parse_time_value("01:02:03.5") == 3723.5


def test_context_cli_option_is_combined_into_analysis_options() -> None:
    args = build_parser().parse_args([
        "analyze", "input.mp4", "--context", "Focus on practical advice for new parents.",
    ])

    options = cli._options(args, {})

    assert options["analysis_context"] == "Focus on practical advice for new parents."


def test_trend_cli_defaults_disabled_and_overrides_config() -> None:
    default_args = build_parser().parse_args(["analyze", "input.mp4"])
    default_options = cli._options(default_args, {})

    assert default_options["trends"]["enabled"] is False
    assert default_options["trends"]["provider"] == "wikipedia"

    override_args = build_parser().parse_args([
        "analyze", "input.mp4", "--trends", "--trend-provider", "youtube",
        "--trend-geo", "CA", "--trend-timeframe", "30d", "--trend-weight", "0.2",
        "--trend-max-boost", "8", "--trend-max-terms", "12",
    ])
    override_options = cli._options(
        override_args, {"trends": {"enabled": False, "cache_ttl_hours": 48}}
    )

    assert override_options["trends"] == {
        **DEFAULTS["trends"],
        "enabled": True,
        "provider": "youtube",
        "geo": "CA",
        "timeframe": "30d",
        "trend_weight": 0.2,
        "trend_max_boost": 8,
        "max_terms": 12,
        "cache_ttl_hours": 48,
    }

    disabled_args = build_parser().parse_args(["analyze", "input.mp4", "--no-trends"])
    assert cli._options(disabled_args, {"trends": {"enabled": True}})["trends"]["enabled"] is False


def test_analyze_cli_accepts_google_ai_studio_for_text_and_vision() -> None:
    args = build_parser().parse_args([
        "analyze", "input.mp4", "--llm-provider", "google", "--visual-provider", "google",
    ])

    assert args.llm_provider == "google"
    assert args.visual_provider == "google"


@pytest.mark.parametrize("provider", ["wikipedia", "google_trends", "youtube"])
def test_trends_lookup_cli_accepts_registered_providers(provider: str) -> None:
    args = build_parser().parse_args([
        "trends-lookup", "short phrase", "--provider", provider,
    ])

    assert args.command == "trends-lookup"
    assert args.provider == provider


@pytest.mark.parametrize(
    ("provider_name", "raw", "expected_labels"),
    [
        ("google_trends", {"recent_level": 12, "baseline_level": 9}, "RECENT INDEX"),
        ("youtube", {"recent_count_per_day": 2, "baseline_count_per_day": 1}, "RECENT COUNT/D"),
        ("wikipedia", {"recent_mean_daily_views": 20}, "RECENT VIEWS/D"),
    ],
)
def test_trends_lookup_displays_provider_specific_metric_labels(
    provider_name: str, raw: dict, expected_labels: str, tmp_path: Path, monkeypatch, capsys,
) -> None:
    from types import SimpleNamespace

    class FakeProvider:
        warnings = []

        def lookup(self, terms, _geo, _language, _timeframe):
            return [SimpleNamespace(
                term=terms[0], value_0_100=42, raw=raw, ok=True, error=None,
            )]

        def close(self):
            pass

    monkeypatch.setattr(
        "clipfinder.trends.registry.create_trend_provider",
        lambda *_args: FakeProvider(),
    )
    args = build_parser().parse_args([
        "trends-lookup", "phrase", "--provider", provider_name,
        "--output-dir", str(tmp_path),
    ])

    cli._trends_lookup(args, {})

    assert expected_labels in capsys.readouterr().out


def test_analyze_cli_accepts_google_transcription() -> None:
    args = build_parser().parse_args([
        "analyze", "https://youtu.be/video", "--transcriber", "google",
        "--transcription-model", "gemini-3.5-transcribe",
    ])

    assert args.transcriber == "google"
    assert args.transcription_model == "gemini-3.5-transcribe"


def test_visual_cli_flags_override_nested_config() -> None:
    args = build_parser().parse_args([
        "analyze", "input.mp4", "--visual", "--visual-mode", "full", "--visual-model", "vision-model"
    ])
    config = {"visual_analysis": {"enabled": False, "mode": "candidates", "model": "old-model"}}

    options = cli._options(args, config)

    assert options["visual_analysis"] == {
        "enabled": True, "mode": "full", "model": "vision-model",
    }


def test_no_visual_cli_flag_overrides_enabled_config() -> None:
    args = build_parser().parse_args(["analyze", "input.mp4", "--no-visual"])
    config = {"visual_analysis": {"enabled": True, "mode": "full"}}

    options = cli._options(args, config)

    assert options["visual_analysis"] == {"enabled": False, "mode": "full"}


def test_export_cli_fast_flag() -> None:
    args = build_parser().parse_args(["export", "video-id", "--fast"])

    assert args.command == "export"
    assert args.fast is True


def test_gui_cli_subcommand_is_registered() -> None:
    args = build_parser().parse_args(["gui"])

    assert args.command == "gui"


def test_evaluate_dry_run_never_starts_evaluation(tmp_path: Path, monkeypatch, caplog) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        '{"videos":[{"source":"https://youtu.be/example","good_moments":[]}]}',
        encoding="utf-8",
    )
    run_evaluation = Mock(side_effect=AssertionError("dry-run must not execute providers"))
    monkeypatch.setattr(cli, "run_evaluation", run_evaluation)
    caplog.set_level("INFO")

    assert cli.main(["evaluate", str(labels_path), "--dry-run", "--top-n", "1,3"]) == 0

    run_evaluation.assert_not_called()
    assert "Dry run complete" in caplog.text
    assert "provider requests" in caplog.text


def test_evaluate_paid_api_cancelled_before_pipeline(tmp_path: Path, monkeypatch) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        '{"videos":[{"source":"https://youtu.be/example","good_moments":[]}]}',
        encoding="utf-8",
    )
    variants_path = tmp_path / "variants.yaml"
    variants_path.write_text("openai_test:\n  llm_provider: openai\n", encoding="utf-8")
    run_evaluation = Mock(side_effect=AssertionError("cancel must stop before pipeline"))
    monkeypatch.setattr(cli, "run_evaluation", run_evaluation)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")

    assert cli.main([
        "evaluate", str(labels_path), "--variants", "openai_test",
        "--variants-file", str(variants_path),
    ]) == 0

    run_evaluation.assert_not_called()


def test_evaluate_init_prints_empty_label_skeleton(capsys) -> None:
    assert cli.main(["evaluate-init", "https://youtu.be/example"]) == 0

    output = capsys.readouterr().out
    assert '"good_moments": []' in output
    assert '"source": "https://youtu.be/example"' in output
    assert "clips" not in output


@pytest.mark.parametrize(
    ("options", "message"),
    [(["--top-n", "0"], "--top-n"), (["--iou", "1.1"], "--iou"), (["--repeats", "0"], "--repeats")],
)
def test_evaluate_rejects_invalid_ranges_before_analysis(
    tmp_path: Path, monkeypatch, caplog, options: list[str], message: str,
) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        '{"videos":[{"source":"https://youtu.be/example","good_moments":[]}]}',
        encoding="utf-8",
    )
    run_evaluation = Mock(side_effect=AssertionError("invalid arguments must stop first"))
    monkeypatch.setattr(cli, "run_evaluation", run_evaluation)

    assert cli.main(["evaluate", str(labels_path), *options]) == 1

    run_evaluation.assert_not_called()
    assert message in caplog.text


def test_gui_cli_command_launches_application(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", lambda _path: {})
    monkeypatch.setattr("clipfinder.gui.app.main", lambda: 17)

    assert cli.main(["gui"]) == 17


def test_analyze_cli_delegates_options_to_shared_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    args = build_parser().parse_args([
        "analyze", "https://youtu.be/video", "--top-n", "3", "--output-dir", "custom-output"
    ])
    run_analysis = Mock(return_value={"clips": [], "clips_path": Path("output/video/clips.json")})
    monkeypatch.setattr(cli, "run_analysis", run_analysis)
    config = {
        "output_dir": "output", "top_n": 10, "llm_model": "configured-model"
    }

    cli._analyze(args, config)

    options = run_analysis.call_args.args[0]
    assert options["source"] == "https://youtu.be/video"
    assert options["top_n"] == 3
    assert options["output_dir"] == "custom-output"
    assert options["llm_model"] == "configured-model"


def make_clip() -> Clip:
    return Clip(
        id="clip-1", video_id="video-1", start_seconds=4.5, end_seconds=30,
        start_hms="00:00:04", end_hms="00:00:30", duration=25.5, score=90,
        title="Moment", hook="Hook", reason="Payoff", transcript_excerpt="Words",
        url_with_timestamp="https://youtu.be/video-1?t=4",
        signal_score=62, signal_boost=2, signal_reason="Signal evidence",
        signal_evidence={"chat_rate": .62}, boost_capped=True,
    )


def test_signals_explain_reports_stored_evidence_without_export_columns(
    tmp_path: Path, capsys,
) -> None:
    output_dir = tmp_path / "output"
    metadata = SourceMetadata(video_id="video-1", title="Video", duration=60)
    ClipStorage(output_dir).save(metadata, [make_clip()])

    assert cli.main([
        "signals-explain", "video-1", "clip-1", "--output-dir", str(output_dir),
    ]) == 0

    explanation = json.loads(capsys.readouterr().out)
    assert explanation["signal_score"] == 62
    assert explanation["signal_boost"] == 2
    assert explanation["signal_evidence"] == {"chat_rate": .62}
    assert explanation["boost_capped"] is True
    assert not {"signal_score", "signal_boost", "signal_reason"} & set(CSV_FIELDS)
    assert "Signal evidence" not in (output_dir / "video-1" / "clips.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("fast", [False, True])
def test_export_uses_expected_ffmpeg_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: bool) -> None:
    output_dir = tmp_path / "output"
    video_dir = output_dir / "video-1"
    video_dir.mkdir(parents=True)
    source = tmp_path / "local source.mp4"
    source.touch()
    metadata = SourceMetadata(video_id="video-1", title="Video", duration=60, source_url=str(source), is_local=True)
    ClipStorage(output_dir).save(metadata, [make_clip()])
    ffmpeg = tmp_path / "ffmpeg.exe"
    run = Mock()
    monkeypatch.setattr(cli, "require_ffmpeg", lambda: ffmpeg)
    monkeypatch.setattr(cli.subprocess, "run", run)
    args = build_parser().parse_args([
        "export", "video-1", "--output-dir", str(output_dir), *( ["--fast"] if fast else [] )
    ])

    cli._export(args, {"output_dir": str(output_dir)})

    command = run.call_args.args[0]
    assert str(ffmpeg) == command[0]
    assert str(source) in command
    if fast:
        assert command[command.index("-c"):command.index("-c") + 2] == ["-c", "copy"]
        assert "libx264" not in command
    else:
        assert command[command.index("-c:v") + 1] == "libx264"
        assert command[command.index("-c:a") + 1] == "aac"
    assert run.call_args.kwargs["check"] is True


def test_export_uses_source_override_when_saved_source_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "output"
    video_dir = output_dir / "video-1"
    video_dir.mkdir(parents=True)
    source = tmp_path / "override.mp4"
    source.touch()
    metadata = SourceMetadata(video_id="video-1", title="Video", duration=60)
    ClipStorage(output_dir).save(metadata, [make_clip()])
    monkeypatch.setattr(cli, "require_ffmpeg", lambda: Path("ffmpeg"))
    monkeypatch.setattr(cli.subprocess, "run", Mock())
    args = build_parser().parse_args([
        "export", "video-1", "--output-dir", str(output_dir), "--source", str(source)
    ])

    cli._export(args, {"output_dir": str(output_dir)})

    assert str(source) in cli.subprocess.run.call_args.args[0]


def test_export_rejects_missing_clips(tmp_path: Path) -> None:
    args = build_parser().parse_args(["export", "unknown", "--output-dir", str(tmp_path)])

    with pytest.raises(ValueError, match="No stored clips"):
        cli._export(args, {"output_dir": str(tmp_path)})