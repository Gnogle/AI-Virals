"""Command-line interface for Clip Finder."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from clipfinder.config import DEFAULTS, load_config, load_config_with_sources
from clipfinder.context_estimate import estimate_context
from clipfinder.downloader import YtDlp
from clipfinder.audio import extract_audio, probe_duration, require_ffmpeg
from clipfinder.evaluation.labels import load_labels, skeleton_for_sources
from clipfinder.evaluation.runner import build_plan, run_evaluation
from clipfinder.evaluation.variants import load_variants
from clipfinder.feedback import EVENT_TYPES, derive_label, export_feedback_labels, summarize_feedback
from clipfinder.pipeline import run_analysis
from clipfinder.storage import ClipStorage

LOGGER = logging.getLogger("clipfinder")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser and all supported commands."""
    parser = argparse.ArgumentParser(prog="clipfinder", description="Find clippable moments in long videos.")
    parser.add_argument("--config", type=Path, help="YAML configuration file")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="Transcribe and find the best moments")
    analyze.add_argument("source", help="Video URL or local video/audio path")
    analyze.add_argument("--preset", choices=["default", "low_vram"])
    analyze.add_argument("--transcriber", choices=["local", "api", "custom", "google"])
    analyze.add_argument("--whisper-model")
    analyze.add_argument("--transcription-model")
    analyze.add_argument("--transcription-base-url")
    analyze.add_argument("--llm-provider", choices=["local", "openai", "anthropic", "google"])
    analyze.add_argument("--llm-model")
    analyze.add_argument("--llm-base-url")
    analyze.add_argument("--top-n", type=int)
    analyze.add_argument("--min-len", type=int)
    analyze.add_argument("--max-len", type=int)
    analyze.add_argument("--window-min", type=int)
    analyze.add_argument("--overlap-sec", type=int)
    analyze.add_argument("--language")
    analyze.add_argument("--context", help="Optional context or priorities for the AI when choosing clips")
    analyze.add_argument(
        "--trends", action=argparse.BooleanOptionalAction, default=None,
        help="Enable or disable trend-aware ranking",
    )
    analyze.add_argument(
        "--signals", action=argparse.BooleanOptionalAction, default=None,
        help="Enable or disable viewer-signal collection",
    )
    analyze.add_argument("--chat-log", type=Path, help="Import an aggregate-only viewer chat log")
    analyze.add_argument("--no-audio-signals", action="store_true", help="Disable audio signals for this run")
    analyze.add_argument("--signal-scoring", choices=["legacy", "signal_boost"])
    analyze.add_argument("--signal-prefilter", choices=["reorder", "skip"])
    analyze.add_argument("--signal-skip-fraction", type=float)
    analyze.add_argument("--trend-provider", choices=["wikipedia", "google_trends", "youtube"])
    analyze.add_argument("--trend-geo")
    analyze.add_argument("--trend-timeframe")
    analyze.add_argument("--trend-weight", type=float)
    analyze.add_argument("--trend-max-boost", type=float)
    analyze.add_argument("--trend-max-terms", type=int)
    analyze.add_argument("--download-video", action="store_true", default=None)
    analyze.add_argument("--visual", action=argparse.BooleanOptionalAction, default=None)
    analyze.add_argument("--visual-mode", choices=["candidates", "full"])
    analyze.add_argument("--visual-interval", type=float)
    analyze.add_argument("--visual-model")
    analyze.add_argument("--visual-provider", choices=["local", "openai", "anthropic", "google"])
    analyze.add_argument("--visual-max-frames", type=int)
    analyze.add_argument("--keep-frames", action="store_true", default=None)
    analyze.add_argument("--update-ytdlp", action="store_true", help="Update yt-dlp before processing a URL")
    analyze.add_argument("--output-dir", type=Path)

    list_command = commands.add_parser("list", help="List stored clips for a video")
    list_command.add_argument("video_id")
    list_command.add_argument("--output-dir", type=Path)

    candidates_explain = commands.add_parser(
        "candidates-explain", help="Explain accepted and rejected timestamp candidates",
    )
    candidates_explain.add_argument("video_id")
    candidates_explain.add_argument("--output-dir", type=Path)

    export = commands.add_parser("export", help="Cut stored clips to video files")
    export.add_argument("video_id")
    export.add_argument("--fast", action="store_true", help="Use stream copy instead of re-encoding")
    export.add_argument("--output-dir", type=Path)
    export.add_argument("--source", help="Override the original source URL or file")

    feedback_list = commands.add_parser("feedback-list", help="List locally stored feedback events")
    feedback_list.add_argument("--video")
    feedback_list.add_argument("--type", choices=EVENT_TYPES)
    feedback_list.add_argument("--output-dir", type=Path)
    feedback_summary = commands.add_parser("feedback-summary", help="Summarize locally stored feedback")
    feedback_summary.add_argument("--video")
    feedback_summary.add_argument("--output-dir", type=Path)
    feedback_delete = commands.add_parser("feedback-delete", help="Delete feedback events")
    delete_group = feedback_delete.add_mutually_exclusive_group(required=True)
    delete_group.add_argument("--video")
    delete_group.add_argument("--all", action="store_true")
    feedback_delete.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    feedback_delete.add_argument("--output-dir", type=Path)
    labels = commands.add_parser("feedback-export-labels", help="Export derived feedback as evaluation labels")
    labels.add_argument("out", type=Path)
    labels.add_argument("--videos", help="Comma-separated video IDs")
    labels.add_argument("--include-exported", action="store_true")
    labels.add_argument("--min-positives", type=int, default=1)
    labels.add_argument("--include-excerpts", action="store_true")
    labels.add_argument("--output-dir", type=Path)

    commands.add_parser("update-ytdlp", help="Download the latest yt-dlp executable")
    trends_lookup = commands.add_parser("trends-lookup", help="Look up trend signals without analyzing a video")
    trends_lookup.add_argument("terms", nargs="+", help="One or more short trend-search phrases")
    trends_lookup.add_argument("--provider", choices=["wikipedia", "google_trends", "youtube"], default=None)
    trends_lookup.add_argument("--geo")
    trends_lookup.add_argument("--language")
    trends_lookup.add_argument("--timeframe")
    trends_lookup.add_argument("--output-dir", type=Path)
    trends_explain = commands.add_parser("trends-explain", help="Explain trend scoring for stored clips")
    trends_explain.add_argument("video_id")
    trends_explain.add_argument("--output-dir", type=Path)
    signals_explain = commands.add_parser("signals-explain", help="Explain stored signal scoring for clips")
    signals_explain.add_argument("video_id")
    signals_explain.add_argument("clip_id", nargs="?")
    signals_explain.add_argument("--output-dir", type=Path)
    signals_probe = commands.add_parser("signals-probe", help="Inspect metadata-only viewer-signal availability")
    signals_probe.add_argument("urls", nargs="+", help="One or more video URLs")
    signals_show = commands.add_parser("signals-show", help="Inspect cached aggregate signal tracks")
    signals_show.add_argument("video_id")
    signals_show.add_argument("--output-dir", type=Path)
    signals_show.add_argument("--track", help="Show only one named signal track")
    signals_show.add_argument("--from", dest="from_seconds", type=_parse_time_value)
    signals_show.add_argument("--to", dest="to_seconds", type=_parse_time_value)
    signals_align = commands.add_parser("signals-align", help="Measure lag between cached signal tracks")
    signals_align.add_argument("video_id")
    signals_align.add_argument("--a", required=True, help="First track (for example: chat)")
    signals_align.add_argument("--b", required=True, help="Second track (for example: loudness)")
    signals_align.add_argument("--max-lag-sec", type=float, default=60)
    signals_align.add_argument("--output-dir", type=Path)
    signals_compute = commands.add_parser("signals-compute", help="Compute audio signals for a local media file")
    signals_compute.add_argument("source", type=Path)
    signals_compute.add_argument("--from", dest="from_seconds", type=_parse_time_value)
    signals_compute.add_argument("--to", dest="to_seconds", type=_parse_time_value)
    signals_compute.add_argument("--tracks", default="loudness,dead_air,speech_rate")
    signals_compute.add_argument("--output-dir", type=Path)
    fetch_model = commands.add_parser("signals-fetch-model", help="Download a verified optional signal model")
    fetch_model.add_argument("model", choices=["yamnet"])
    fetch_model.add_argument("--yes", action="store_true", help="Skip the model-download confirmation prompt")
    context_command = commands.add_parser("context-estimate", help="Estimate local LLM context requirements")
    context_command.add_argument("--preset", choices=["default", "low_vram"])
    context_command.add_argument("--window-min", type=int)
    config_show = commands.add_parser("config-show", help="Show effective settings and their sources")
    config_show.add_argument("--preset", choices=["default", "low_vram"])
    evaluate = commands.add_parser("evaluate", help="Compare analysis variants against labeled moments")
    evaluate.add_argument("labels", type=Path)
    evaluate.add_argument("--variants", default="trends_off,trends_on")
    evaluate.add_argument("--variants-file", type=Path)
    evaluate.add_argument("--top-n", default="3,5,10")
    evaluate.add_argument("--iou", type=float, default=0.3)
    evaluate.add_argument("--repeats", type=int, default=1)
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument("--dry-run", action="store_true")
    evaluate.add_argument("--yes", action="store_true", help="Confirm paid API evaluation costs")
    evaluate_init = commands.add_parser("evaluate-init", help="Write an empty evaluation labels skeleton")
    evaluate_init.add_argument("source", nargs="+", help="Video URL or local file path(s) to annotate later")
    commands.add_parser("gui", help="Launch the Clip Finder desktop application")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging, and run the requested command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    preset_override = getattr(args, "preset", None)
    config = load_config(args.config, preset_override=preset_override) if preset_override else load_config(args.config)
    try:
        if args.command == "update-ytdlp":
            executable = YtDlp().ensure_installed(force=True)
            LOGGER.info("yt-dlp is ready at %s", executable)
        elif args.command == "analyze":
            _analyze(args, config)
        elif args.command == "list":
            _list(args, config)
        elif args.command == "candidates-explain":
            _candidates_explain(args, config)
        elif args.command == "export":
            _export(args, config)
        elif args.command == "feedback-list":
            _feedback_list(args, config)
        elif args.command == "feedback-summary":
            _feedback_summary(args, config)
        elif args.command == "feedback-delete":
            _feedback_delete(args, config)
        elif args.command == "feedback-export-labels":
            _feedback_export_labels(args, config)
        elif args.command == "trends-lookup":
            _trends_lookup(args, config)
        elif args.command == "trends-explain":
            _trends_explain(args, config)
        elif args.command == "signals-probe":
            _signals_probe(args.urls)
        elif args.command == "signals-show":
            _signals_show(args, config)
        elif args.command == "signals-align":
            _signals_align(args, config)
        elif args.command == "signals-compute":
            _signals_compute(args, config)
        elif args.command == "signals-fetch-model":
            _signals_fetch_model(args)
        elif args.command == "signals-explain":
            _signals_explain(args, config)
        elif args.command == "context-estimate":
            settings = dict(config)
            if args.window_min is not None:
                settings["window_min"] = args.window_min
            _print_context_estimate(settings, detailed=True)
        elif args.command == "config-show":
            effective, sources = load_config_with_sources(args.config, args.preset)
            _show_config(effective, sources)
        elif args.command == "evaluate":
            _evaluate(args, config)
        elif args.command == "evaluate-init":
            _evaluate_init(args.source)
        elif args.command == "gui":
            from clipfinder.gui.app import main as gui_main

            return gui_main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


def _analyze(args: argparse.Namespace, config: dict[str, object]) -> None:
    options = _options(args, config)
    if options.get("llm_provider") == "local":
        _print_context_estimate(options)
    options.update({"source": args.source, "update_ytdlp": args.update_ytdlp})
    result = run_analysis(options)
    LOGGER.info("Saved %d clips to %s", len(result["clips"]), result["clips_path"])
    warnings = result.get("warnings", [])
    if warnings and all(isinstance(item, dict) for item in warnings):
        grouped: dict[str, dict[str, list[str]]] = {}
        for item in warnings:
            if isinstance(item, dict):
                level = str(item.get("level", "warning"))
                message = str(item.get("message", ""))
                grouped.setdefault(str(item.get("stage", "analysis")), {}).setdefault(level, []).append(message)
        summary = "; ".join(
            f"{stage} ({level}): {', '.join(messages)}"
            for stage, levels in sorted(grouped.items())
            for level, messages in sorted(levels.items())
        )
        logger = LOGGER.warning if any(
            isinstance(item, dict) and item.get("level") == "warning" for item in warnings
        ) else LOGGER.info
        logger("Analysis completed with %d warning(s): %s", len(warnings), summary)
    elif warnings:
        LOGGER.warning("Analysis completed with %d warning(s): %s", len(warnings), "; ".join(warnings))


def _print_context_estimate(settings: dict[str, object], detailed: bool = False) -> None:
    estimate = estimate_context(settings)
    LOGGER.info(
        "Estimated local LLM context: %s tokens (largest stage: %s)",
        f"{estimate['recommended_context_tokens']:,}",
        max(estimate["stages"], key=lambda stage: estimate["stages"][stage]["total_tokens"]),
    )
    if detailed:
        for stage, values in estimate["stages"].items():
            LOGGER.info(
                "  %s: input %s + output reserve %s = %s tokens",
                stage,
                f"{values['input_tokens']:,}",
                f"{values['output_reserve_tokens']:,}",
                f"{values['total_tokens']:,}",
            )
    if estimate["warning"]:
        LOGGER.warning("%s", estimate["warning"])


def _show_config(config: dict[str, object], sources: dict[str, str]) -> None:
    """Print sorted effective values while redacting credential-shaped fields."""
    from clipfinder.presets import flatten_mapping

    for key, value in sorted(flatten_mapping(config).items()):
        normalized_key = key.casefold()
        key_segments = set(normalized_key.replace(".", "_").split("_"))
        sensitive = (
            "api_key" in normalized_key
            or "api_keys" in normalized_key
            or bool(key_segments & {"password", "secret", "token"})
        )
        rendered = "[redacted]" if sensitive and value else json.dumps(value, ensure_ascii=False, default=str)
        print(f"{key}: {rendered}  [{sources.get(key, 'default')}]")


def _evaluate(args: argparse.Namespace, config: dict[str, object]) -> None:
    if not 0 <= args.iou <= 1:
        raise ValueError("--iou must be between 0 and 1")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    top_ns = _parse_top_ns(args.top_n)
    videos = load_labels(args.labels)
    variants = load_variants(args.variants, args.variants_file)
    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    plan = build_plan(videos, variants, dict(config), top_ns, args.repeats, output_dir, args.config)
    _print_evaluation_plan(plan)
    if args.dry_run:
        LOGGER.info("Dry run complete; no analysis or provider calls were made.")
        return
    if plan["paid_api_required"] and not args.yes:
        try:
            answer = input("This evaluation includes a paid API provider. Continue? [y/N] ").strip().casefold()
        except EOFError:
            answer = ""
        if answer not in {"y", "yes"}:
            LOGGER.info("Evaluation cancelled before analysis.")
            return
    report, json_path, markdown_path = run_evaluation(
        videos, variants, dict(config), top_ns, args.iou, args.repeats,
        output_dir, args.config,
    )
    _print_evaluation_table(report)
    LOGGER.info("Wrote evaluation reports: %s and %s", json_path, markdown_path)


def _evaluate_init(sources: list[str]) -> None:
    from clipfinder.evaluation.runner import _source_id

    payload = skeleton_for_sources(sources)
    for video in payload["videos"]:
        video["id"] = _source_id(video["source"])
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _feedback_storage(args: argparse.Namespace, config: dict[str, object]) -> ClipStorage:
    return ClipStorage(args.output_dir or Path(str(config.get("output_dir", "output"))))


def _feedback_list(args: argparse.Namespace, config: dict[str, object]) -> None:
    events = _feedback_storage(args, config).list_feedback(video_id=args.video, event_type=args.type)
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for event in events:
        grouped.setdefault((str(event["video_id"]), str(event["clip_id"])), []).append(event)
    for event in events:
        event["derived_label"] = derive_label(grouped[(str(event["video_id"]), str(event["clip_id"]))])
    print(json.dumps(events, indent=2, ensure_ascii=False))


def _feedback_summary(args: argparse.Namespace, config: dict[str, object]) -> None:
    storage = _feedback_storage(args, config)
    events = storage.list_feedback(video_id=args.video)
    print(json.dumps(summarize_feedback(events), indent=2, ensure_ascii=False))


def _feedback_delete(args: argparse.Namespace, config: dict[str, object]) -> None:
    if not args.yes:
        target = f"video '{args.video}'" if args.video else "all videos"
        try:
            answer = input(f"Permanently delete feedback for {target}? [y/N] ").strip().casefold()
        except EOFError:
            answer = ""
        if answer not in {"y", "yes"}:
            LOGGER.info("Feedback deletion cancelled.")
            return
    deleted = _feedback_storage(args, config).delete_feedback(video_id=args.video)
    LOGGER.info("Deleted %d feedback event(s).", deleted)


def _feedback_export_labels(args: argparse.Namespace, config: dict[str, object]) -> None:
    if args.min_positives < 1:
        raise ValueError("--min-positives must be at least 1")
    video_ids = None
    if args.videos:
        video_ids = {item.strip() for item in args.videos.split(",") if item.strip()}
        if not video_ids:
            raise ValueError("--videos must contain at least one video ID")
    report = export_feedback_labels(
        _feedback_storage(args, config), args.out, video_ids=video_ids,
        include_exported=args.include_exported, min_positives=args.min_positives,
        include_excerpts=args.include_excerpts,
    )
    for video in report["skipped_videos"]:
        LOGGER.warning("Skipped video %s: %s", video["video_id"], video["reason"])
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _parse_top_ns(value: str) -> list[int]:
    try:
        values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as error:
        raise ValueError("--top-n must be a comma-separated list of positive integers") from error
    if not values or any(item < 1 for item in values):
        raise ValueError("--top-n must be a comma-separated list of positive integers")
    return values


def _print_evaluation_plan(plan: dict[str, object]) -> None:
    LOGGER.info(
        "Evaluation plan: %d videos, %d labeled moments, %d repeat(s), top-N=%s",
        plan["video_count"], plan["labeled_moment_count"], plan["repeats"], ",".join(map(str, plan["top_n"])),
    )
    for name, variant in plan["variants"].items():
        shared = f"; base shared with {variant['shared_base_with']}" if variant["shared_base_with"] else ""
        LOGGER.info(
            "  %s: ~%d LLM calls, ~%d trend-provider requests, provider=%s%s",
            name, variant["estimated_llm_calls"], variant["estimated_provider_requests"],
            variant["llm_provider"], shared,
        )
    LOGGER.info(
        "Estimated total: ~%d LLM calls, ~%d trend-provider requests",
        plan["estimated_llm_calls"], plan["estimated_provider_requests"],
    )
    LOGGER.info("%s", plan["duration_note"])


def _print_evaluation_table(report: dict[str, object]) -> None:
    print("Variant       N   Hit rate   Precision   Mean IoU   Avg rank")
    print("------------ --- ---------- ----------- ---------- ----------")
    for name, variant in report["variants"].items():
        for top_n, aggregate in variant["aggregate"].items():
            micro = aggregate["micro"]
            print(
                f"{name:<12} {top_n:>3} {micro['hit_rate']['mean'] or 0:>10.3f} "
                f"{micro['precision_at_n']['mean'] or 0:>11.3f} "
                f"{micro['mean_iou']['mean'] or 0:>10.3f} "
                f"{micro['average_rank']['mean'] or 0:>10.3f}"
            )


def _list(args: argparse.Namespace, config: dict[str, object]) -> None:
    storage = ClipStorage(args.output_dir or Path(str(config["output_dir"])))
    clips = storage.list_clips(args.video_id)
    if not clips:
        LOGGER.info("No clips found for %s", args.video_id)
        return
    for clip in clips:
        LOGGER.info("%5.1f  %s-%s  %s  %s", clip.score, clip.start_hms, clip.end_hms, clip.title, clip.url_with_timestamp or "")


def _candidates_explain(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Print per-candidate proposal, snapped range, and validation outcome."""
    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    path = output_dir / args.video_id / "rejected_candidates.json"
    if not path.is_file():
        raise FileNotFoundError(f"Candidate diagnostics were not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"Candidates for {payload.get('title') or args.video_id} ({args.video_id})")
    candidates = payload.get("candidates", [])
    if not candidates:
        print("No final-ranked candidates were recorded.")
        return
    for candidate in candidates:
        def display(key: str) -> str:
            value = candidate.get(key)
            return f"{float(value):.3f}s" if isinstance(value, (int, float)) else "-"

        print(
            f"{candidate.get('candidate_id', '?')} {str(candidate.get('status', 'unknown')).upper()} "
            f"proposed={display('candidate_start')}..{display('candidate_end')} "
            f"snapped={display('snapped_start')}..{display('snapped_end')} "
            f"final={display('final_start')}..{display('final_end')} "
            f"duration={display('duration')} reason={candidate.get('reason') or '-'}"
        )


def _export(args: argparse.Namespace, config: dict[str, object]) -> None:
    output_dir = args.output_dir or Path(str(config["output_dir"]))
    storage = ClipStorage(output_dir)
    clips = storage.list_clips(args.video_id)
    if not clips:
        raise ValueError(f"No stored clips found for video {args.video_id}")
    metadata_path = output_dir / args.video_id / "clips.json"
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    source = args.source or payload.get("metadata", {}).get("source_url")
    if not source:
        raise ValueError("The original source is unavailable; pass --source with a video URL or file path")
    is_url = urlparse(source).scheme in {"http", "https"}
    video_path = YtDlp().download_video(source, args.video_id, output_dir / args.video_id) if is_url else Path(source)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file for export was not found: {video_path}")
    ffmpeg = require_ffmpeg()
    export_dir = output_dir / args.video_id / "exported"
    export_dir.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        destination = export_dir / f"{clip.id}.mp4"
        command = [str(ffmpeg), "-y", "-ss", f"{clip.start_seconds:.3f}", "-to", f"{clip.end_seconds:.3f}", "-i", str(video_path)]
        command.extend(["-c", "copy"] if args.fast else ["-c:v", "libx264", "-c:a", "aac"])
        command.append(str(destination))
        subprocess.run(command, check=True, capture_output=True, text=True)
        LOGGER.info("Exported %s", destination)


def _trends_lookup(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Look up provider signals directly and display cache status and metrics."""
    from clipfinder.trends.cache import TrendCache
    from clipfinder.trends.registry import cache_provider_key, create_trend_provider
    from clipfinder.trends.terms import normalize_term

    settings = {**DEFAULTS["trends"], **(config.get("trends") or {})}
    provider_name = args.provider or str(settings.get("provider", "wikipedia"))
    settings["provider"] = provider_name
    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    cache = TrendCache(
        output_dir / "clips.db",
        ttl_hours=float(settings.get("cache_ttl_hours", 24)),
        negative_ttl_hours=float(settings.get("negative_ttl_hours", 6)),
    )
    geo = args.geo or str(settings.get("geo", "US"))
    language = args.language or str(settings.get("language", "en"))
    timeframe = args.timeframe or str(settings.get("timeframe", "7d"))
    previous = {
        normalize_term(term): cache.get(
            provider_name, term, geo, language, timeframe,
            provider_key=cache_provider_key(provider_name, settings),
        )
        for term in args.terms
    }
    provider = create_trend_provider(provider_name, settings, cache)
    try:
        signals = provider.lookup(args.terms, geo, language, timeframe)
    finally:
        provider.close()
    metric_labels = {
        "google_trends": ("RECENT INDEX", "BASELINE INDEX"),
        "youtube": ("RECENT COUNT/D", "BASELINE COUNT/D"),
    }
    recent_label, baseline_label = metric_labels.get(
        provider_name, ("RECENT VIEWS/D", "BASELINE VIEWS/D"),
    )
    print(
        f"{'TERM':<32} {'VALUE':>7} {recent_label:>15} "
        f"{baseline_label:>15} {'CACHED':>7}  STATUS"
    )
    for signal in signals:
        raw = signal.raw
        recent = raw.get("recent_mean_daily_views", raw.get("recent_level", raw.get("recent_count_per_day", "-")))
        baseline = raw.get("baseline_mean_daily_views", raw.get("baseline_level", raw.get("baseline_count_per_day", "-")))
        was_cached = previous.get(normalize_term(signal.term)) is not None
        status = "ok" if signal.ok else str(signal.error or "unavailable")
        print(
            f"{signal.term[:32]:<32} {signal.value_0_100:>7.2f} {str(recent):>15} "
            f"{str(baseline):>15} {('yes' if was_cached else 'no'):>7}  {status}"
        )
    for warning in getattr(provider, "warnings", []):
        LOGGER.warning("Trend provider: %s", warning)


def _trends_explain(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Print the stored trend-score audit details for each clip in a video."""
    from clipfinder.trends.terms import normalize_term

    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    storage = ClipStorage(output_dir)
    clips = storage.list_clips(args.video_id)
    if not clips:
        raise ValueError(f"No stored clips found for video {args.video_id}")
    trends_path = output_dir / args.video_id / "trends.json"
    trend_data = json.loads(trends_path.read_text(encoding="utf-8"))
    signals = {
        normalize_term(str(signal.get("term", ""))): signal
        for signal in trend_data.get("signals", [])
        if isinstance(signal, dict)
    }
    if trend_data.get("error"):
        print(f"Trend stage warning: {trend_data['error']}")
    for clip in clips:
        base_score = clip.score if clip.base_score is None else clip.base_score
        print(f"Clip: {clip.title} [{clip.id}]")
        print(f"  base_score: {base_score:.2f}")
        if not clip.trend_terms:
            print("  terms: none attached")
        for term in clip.trend_terms:
            signal = signals.get(normalize_term(term.term), {})
            signal_value = term.signal_value
            if signal_value is None:
                signal_value = signal.get("value_0_100")
            value_text = "unavailable" if signal_value is None else f"{float(signal_value):.2f}"
            qualified_text = "yes" if term.qualified else f"no ({term.disqualify_reason or 'not qualified'})"
            print(
                f"  term: {term.term} | signal={value_text} | relevance={term.relevance:.2f} "
                f"| qualified={qualified_text}"
            )
        print(f"  trend_score: {'null' if clip.trend_score is None else f'{clip.trend_score:.2f}'}")
        print(f"  trend_boost: {'null' if clip.trend_boost is None else f'{clip.trend_boost:.2f}'}")
        if clip.trend_reason:
            print(f"  trend_reason: {clip.trend_reason}")
        print(f"  final score: {clip.score:.2f}")


def _signals_probe(urls: list[str]) -> None:
    """Print viewer-signal availability using yt-dlp metadata only."""
    import statistics
    from clipfinder.signals.probe import inspect_signal_availability

    downloader = YtDlp()
    try:
        for source in urls:
            print(f"URL: {source}")
            try:
                raw = downloader.metadata_payload(source)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                detail = getattr(error, "stderr", None) or getattr(error, "output", None) or str(error)
                compact = " ".join(str(detail).split())
                if any(marker in compact.casefold() for marker in ("private video", "video unavailable", "age-restricted", "sign in")):
                    compact = f"Video is private, removed, or age-restricted ({compact[:220]})"
                print(f"  error: {compact[:400] or type(error).__name__}")
                continue
            heatmap = raw.get("heatmap")
            buckets = [item for item in heatmap if isinstance(item, dict)] if isinstance(heatmap, list) else []
            availability = inspect_signal_availability(raw)
            widths: list[float] = []
            bucket_values: list[float] = []
            for bucket in buckets:
                try:
                    width = float(bucket["end_time"]) - float(bucket["start_time"])
                    value = float(bucket["value"])
                except (KeyError, TypeError, ValueError):
                    continue
                if width > 0:
                    widths.append(width)
                    bucket_values.append(value)
            print(f"  extractor: {raw.get('extractor_key') or raw.get('extractor') or 'unknown'}")
            print(f"  duration: {float(raw.get('duration') or 0):.3f}s")
            print(f"  heatmap: {'present' if availability[0]['available'] else 'absent'}")
            print(f"  bucket_count: {len(buckets)}")
            if widths:
                print(
                    f"  bucket_width_sec: min={min(widths):.3f} median={statistics.median(widths):.3f} "
                    f"max={max(widths):.3f}"
                )
                print(f"  value_range: min={min(bucket_values):.6f} max={max(bucket_values):.6f}")
                try:
                    first_value = float(buckets[0]["value"])
                    print(f"  first_bucket_is_maximum: {first_value == max(bucket_values)}")
                except (KeyError, TypeError, ValueError):
                    print("  first_bucket_is_maximum: unknown")
            else:
                print("  bucket_width_sec: unavailable")
                print("  value_range: unavailable")
                print("  first_bucket_is_maximum: unavailable")
            print(f"  live_chat: {'listed' if availability[1]['available'] else 'not listed'}")
    finally:
        downloader.close()


def _signals_show(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Display aggregate track statistics and peak summaries from signals.json."""
    from clipfinder.models import SignalTrack

    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    cache_path = output_dir / args.video_id / "signals.json"
    if not cache_path.is_file():
        print(f"No cached viewer signals found for {args.video_id}.")
        return
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read signal cache {cache_path}: {error}") from error
    tracks: list[SignalTrack] = []
    for entry in (payload.get("providers") or {}).values():
        if isinstance(entry, dict):
            tracks.extend(SignalTrack.model_validate(item) for item in entry.get("tracks", []))
    requested_track = getattr(args, "track", None)
    if requested_track:
        tracks = [track for track in tracks if track.name == requested_track]
        if not tracks:
            raise ValueError(f"No cached signal track named {requested_track!r} for {args.video_id}")
    if not tracks:
        print(f"No signal tracks are cached for {args.video_id}.")
        return
    _print_signal_tracks(
        tracks,
        getattr(args, "from_seconds", None),
        getattr(args, "to_seconds", None),
    )


def _signals_align(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Report the strongest shared-grid correlation lag for two cached tracks."""
    from clipfinder.models import SignalTrack
    from clipfinder.signals.tracks import correlate_tracks

    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    cache_path = output_dir / args.video_id / "signals.json"
    if not cache_path.is_file():
        raise ValueError(f"No cached signal tracks found for {args.video_id}")
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        tracks = [
            SignalTrack.model_validate(item)
            for provider in (payload.get("providers") or {}).values()
            if isinstance(provider, dict)
            for item in provider.get("tracks", [])
        ]
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"Could not read signal cache {cache_path}: {error}") from error
    aliases = {"chat": "chat_rate", "heatmap": "viewer_heatmap", "energy": "loudness"}
    requested_a = aliases.get(args.a, args.a)
    requested_b = aliases.get(args.b, args.b)
    by_name = {track.name: track for track in tracks}
    if requested_a not in by_name or requested_b not in by_name:
        raise ValueError(
            f"Could not find both tracks ({requested_a!r}, {requested_b!r}); "
            f"cached tracks: {', '.join(sorted(by_name)) or 'none'}"
        )
    track_a = by_name[requested_a]
    track_b = by_name[requested_b]
    if not track_a.available or not track_b.available:
        raise ValueError("Both tracks must be available to calculate alignment")
    result = correlate_tracks(track_a, track_b, args.max_lag_sec)
    zero = "unavailable" if result.correlation_at_zero is None else f"{result.correlation_at_zero:.3f}"
    best = "unavailable" if result.correlation_at_best is None else f"{result.correlation_at_best:.3f}"
    print(f"Tracks: {track_a.name} (A) vs {track_b.name} (B), grid={track_a.grid_sec:g}s")
    print(f"Best lag: {result.best_lag_sec:+.1f}s (positive means B follows A)")
    print(f"Correlation at lag 0: {zero} (n={result.sample_count_at_zero})")
    print(f"Correlation at best lag: {best} (n={result.sample_count_at_best})")
    if result.correlation_at_best is None:
        print("Reading: insufficient shared variation to estimate a reliable lag.")
    elif result.correlation_at_best < 0.2:
        print("Reading: weak positive correlation; the best lag is not reliable evidence of a clock offset.")
    elif abs(result.best_lag_sec) <= track_a.grid_sec:
        print("Reading: the tracks align at approximately zero lag; no correction is indicated.")
    else:
        print(
            f"Reading: B is best matched {abs(result.best_lag_sec):.1f}s "
            f"{'later' if result.best_lag_sec > 0 else 'earlier'} than A; "
            "a provider clock correction would shift B in the opposite direction."
        )


def _print_signal_tracks(
    tracks: list[SignalTrack], from_seconds: float | None = None, to_seconds: float | None = None,
) -> None:
    """Print statistics and peak summaries for selected track time ranges."""
    import statistics

    from clipfinder.signals.tracks import detect_peaks
    from clipfinder.signals.providers.heatmap import (
        HEATMAP_MIN_PEAK_PROMINENCE,
        HEATMAP_MIN_PEAK_SEPARATION_SEC,
    )

    if from_seconds is not None and to_seconds is not None and to_seconds <= from_seconds:
        raise ValueError("--to must be greater than --from")
    for track in tracks:
        values = [
            item for item in track.values
            if (from_seconds is None or item.end_seconds > from_seconds)
            and (to_seconds is None or item.start_seconds < to_seconds)
        ]
        print(f"Track: {track.name} ({track.source})")
        print(f"  available: {track.available}" + (f" ({track.reason})" if track.reason else ""))
        print(f"  role: {track.role}")
        print(f"  native_resolution_sec: {track.native_resolution_sec:g}")
        print(f"  grid_sec: {track.grid_sec:g}")
        if not values:
            print("  min/max/mean: unavailable")
            print("  top peaks: none")
            print("  sparkline: (empty)")
            continue
        samples = [item.value for item in values]
        print(f"  min/max/mean: {min(samples):.3f}/{max(samples):.3f}/{statistics.mean(samples):.3f}")
        if track.role == "negative":
            intervals = _active_signal_intervals(values)
            if intervals:
                for start, end in intervals[:5]:
                    print(f"  negative interval: {start:.1f}-{end:.1f}s")
            else:
                print("  negative intervals: none")
            print("  top peaks: not applicable (negative-role track)")
            peaks = []
        else:
            peaks = track.peaks or detect_peaks(
                track, 600, HEATMAP_MIN_PEAK_PROMINENCE, HEATMAP_MIN_PEAK_SEPARATION_SEC,
            )
            peaks = [
                peak for peak in peaks
                if (from_seconds is None or peak.end_seconds > from_seconds)
                and (to_seconds is None or peak.start_seconds < to_seconds)
            ]
        for peak in sorted(peaks, key=lambda item: -item.prominence)[:5]:
            print(
                f"  peak: {peak.start_seconds:.1f}-{peak.end_seconds:.1f}s "
                f"native={peak.native_start_seconds:.1f}-{peak.native_end_seconds:.1f}s "
                f"value={peak.value:.3f} prominence={peak.prominence:.3f}"
            )
        if track.role != "negative" and not peaks:
            print("  top peaks: none")
        bins = " .:-=+*#%@"
        width = 40
        spark = []
        for index in range(width):
            start = index * len(samples) // width
            end = max(start + 1, (index + 1) * len(samples) // width)
            value = statistics.mean(samples[start:min(end, len(samples))])
            spark.append(bins[round(value * (len(bins) - 1))])
        print(f"  sparkline: {''.join(spark)}")


def _active_signal_intervals(values: list[object], threshold: float = 0.5) -> list[tuple[float, float]]:
    """Group adjacent active signal cells into absolute time intervals."""
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    end = 0.0
    for value in values:
        if value.value >= threshold:
            if start is None:
                start = value.start_seconds
            end = value.end_seconds
        elif start is not None:
            intervals.append((start, end))
            start = None
    if start is not None:
        intervals.append((start, end))
    return intervals


def _signals_compute(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Compute selected local audio tracks and print their signal summary."""
    from clipfinder.models import SourceMetadata, Transcript
    from clipfinder.signals.runner import run_signal_stage

    source = args.source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input media file does not exist: {source}")
    duration = probe_duration(source)
    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    video_id = hashlib.sha256(f"{source}\0{source.stat().st_size}".encode("utf-8")).hexdigest()[:16]
    video_dir = output_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    if source.suffix.casefold() in {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}:
        audio_path = source
    else:
        audio_path = video_dir / f"{video_id}-audio.mp3"
        if not audio_path.is_file():
            extract_audio(source, audio_path)
    transcript_path = video_dir / "transcript.json"
    transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8")) if transcript_path.is_file() else None
    requested = {item.strip() for item in args.tracks.split(",") if item.strip()}
    valid = {"loudness", "dead_air", "speech_rate", "laughter", "applause_cheer"}
    if not requested or requested - valid:
        raise ValueError(f"--tracks must contain one or more of: {', '.join(sorted(valid))}")
    signals = {**DEFAULTS["signals"], **(config.get("signals") or {})}
    signals["enabled"] = True
    signals["viewer"] = {**DEFAULTS["signals"]["viewer"], "enabled": False}
    audio_settings = {**DEFAULTS["signals"]["audio"], **(signals.get("audio") or {})}
    audio_settings.update({
        "enabled": True,
        "loudness": "loudness" in requested,
        "silence": "dead_air" in requested,
        "speech_rate": "speech_rate" in requested,
        "sound_events": {
            **DEFAULTS["signals"]["audio"]["sound_events"],
            **(audio_settings.get("sound_events") or {}),
            "enabled": bool(requested & {"laughter", "applause_cheer"}),
        },
    })
    signals["audio"] = audio_settings
    metadata = SourceMetadata(
        video_id=video_id, title=source.stem, duration=duration,
        source_url=str(source), is_local=True,
    )
    range_start = args.from_seconds if args.from_seconds is not None else 0.0
    range_end = args.to_seconds if args.to_seconds is not None else duration
    if range_start >= duration or range_end > duration or range_end <= range_start:
        raise ValueError("requested time range must be increasing and within the media duration")
    partial_range = args.from_seconds is not None or args.to_seconds is not None
    temporary_cache = tempfile.TemporaryDirectory(prefix="clipfinder-signals-compute-") if partial_range else None
    cache_dir = Path(temporary_cache.name) if temporary_cache else video_dir
    try:
        tracks, warnings = run_signal_stage(
            metadata, str(source), signals, cache_dir, None,
            audio_path=audio_path, transcript=transcript,
            range_start_seconds=range_start, range_end_seconds=range_end,
        )
    finally:
        if temporary_cache:
            temporary_cache.cleanup()
    for warning in warnings:
        log = LOGGER.warning if warning.get("level") == "warning" else LOGGER.info
        log("%s", warning["message"])
    selected = [
        track for track in tracks
        if track.name in requested or (track.name == "pause_density" and "speech_rate" in requested)
    ]
    _print_signal_tracks(selected, args.from_seconds, args.to_seconds)


def _signals_fetch_model(args: argparse.Namespace) -> None:
    """Download and verify an opt-in signal model into the per-user model directory."""
    from clipfinder.signals.providers.sound_events import fetch_yamnet_model

    model_path = fetch_yamnet_model(yes=args.yes)
    if model_path is None:
        print("Model installation cancelled.")
        return
    print(f"Installed YAMNet model at {model_path}")


def _signals_explain(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Print the stored signal score, boost, and evidence for selected clips."""
    output_dir = args.output_dir or Path(str(config.get("output_dir", "output")))
    clips = ClipStorage(output_dir).list_clips(args.video_id)
    if args.clip_id:
        clips = [clip for clip in clips if clip.id == args.clip_id]
    if not clips:
        raise ValueError(f"No stored clips found for video {args.video_id}")
    for clip in clips:
        print(json.dumps({
            "clip_id": clip.id,
            "title": clip.title,
            "base_score": clip.base_score,
            "signal_score": clip.signal_score,
            "signal_boost": clip.signal_boost,
            "signal_reason": clip.signal_reason,
            "signal_evidence": clip.signal_evidence,
            "trend_boost": clip.trend_boost,
            "boost_capped": clip.boost_capped,
            "final_score": clip.score,
        }, ensure_ascii=False, sort_keys=True))


def _parse_time_value(value: str) -> float:
    """Parse seconds or HH:MM:SS(.mmm) for signal display ranges."""
    try:
        seconds = float(value)
    except ValueError:
        parts = value.split(":")
        if len(parts) != 3:
            raise argparse.ArgumentTypeError("time must be seconds or HH:MM:SS(.mmm)")
        try:
            hours, minutes, remainder = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError as error:
            raise argparse.ArgumentTypeError("invalid time value") from error
        if hours < 0 or not 0 <= minutes < 60 or not 0 <= remainder < 60:
            raise argparse.ArgumentTypeError("invalid time value")
        seconds = hours * 3600 + minutes * 60 + remainder
    if seconds < 0:
        raise argparse.ArgumentTypeError("time cannot be negative")
    return seconds


def _options(args: argparse.Namespace, config: dict[str, object]) -> dict[str, object]:
    """Combine CLI overrides with loaded defaults."""
    result = config.copy()
    selected_preset = getattr(args, "preset", None)
    if selected_preset:
        result["preset"] = selected_preset
    mapping = {
        "transcriber": "transcriber", "whisper_model": "whisper_model",
        "transcription_model": "transcription_model", "transcription_base_url": "transcription_base_url",
        "llm_provider": "llm_provider",
        "llm_model": "llm_model", "llm_base_url": "llm_base_url", "top_n": "top_n", "min_len": "min_len",
        "max_len": "max_len", "window_min": "window_min", "overlap_sec": "overlap_sec", "language": "language",
        "context": "analysis_context", "output_dir": "output_dir",
    }
    for argument, key in mapping.items():
        value = getattr(args, argument, None)
        if value is not None:
            result[key] = str(value) if argument == "output_dir" else value
    for argument, preset_key in mapping.items():
        value = getattr(args, argument, None)
        if value is not None and selected_preset == "low_vram":
            LOGGER.info("Preset low_vram value for %s overridden by CLI", preset_key)
    signals = {**DEFAULTS["signals"], **(result.get("signals") or {})}
    signals["viewer"] = {**DEFAULTS["signals"]["viewer"], **(signals.get("viewer") or {})}
    signals["audio"] = {**DEFAULTS["signals"]["audio"], **(signals.get("audio") or {})}
    signals["analysis"] = {**DEFAULTS["signals"]["analysis"], **(signals.get("analysis") or {})}
    signal_override = getattr(args, "signals", None)
    if signal_override is not None:
        signals["enabled"] = signal_override
    if getattr(args, "no_audio_signals", False):
        signals["audio"]["enabled"] = False
    signal_overrides = {
        "signal_scoring": "scoring",
        "signal_prefilter": "prefilter_mode",
        "signal_skip_fraction": "prefilter_skip_fraction",
    }
    for argument, key in signal_overrides.items():
        value = getattr(args, argument, None)
        if value is not None:
            signals["analysis"][key] = value
    chat_log = getattr(args, "chat_log", None)
    if chat_log is not None:
        signals["viewer"]["chat_log_path"] = str(chat_log)
    result["signals"] = signals
    trends = {**DEFAULTS["trends"], **(result.get("trends") or {})}
    trend_overrides = {
        "trends": "enabled",
        "trend_provider": "provider",
        "trend_geo": "geo",
        "trend_timeframe": "timeframe",
        "trend_weight": "trend_weight",
        "trend_max_boost": "trend_max_boost",
        "trend_max_terms": "max_terms",
    }
    for argument, key in trend_overrides.items():
        value = getattr(args, argument, None)
        if value is not None:
            trends[key] = value
            if selected_preset == "low_vram" and key == "max_terms":
                LOGGER.info("Preset low_vram value for trends.%s overridden by CLI", key)
    result["trends"] = trends
    visual = dict(result.get("visual_analysis", {}))
    visual_overrides = {
        "visual": "enabled",
        "visual_mode": "mode",
        "visual_interval": "frame_interval_sec",
        "visual_model": "model",
        "visual_provider": "provider",
        "visual_max_frames": "max_frames",
    }
    for argument, key in visual_overrides.items():
        value = getattr(args, argument, None)
        if value is not None:
            visual[key] = value
    result["visual_analysis"] = visual
    keep_frames = getattr(args, "keep_frames", None)
    if keep_frames is not None:
        result["keep_frames"] = keep_frames
    return result


if __name__ == "__main__":
    sys.exit(main())