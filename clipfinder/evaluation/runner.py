"""Evaluation orchestration; labels are used only after all provider calls finish."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from clipfinder.config import DEFAULTS
from clipfinder.evaluation.labels import validate_label_durations
from clipfinder.evaluation.metrics import aggregate_metrics, metrics_at_n, trend_impact
from clipfinder.evaluation.report import redact_config, summarize_repeats, write_reports
from clipfinder.evaluation.variants import (
    base_analysis_signature,
    enrichment_signature,
    resolve_variant_config,
)
from clipfinder.llm.base import CandidateClip
from clipfinder.models import Clip, Transcript
from clipfinder.presets import merge_mapping

LOGGER = logging.getLogger(__name__)
METRIC_FIELDS = ("hit_rate", "precision_at_n", "mean_iou", "average_rank", "miss_rate")


def build_plan(
    videos: list[dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    base_config: dict[str, Any],
    top_ns: list[int],
    repeats: int,
    output_dir: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Estimate unique base/enrichment calls and provider requests without network I/O."""
    resolved = _resolve_all(variants, base_config, config_path, top_ns)
    variant_plan: dict[str, dict[str, Any]] = {
        name: {
            "shared_base_with": None,
            "estimated_llm_calls": 0,
            "estimated_provider_requests": 0,
            "per_video_llm_calls": {},
            "per_video_provider_requests": {},
            "llm_provider": settings.get("llm_provider", "local"),
            "paid_api": str(settings.get("llm_provider", "local")) != "local",
            "config": redact_config(settings),
        }
        for name, settings in resolved.items()
    }
    total_llm_calls = 0
    total_provider_requests = 0
    for video_index, video in enumerate(videos, 1):
        signatures = {
            name: base_analysis_signature({**settings, "analysis_context": video.get("context", "")})
            for name, settings in resolved.items()
        }
        groups: dict[str, list[str]] = defaultdict(list)
        for name, signature in signatures.items():
            groups[signature].append(name)
        seen_enrichment: set[tuple[str, str]] = set()
        for signature, names in groups.items():
            base_owner = names[0]
            owner_plan = variant_plan[base_owner]
            windows = _estimated_windows(video, resolved[base_owner], output_dir)
            base_calls = (windows + 1) * repeats
            owner_plan["per_video_llm_calls"][str(video.get("id") or video_index)] = base_calls
            owner_plan["estimated_llm_calls"] += base_calls
            for name in names[1:]:
                variant_plan[name]["shared_base_with"] = base_owner
                variant_plan[name]["per_video_llm_calls"][str(video.get("id") or video_index)] = 0
            total_llm_calls += base_calls
        for name, settings in resolved.items():
            if not (settings.get("trends") or {}).get("enabled"):
                variant_plan[name]["per_video_provider_requests"][str(video.get("id") or video_index)] = 0
                continue
            key = (signatures[name], enrichment_signature(settings))
            if key in seen_enrichment:
                variant_plan[name]["per_video_provider_requests"][str(video.get("id") or video_index)] = 0
                continue
            seen_enrichment.add(key)
            trend_calls, provider_requests = _estimate_trend_calls(settings, max(top_ns))
            calls = trend_calls * repeats
            requests = provider_requests * repeats
            variant_plan[name]["estimated_llm_calls"] += calls
            variant_plan[name]["estimated_provider_requests"] += requests
            variant_plan[name]["per_video_llm_calls"][str(video.get("id") or video_index)] = (
                variant_plan[name]["per_video_llm_calls"].get(str(video.get("id") or video_index), 0) + calls
            )
            variant_plan[name]["per_video_provider_requests"][str(video.get("id") or video_index)] = requests
            total_llm_calls += calls
            total_provider_requests += requests
    return {
        "video_count": len(videos),
        "labeled_moment_count": sum(len(video.get("good_moments", [])) for video in videos),
        "repeats": repeats,
        "top_n": top_ns,
        "estimated_llm_calls": total_llm_calls,
        "estimated_provider_requests": total_provider_requests,
        "paid_api_required": any(item["paid_api"] for item in variant_plan.values()),
        "variants": variant_plan,
        "duration_note": "Unknown uncached URL durations are estimated as one map window; cache reuse can lower actual calls.",
    }


def run_evaluation(
    videos: list[dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    base_config: dict[str, Any],
    top_ns: list[int],
    iou_threshold: float,
    repeats: int,
    output_root: Path,
    config_path: Path | None = None,
    pipeline_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run paired variants, reusing base map/reduce clips for trend-only settings."""
    if pipeline_runner is None:
        from clipfinder.pipeline import run_analysis as pipeline_runner
    from clipfinder.pipeline import _make_provider
    from clipfinder.trends.runner import run_trends_stage
    from clipfinder.trends.scoring import apply_trend_scores

    created = datetime.now(timezone.utc)
    stamp = created.strftime("%Y%m%d-%H%M%S-%f")
    evaluation_dir = output_root / "evaluations" / stamp
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    variant_settings = _resolve_all(variants, base_config, config_path, top_ns)
    _validate_known_durations(videos, output_root)
    result_map: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: defaultdict(list) for name in variants
    }
    provider_warnings: list[dict[str, str]] = []
    baseline_name = "trends_off" if "trends_off" in variants else next(iter(variants))

    for video_index, video in enumerate(videos, 1):
        source = str(video["source"])
        context = str(video.get("context", ""))
        video_settings = {
            name: {**deepcopy(settings), "source": source, "analysis_context": context, "output_dir": str(output_root)}
            for name, settings in variant_settings.items()
        }
        video_signatures = {
            name: base_analysis_signature({**settings, "analysis_context": context})
            for name, settings in video_settings.items()
        }
        for repeat_index in range(repeats):
            base_runs: dict[str, dict[str, Any]] = {}
            groups: dict[str, list[str]] = defaultdict(list)
            for name, signature in video_signatures.items():
                groups[signature].append(name)
            first_signature = next(iter(groups))
            for signature, names in groups.items():
                representative = names[0]
                settings = deepcopy(video_settings[representative])
                settings["trends"] = {**DEFAULTS["trends"], **(settings.get("trends") or {}), "enabled": False}
                settings["top_n"] = max(max(top_ns), int(settings.get("top_n", 10)))
                video_cache_id = _source_id(source)
                if repeat_index == 0:
                    cache_dir = output_root / _source_id(source) / "analysis-cache"
                    if signature != first_signature:
                        cache_dir = cache_dir / signature[:12]
                else:
                    cache_dir = evaluation_dir / "work" / video_cache_id / f"repeat-{repeat_index + 1}" / signature[:12] / "analysis-cache"
                settings["analysis_cache_dir"] = str(cache_dir)
                settings["cache_dir"] = str(output_root)
                settings["output_dir"] = str(evaluation_dir / "work" / video_cache_id / f"repeat-{repeat_index + 1}" / "results")
                result = pipeline_runner(settings)
                base_runs[signature] = result

            for name, settings in video_settings.items():
                signature = video_signatures[name]
                base_result = base_runs[signature]
                clips = list(base_result["clips"])
                trend_data = None
                if (settings.get("trends") or {}).get("enabled"):
                    transcript = base_result["transcript"]
                    metadata = base_result["metadata"]
                    candidates = [_candidate_from_clip(clip) for clip in clips]
                    llm_provider = _make_provider(settings)
                    stage_settings = {**DEFAULTS["trends"], **(settings.get("trends") or {})}
                    enrichment_key = enrichment_signature(settings)[:12]
                    if repeat_index == 0:
                        stage_cache = (
                            output_root / _source_id(source) / "evaluation-cache"
                            / signature[:12] / enrichment_key
                        )
                    else:
                        stage_cache = (
                            evaluation_dir / "work" / _source_id(source)
                            / f"repeat-{repeat_index + 1}" / signature[:12] / enrichment_key
                        )
                    trends_output = stage_cache / "trends.json"
                    try:
                        trend_data = run_trends_stage(
                            candidates,
                            llm_provider,
                            context,
                            stage_settings,
                            stage_cache,
                            trends_output,
                            output_root / "clips.db",
                            context_settings=settings,
                        )
                    finally:
                        close = getattr(llm_provider, "close", None)
                        if callable(close):
                            close()
                    for warning in trend_data.get("warnings", []):
                        entry = {
                            "variant": name,
                            "video_id": str(video.get("id") or metadata.video_id),
                            "provider": str(stage_settings.get("provider", "wikipedia")),
                            "message": str(warning),
                        }
                        if entry not in provider_warnings:
                            provider_warnings.append(entry)
                    clips = apply_trend_scores(clips, transcript.segments, trend_data, stage_settings)
                labels = video["good_moments"]
                metadata = base_result["metadata"]
                validate_label_durations([video], [metadata.duration])
                metrics = {
                    str(n): metrics_at_n(clips, labels, n, iou_threshold)
                    for n in top_ns
                }
                serialized_clips = [_jsonable(clip) for clip in clips]
                video_id = str(video.get("id") or _source_id(source) or metadata.video_id or f"video-{video_index}")
                result_map[name][video_id].append({
                    "repeat": repeat_index + 1,
                    "metrics": metrics,
                    "clips": serialized_clips,
                    "labels": deepcopy(labels),
                    "source": source,
                    "metadata": _jsonable(metadata),
                })
    report = _assemble_report(
        videos, variants, variant_settings, result_map,
        top_ns, iou_threshold, repeats, created,
    )
    report["warnings"] = provider_warnings
    report["git_commit"] = _git_commit()
    json_path, markdown_path = write_reports(report, evaluation_dir)
    return report, json_path, markdown_path


def _resolve_all(
    variants: dict[str, dict[str, Any]],
    base_config: dict[str, Any],
    config_path: Path | None,
    top_ns: list[int],
) -> dict[str, dict[str, Any]]:
    resolved = {}
    for name, overrides in variants.items():
        settings = resolve_variant_config(base_config, overrides, config_path)
        settings["top_n"] = max(max(top_ns), int(settings.get("top_n", 10)))
        resolved[name] = settings
    return resolved


def _estimate_trend_calls(settings: dict[str, Any], max_top_n: int) -> tuple[int, int]:
    trends = settings.get("trends") or {}
    candidate_count = min(max_top_n, int(trends.get("max_candidates_for_trends", 30)))
    batch_size = max(1, int(trends.get("extraction_batch_size", 4)))
    extraction_calls = math.ceil(candidate_count / batch_size) if candidate_count else 0
    term_count = min(int(trends.get("max_terms", 40)), candidate_count * 3)
    relevance_calls = math.ceil(candidate_count / batch_size) if candidate_count else 0
    provider_name = str(trends.get("provider", "wikipedia"))
    if provider_name == "youtube":
        estimated_requests = term_count * 3
    elif provider_name == "google_trends":
        batch_count = math.ceil(term_count / 4) if term_count else 0
        estimated_requests = batch_count * 2 + int(batch_count > 0)
    else:
        estimated_requests = term_count * 2
    requests = min(int(trends.get("max_requests_per_run", 60)), estimated_requests)
    anchor_calls = int(
        provider_name == "google_trends"
        and trends.get("google_auto_anchor", True)
        and term_count > 0
    )
    return extraction_calls + relevance_calls + anchor_calls, requests


def _estimated_windows(video: dict[str, Any], settings: dict[str, Any], output_dir: Path) -> int:
    source = str(video.get("source", ""))
    video_id = _source_id(source)
    transcript_path = output_dir / video_id / "transcript.json"
    if not transcript_path.is_file():
        return 1
    try:
        transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 1
    window = max(1, int(settings.get("window_min", 10))) * 60
    overlap = max(0, int(settings.get("overlap_sec", 90)))
    duration = transcript.duration
    return max(1, math.ceil(max(0.0, duration - overlap) / max(1, window - overlap)))


def _validate_known_durations(videos: list[dict[str, Any]], output_dir: Path) -> None:
    """Check labels against local, cached, and fetched metadata before model calls."""
    from clipfinder.audio import probe_duration
    from clipfinder.downloader import YtDlp

    remote_sources: list[dict[str, Any]] = []
    for video in videos:
        source = str(video["source"])
        video_id = _source_id(source)
        transcript_path = output_dir / video_id / "transcript.json"
        duration: float | None = None
        if transcript_path.is_file():
            try:
                duration = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8")).duration
            except (OSError, ValueError):
                duration = None
        elif urlparse(source).scheme.lower() not in {"http", "https"}:
            duration = probe_duration(Path(source).expanduser().resolve())
        else:
            remote_sources.append(video)
        if duration is not None:
            validate_label_durations([video], [duration])
    if remote_sources:
        downloader = YtDlp()
        try:
            for video in remote_sources:
                metadata = downloader.metadata(str(video["source"]))
                if metadata.duration is not None:
                    validate_label_durations([video], [metadata.duration])
        finally:
            downloader.close()


def _source_id(source: str) -> str:
    parsed = urlparse(source)
    if parsed.scheme.lower() not in {"http", "https"}:
        path = Path(source).expanduser().resolve()
        size = path.stat().st_size if path.is_file() else 0
        return hashlib.sha256(f"{path}\0{size}".encode("utf-8")).hexdigest()[:16]
    query_id = parse_qs(parsed.query).get("v", [None])[0]
    if query_id:
        return str(query_id)
    if parsed.hostname and parsed.hostname.lower().endswith("youtu.be"):
        return parsed.path.strip("/").split("/")[0]
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _candidate_from_clip(clip: Clip) -> CandidateClip:
    return CandidateClip(
        start_seconds=clip.start_seconds,
        end_seconds=clip.end_seconds,
        score=clip.base_score if clip.base_score is not None else clip.score,
        title=clip.title,
        hook=clip.hook,
        reason=clip.reason,
        transcript_excerpt=clip.transcript_excerpt,
    )


def _assemble_report(
    videos: list[dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    variant_settings: dict[str, dict[str, Any]],
    result_map: dict[str, dict[str, list[dict[str, Any]]]],
    top_ns: list[int],
    threshold: float,
    repeats: int,
    created: datetime,
) -> dict[str, Any]:
    variant_reports: dict[str, Any] = {}
    paired: list[dict[str, Any]] = []
    baseline_name = "trends_off" if "trends_off" in variants else next(iter(variants))
    for name, per_video_map in result_map.items():
        per_video_records = []
        for video_index, video in enumerate(videos, 1):
            video_id = str(video.get("id") or _source_id(str(video["source"])) or f"video-{video_index}")
            repeats_data = per_video_map.get(video_id, [])
            if not repeats_data:
                continue
            mean_metrics = {}
            for n in top_ns:
                n_key = str(n)
                mean_metrics[n_key] = {
                    metric: summarize_repeats([item["metrics"][n_key][metric] for item in repeats_data])
                    for metric in METRIC_FIELDS
                }
            per_video_records.append({
                "video_id": video_id,
                "source": str(video["source"]),
                "title": repeats_data[0].get("metadata", {}).get("title"),
                "duration": repeats_data[0].get("metadata", {}).get("duration"),
                "labeled_moment_count": len(video["good_moments"]),
                "good_moments": deepcopy(video["good_moments"]),
                "repeats": repeats_data,
                "mean_metrics": mean_metrics,
            })
        aggregate = {}
        for n in top_ns:
            n_key = str(n)
            run_aggregates = []
            for repeat in range(1, repeats + 1):
                run_metrics = [
                    video_data["metrics"][n_key]
                    for video_id in per_video_map
                    for video_data in per_video_map[video_id]
                    if video_data["repeat"] == repeat
                ]
                run_aggregates.append(aggregate_metrics(run_metrics))
            aggregate[n_key] = {
                "videos": len(per_video_records),
                "labeled_moments": sum(len(video["good_moments"]) for video in videos),
                **{
                    kind: {
                        metric: summarize_repeats([item[kind].get(metric) for item in run_aggregates])
                        for metric in METRIC_FIELDS
                    }
                    for kind in ("micro", "macro")
                },
            }
        variant_reports[name] = {
            "config": redact_config({
                key: value for key, value in variant_settings[name].items()
                if key not in {"source", "output_dir", "analysis_context", "analysis_cache_dir"}
            }),
            "per_video": per_video_records,
            "aggregate": aggregate,
        }

    trend_impacts: dict[str, list[dict[str, Any]]] = {name: [] for name in variants}
    if baseline_name in result_map:
        for name, per_video_map in result_map.items():
            if name == baseline_name:
                continue
            for video in videos:
                video_id = str(video.get("id") or _source_id(str(video["source"])))
                baseline_values = result_map[baseline_name].get(video_id, [])
                variant_values = per_video_map.get(video_id, [])
                for n in top_ns:
                    n_key = str(n)
                    deltas: dict[str, list[float]] = {metric: [] for metric in METRIC_FIELDS}
                    if video["good_moments"] and baseline_values and variant_values:
                        for metric in METRIC_FIELDS:
                            left = fmean_defined([item["metrics"][n_key][metric] for item in variant_values])
                            right = fmean_defined([item["metrics"][n_key][metric] for item in baseline_values])
                            if left is not None and right is not None:
                                deltas[metric].append(left - right)
                    paired.append({
                        "variant": name,
                        "baseline": baseline_name,
                        "video_id": video_id,
                        "top_n": n,
                        "sample_size": 1 if video["good_moments"] and baseline_values and variant_values else 0,
                        "differences": {key: summarize_repeats(value) for key, value in deltas.items()},
                        "significance_claim": False,
                    })
            if (variant_settings[name].get("trends") or {}).get("enabled"):
                for video in videos:
                    video_id = str(video.get("id") or _source_id(str(video["source"])))
                    baseline_values = result_map[baseline_name].get(video_id, [])
                    variant_values = per_video_map.get(video_id, [])
                    for before in baseline_values:
                        after = next((item for item in variant_values if item["repeat"] == before["repeat"]), None)
                        if after is None:
                            continue
                        for n in top_ns:
                            trend_impacts[name].append({
                                "video_id": video_id,
                                "repeat": before["repeat"],
                                "top_n": n,
                                "impact": trend_impact(
                                    before["clips"], after["clips"], video["good_moments"], n, threshold,
                                ),
                            })
    labeled_video_count = sum(bool(video["good_moments"]) for video in videos)
    notes = []
    if labeled_video_count < 10:
        notes.append(f"Only {labeled_video_count} labeled videos; paired differences are descriptive and are not statistically significant evidence.")
    return {
        "created_at": created.isoformat(),
        "git_commit": None,
        "iou_threshold": threshold,
        "top_n": top_ns,
        "repeats": repeats,
        "labeled_video_count": labeled_video_count,
        "video_count": len(videos),
        "labeled_moment_count": sum(len(video["good_moments"]) for video in videos),
        "variants": variant_reports,
        "trend_impact": trend_impacts,
        "paired_differences": paired,
        "notes": notes,
    }


def fmean_defined(values: list[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None