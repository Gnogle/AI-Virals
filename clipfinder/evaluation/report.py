"""Evaluation report serialization and repeat-variance summaries."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from clipfinder.presets import flatten_mapping


def redact_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe config snapshot with credential-shaped values redacted."""
    def redact(value: Any, path: str = "") -> Any:
        if isinstance(value, dict):
            return {key: redact(item, f"{path}.{key}" if path else str(key)) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item, path) for item in value]
        normalized_path = path.casefold()
        path_segments = set(normalized_path.replace(".", "_").split("_"))
        if (
            "api_key" in normalized_path
            or "api_keys" in normalized_path
            or bool(path_segments & {"password", "secret", "token"})
        ) and value:
            return "[redacted]"
        if isinstance(value, Path):
            return str(value)
        return value

    return redact(config)


def summarize_repeats(values: list[float | int | None]) -> dict[str, float | int | None]:
    """Summarize finite repeated numeric values without significance claims."""
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return {"sample_size": 0, "mean": None, "min": None, "max": None, "standard_deviation": None}
    return {
        "sample_size": len(finite),
        "mean": statistics.fmean(finite),
        "min": min(finite),
        "max": max(finite),
        "standard_deviation": statistics.pstdev(finite),
    }


def write_reports(report: dict[str, Any], destination: Path) -> tuple[Path, Path]:
    """Write evaluation_report.json and a concise human-readable Markdown view."""
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "evaluation_report.json"
    markdown_path = destination / "evaluation_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Clip Finder Evaluation",
        "",
        f"Created: {report.get('created_at', 'unknown')}",
        f"IoU threshold: {report.get('iou_threshold', 'unknown')}",
        f"Labeled videos: {report.get('labeled_video_count', 0)}; labeled moments: {report.get('labeled_moment_count', 0)}",
        "",
        "## Aggregate Comparison",
        "",
        "| Variant | N | Hit rate (micro) | Precision@N (micro) | Mean IoU (micro) | Average rank (micro) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, variant in report.get("variants", {}).items():
        for top_n, aggregate in variant.get("aggregate", {}).items():
            micro = aggregate.get("micro", {})
            lines.append(
                f"| {name} | {top_n} | {_format_metric(micro.get('hit_rate'))} | "
                f"{_format_metric(micro.get('precision_at_n'))} | {_format_metric(micro.get('mean_iou'))} | "
                f"{_format_metric(micro.get('average_rank'))} |"
            )
    lines.extend(["", "## Paired Differences", ""])
    for difference in report.get("paired_differences", []):
        lines.append(
            f"- {difference['variant']} vs {difference['baseline']}, N={difference['top_n']}: "
            f"{difference['sample_size']} paired labeled videos; no statistical significance claim."
        )
    for note in report.get("notes", []):
        lines.append(f"- Note: {note}")
    lines.extend(["", "## Warnings", ""])
    warnings = report.get("warnings", [])
    if warnings:
        for warning in warnings:
            lines.append(
                f"- {warning.get('variant', 'unknown')} / {warning.get('video_id', 'unknown')} "
                f"({warning.get('provider', 'unknown')}): {warning.get('message', '')}"
            )
    else:
        lines.append("- None")
    lines.extend(["", "## Trend Impact", ""])
    for variant, videos in report.get("trend_impact", {}).items():
        lines.append(f"### {variant}")
        for item in videos:
            impact = item["impact"]
            lines.append(
                f"- {item['video_id']} N={item['top_n']}: {impact['changed_rank_count']} clips changed rank; "
                f"{impact['labeled_moments_moved_up']} labeled moments up, "
                f"{impact['labeled_moments_moved_down']} down, "
                f"{len(impact['unlabeled_clips_entering_top_n'])} unlabeled entries, "
                f"{len(impact['labeled_clips_falling_out_of_top_n'])} labeled exits."
            )
            for clip in impact.get("labeled_promotions", []):
                lines.append(f"  - Promoted: {clip['title']} ({clip['from_rank']} -> {clip['rank']}); terms: {', '.join(clip['terms']) or 'none'}")
    lines.extend(["", "## Configuration Snapshot", ""])
    for name, variant in report.get("variants", {}).items():
        lines.append(f"### {name}")
        lines.append("```json")
        lines.append(json.dumps(variant.get("config", {}), indent=2, ensure_ascii=False, default=str))
        lines.append("```")
    return "\n".join(lines) + "\n"


def flatten_config_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """Return a sorted dotted snapshot for compact console planning output."""
    return dict(sorted(flatten_mapping(redact_config(config)).items()))


def _format_metric(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("mean")
    return "n/a" if value is None else f"{float(value):.3f}"