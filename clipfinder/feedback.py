"""Raw feedback label mapping and derived feedback views.

The mapping is intentionally applied when events are read, never when they are
written, so historical raw events remain stable if the mapping changes.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EVENT_TYPES = (
    "rate_good", "rate_bad", "rate_clear", "kept", "exported", "deleted", "retimed", "manual_added",
)

# Event type -> documented label meaning. Explicit rating precedence is handled
# below; retimed is a bounds correction, not a positive or negative judgment.
LABEL_MAPPING = {
    "rate_good": "strong_positive",
    "rate_bad": "strong_negative",
    "rate_clear": "clear_explicit_rating",
    "kept": "strong_positive",
    "exported": "weak_positive",
    "deleted": "weak_negative",
    "retimed": "correction",
    "manual_added": "strong_positive",
}


def latest_explicit_rating(events: Iterable[Mapping[str, Any]]) -> str | None:
    """Return the latest explicit rating state for one clip, if any."""
    ordered = sorted(events, key=lambda event: (str(event.get("created_at", "")), int(event.get("id", 0))))
    state = None
    for event in ordered:
        event_type = event.get("event_type")
        if event_type == "rate_good":
            state = "good"
        elif event_type == "rate_bad":
            state = "bad"
        elif event_type == "rate_clear":
            state = None
    return state


def derive_label(events: Iterable[Mapping[str, Any]]) -> str | None:
    """Apply current explicit-rating precedence and event-label mapping."""
    items = list(events)
    rating = latest_explicit_rating(items)
    if rating == "good":
        return LABEL_MAPPING["rate_good"]
    if rating == "bad":
        return LABEL_MAPPING["rate_bad"]
    present = {str(event.get("event_type")) for event in items}
    for event_type in ("manual_added", "kept", "exported", "deleted", "retimed"):
        if event_type in present:
            if event_type == "manual_added" and not any(
                event.get("event_type") == "manual_added"
                and (event.get("snapshot") or {}).get("count_as_good_moment", True)
                for event in items
            ):
                continue
            return LABEL_MAPPING[event_type]
    return None


def summarize_feedback(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize event counts, positive-label coverage, and rated top-N agreement."""
    counts = Counter(str(event.get("event_type", "unknown")) for event in events)
    by_video_clip: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_video_clip[(str(event.get("video_id", "")), str(event.get("clip_id", "")))].append(event)
    positive_videos = set()
    rating_events = []
    for (video_id, _clip_id), clip_events in by_video_clip.items():
        label = derive_label(clip_events)
        if label in {"strong_positive", "weak_positive"}:
            positive_videos.add(video_id)
        explicit = [
            event for event in clip_events
            if event.get("event_type") in {"rate_good", "rate_bad", "rate_clear"}
        ]
        if explicit:
            latest = max(explicit, key=lambda event: (str(event.get("created_at", "")), int(event.get("id", 0))))
            if latest.get("event_type") in {"rate_good", "rate_bad"}:
                snapshot = latest.get("snapshot") or {}
                rank = snapshot.get("rank")
                if isinstance(rank, (int, float)) and rank > 0:
                    rating_events.append({"rank": int(rank), "good": latest["event_type"] == "rate_good"})
    ranking = {}
    rated_count = len(rating_events)
    for top_n in (3, 5, 10):
        top_rated = [item for item in rating_events if item["rank"] <= top_n]
        ranking[f"top_{top_n}"] = {
            "share_good": sum(item["good"] for item in top_rated) / len(top_rated) if top_rated else None,
            "good": sum(item["good"] for item in top_rated),
            "sample_size": len(top_rated),
        }
    return {
        "event_counts": {event_type: counts.get(event_type, 0) for event_type in EVENT_TYPES},
        "videos_with_positive_label": len(positive_videos),
        "rated_clips": rated_count,
        "ranking_agreement": ranking,
        "small_sample_warning": rated_count < 20,
    }


def export_feedback_labels(
    storage,
    destination: Path,
    *,
    video_ids: set[str] | None = None,
    include_exported: bool = False,
    min_positives: int = 1,
    include_excerpts: bool = False,
) -> dict[str, Any]:
    """Export current derived feedback labels in the existing evaluation schema."""
    events = storage.list_feedback()
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for event in events:
        video_id = str(event["video_id"])
        if video_ids is not None and video_id not in video_ids:
            continue
        grouped[video_id][str(event["clip_id"])].append(event)

    labels, rejected, skipped = [], [], []
    for video_id, clips in sorted(grouped.items()):
        metadata = storage.feedback_video_metadata(video_id) or {}
        source = metadata.get("source_url") or metadata.get("webpage_url")
        if not isinstance(source, str) or not source.strip():
            skipped.append({"video_id": video_id, "reason": "source URL/path is unknown"})
            continue
        moments = []
        context = ""
        for clip_id, clip_events in sorted(clips.items()):
            explicit = [
                event for event in clip_events
                if event.get("event_type") in {"rate_good", "rate_bad", "rate_clear"}
            ]
            latest_rating_event = max(
                explicit, key=lambda event: (str(event.get("created_at", "")), int(event.get("id", 0))),
            ) if explicit else None
            rating_type = latest_rating_event.get("event_type") if latest_rating_event else None
            latest = max(clip_events, key=lambda event: (str(event.get("created_at", "")), int(event.get("id", 0))))
            snapshot = latest.get("snapshot") or {}
            context = str(snapshot.get("analysis_context") or context)
            if rating_type == "rate_bad":
                rejected.append({
                    "video_id": video_id, "clip_id": clip_id, "reason": "explicit_bad_rating",
                    "start": snapshot.get("start_seconds"), "end": snapshot.get("end_seconds"),
                })
                continue

            manual = [
                event for event in clip_events
                if event.get("event_type") == "manual_added"
                and (event.get("snapshot") or {}).get("count_as_good_moment", True)
            ]
            exported = [event for event in clip_events if event.get("event_type") == "exported"]
            positive_event = (
                latest_rating_event if rating_type == "rate_good"
                else (manual[-1] if manual else (exported[-1] if include_exported and exported else None))
            )
            if positive_event is None:
                continue
            positive_snapshot = positive_event.get("snapshot") or {}
            start = positive_snapshot.get("start_seconds")
            end = positive_snapshot.get("end_seconds")
            corrections = [event for event in clip_events if event.get("event_type") == "retimed"]
            if corrections:
                correction = max(corrections, key=lambda event: (str(event.get("created_at", "")), int(event.get("id", 0))))
                start = correction.get("start_after")
                end = correction.get("end_after")
            if start is None or end is None or float(end) <= float(start):
                rejected.append({"video_id": video_id, "clip_id": clip_id, "reason": "invalid_bounds"})
                continue
            moment: dict[str, Any] = {"start": float(start), "end": float(end)}
            if include_excerpts:
                title = positive_snapshot.get("title")
                excerpt = positive_snapshot.get("transcript_excerpt")
                note = " | ".join(str(value) for value in (title, excerpt) if value)
                if note:
                    moment["note"] = note
            moments.append(moment)

        if len(moments) < min_positives:
            skipped.append({
                "video_id": video_id,
                "reason": f"only {len(moments)} positive moment(s); need {min_positives}",
            })
            continue
        labels.append({"id": video_id, "source": source, "context": context, "good_moments": moments})

    if video_ids is not None:
        for video_id in sorted(video_ids - set(grouped)):
            skipped.append({"video_id": video_id, "reason": "no feedback events"})

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"videos": labels}, indent=2, ensure_ascii=False), encoding="utf-8")
    sidecar = destination.with_name(f"{destination.stem}.rejected.json")
    sidecar.write_text(
        json.dumps({"rejected_moments": rejected, "skipped_videos": skipped}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "videos_written": len(labels), "moments_written": sum(len(video["good_moments"]) for video in labels),
        "rejected_moments": len(rejected), "skipped_videos": skipped, "labels_path": str(destination),
        "sidecar_path": str(sidecar),
    }
