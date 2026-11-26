"""Pure interval matching, ranking metrics, and trend-impact comparisons."""

from __future__ import annotations

from statistics import fmean
from typing import Any, Sequence


def interval_iou(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return temporal intersection-over-union; zero-length spans never match."""
    first_start, first_end = first
    second_start, second_end = second
    first_length = max(0.0, first_end - first_start)
    second_length = max(0.0, second_end - second_start)
    if first_length == 0 or second_length == 0:
        return 0.0
    intersection = max(0.0, min(first_end, second_end) - max(first_start, second_start))
    union = first_length + second_length - intersection
    return intersection / union if union else 0.0


def greedy_match(
    predictions: Sequence[Any], labels: Sequence[Any], threshold: float
) -> list[tuple[int, int, float]]:
    """Greedily match highest-IoU pairs, breaking ties by stable input order."""
    pairs = []
    for prediction_index, prediction in enumerate(predictions):
        for label_index, label in enumerate(labels):
            score = interval_iou(_interval(prediction), _interval(label))
            if score >= threshold:
                pairs.append((score, prediction_index, label_index))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predictions: set[int] = set()
    used_labels: set[int] = set()
    matches = []
    for score, prediction_index, label_index in pairs:
        if prediction_index in used_predictions or label_index in used_labels:
            continue
        used_predictions.add(prediction_index)
        used_labels.add(label_index)
        matches.append((prediction_index, label_index, score))
    return matches


def metrics_at_n(
    predictions: Sequence[Any], labels: Sequence[Any], top_n: int, threshold: float
) -> dict[str, Any]:
    """Score one ranked prediction list at N with one-to-one label matching."""
    selected = list(predictions[:max(0, top_n)])
    matches = greedy_match(selected, labels, threshold)
    matched = len(matches)
    label_count = len(labels)
    predicted_count = len(selected)
    iou_sum = sum(item[2] for item in matches)
    rank_sum = sum(item[0] + 1 for item in matches)
    misses = label_count - matched
    return {
        "top_n": top_n,
        "predicted_count": predicted_count,
        "label_count": label_count,
        "matched_count": matched,
        "hit_count": matched,
        "miss_count": misses,
        "hit_rate": matched / label_count if label_count else None,
        "miss_rate": misses / label_count if label_count else None,
        "precision_at_n": matched / predicted_count if predicted_count else None,
        "mean_iou": iou_sum / matched if matched else None,
        "average_rank": rank_sum / matched if matched else None,
        "iou_sum": iou_sum,
        "rank_sum": rank_sum,
        "matches": [
            {"prediction_index": pred, "label_index": label, "iou": score, "rank": pred + 1}
            for pred, label, score in matches
        ],
    }


def aggregate_metrics(per_video: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return micro totals and macro means over defined per-video values."""
    if not per_video:
        return {"videos": 0, "labeled_moments": 0, "micro": {}, "macro": {}}
    label_count = sum(item["label_count"] for item in per_video)
    matched = sum(item["matched_count"] for item in per_video)
    predicted = sum(item["predicted_count"] for item in per_video)
    misses = sum(item["miss_count"] for item in per_video)
    iou_sum = sum(item["iou_sum"] for item in per_video)
    rank_sum = sum(item["rank_sum"] for item in per_video)
    metric_names = ("hit_rate", "miss_rate", "precision_at_n", "mean_iou", "average_rank")
    macro = {
        name: fmean([item[name] for item in per_video if item[name] is not None])
        if any(item[name] is not None for item in per_video) else None
        for name in metric_names
    }
    return {
        "videos": len(per_video),
        "videos_with_labels": sum(item["label_count"] > 0 for item in per_video),
        "labeled_moments": label_count,
        "micro": {
            "hit_rate": matched / label_count if label_count else None,
            "miss_rate": misses / label_count if label_count else None,
            "precision_at_n": matched / predicted if predicted else None,
            "mean_iou": iou_sum / matched if matched else None,
            "average_rank": rank_sum / matched if matched else None,
        },
        "macro": macro,
    }


def trend_impact(
    before: Sequence[Any],
    after: Sequence[Any],
    labels: Sequence[Any],
    top_n: int,
    threshold: float,
) -> dict[str, Any]:
    """Describe rank shifts, label movement, and top-N entry/exit details."""
    before_list, after_list = list(before), list(after)
    before_ranks = {_clip_id(item, index): index + 1 for index, item in enumerate(before_list)}
    after_ranks = {_clip_id(item, index): index + 1 for index, item in enumerate(after_list)}
    shared_ids = before_ranks.keys() & after_ranks.keys()
    changed = [
        {"clip_id": clip_id, "from_rank": before_ranks[clip_id], "to_rank": after_ranks[clip_id],
         "title": _get(item_by_id(after_list, clip_id), "title", ""),
         "terms": _clip_terms(item_by_id(after_list, clip_id))}
        for clip_id in sorted(shared_ids) if before_ranks[clip_id] != after_ranks[clip_id]
    ]
    before_matches = {label: (pred, score) for pred, label, score in greedy_match(before_list, labels, threshold)}
    after_matches = {label: (pred, score) for pred, label, score in greedy_match(after_list, labels, threshold)}
    movement = {"up": [], "down": [], "unchanged": []}
    for label_index in range(len(labels)):
        before_rank = before_matches.get(label_index, (None, 0))[0]
        after_rank = after_matches.get(label_index, (None, 0))[0]
        before_rank = before_rank + 1 if before_rank is not None else None
        after_rank = after_rank + 1 if after_rank is not None else None
        category = "up" if before_rank is None and after_rank is not None or (
            before_rank is not None and after_rank is not None and after_rank < before_rank
        ) else "down" if after_rank is None and before_rank is not None or (
            before_rank is not None and after_rank is not None and after_rank > before_rank
        ) else "unchanged"
        movement[category].append({
            "label_index": label_index,
            "from_rank": before_rank,
            "to_rank": after_rank,
        })
    label_ids = {
        _clip_id(before_list[pred], pred) for pred, _label, _score in greedy_match(before_list, labels, threshold)
    } | {
        _clip_id(after_list[pred], pred) for pred, _label, _score in greedy_match(after_list, labels, threshold)
    }
    before_top = {_clip_id(item, index) for index, item in enumerate(before_list[:top_n])}
    after_top = {_clip_id(item, index) for index, item in enumerate(after_list[:top_n])}
    by_id = {_clip_id(item, index): item for index, item in enumerate([*before_list, *after_list])}
    entered = sorted(after_top - before_top - label_ids)
    fell_out = sorted((before_top - after_top) & label_ids)
    return {
        "changed_rank_count": len(changed),
        "changed_clips": changed,
        "labeled_moments_moved_up": len(movement["up"]),
        "labeled_moments_moved_down": len(movement["down"]),
        "labeled_moments_unchanged": len(movement["unchanged"]),
        "label_rank_movements": movement,
        "unlabeled_clips_entering_top_n": [
            _clip_detail(by_id[clip_id], clip_id, after_ranks.get(clip_id)) for clip_id in entered
        ],
        "labeled_clips_falling_out_of_top_n": [
            _clip_detail(by_id[clip_id], clip_id, before_ranks.get(clip_id)) for clip_id in fell_out
        ],
        "labeled_promotions": [
            {**_clip_detail(after_list[after_matches[label][0]], _clip_id(after_list[after_matches[label][0]], after_matches[label][0]), after_matches[label][0] + 1),
             "label_index": label,
             "from_rank": before_matches.get(label, (None, 0))[0] + 1 if label in before_matches else None}
            for label in movement_labels(movement, "up") if label in after_matches
        ],
    }


def _interval(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        return float(value.get("start_seconds", value.get("start", 0))), float(value.get("end_seconds", value.get("end", 0)))
    if hasattr(value, "start_seconds"):
        return float(value.start_seconds), float(value.end_seconds)
    return float(value[0]), float(value[1])


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _clip_id(value: Any, index: int) -> str:
    return str(_get(value, "id", f"clip-{index}"))


def _clip_terms(value: Any) -> list[str]:
    terms = _get(value, "trend_terms", []) or []
    return [str(_get(term, "term", term)) for term in terms]


def _clip_detail(value: Any, clip_id: str, rank: int | None) -> dict[str, Any]:
    return {"clip_id": clip_id, "title": _get(value, "title", ""), "rank": rank, "terms": _clip_terms(value)}


def item_by_id(items: Sequence[Any], clip_id: str) -> Any:
    return next((item for index, item in enumerate(items) if _clip_id(item, index) == clip_id), {})


def movement_labels(movement: dict[str, list[dict[str, Any]]], category: str) -> list[int]:
    return [item["label_index"] for item in movement[category]]