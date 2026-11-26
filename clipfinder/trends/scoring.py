"""Pure trend qualification, score adjustment, and stable reranking functions."""

from __future__ import annotations

from typing import Any

from clipfinder.models import Clip, ClipTrendTerm, Segment
from clipfinder.scoring import apply_score_boosts


def apply_trend_scores(
    clips: list[Clip],
    transcript_segments: list[Segment],
    trend_data: dict[str, Any] | None,
    settings: dict[str, Any],
) -> list[Clip]:
    """Apply one capped relevance-weighted boost per clip and stable-sort results."""
    baseline = [clip.model_copy(update={
        "base_score": clip.score,
        "score": clip.score,
        "trend_score": None,
        "trend_boost": None,
        "trend_reason": None,
        "trend_terms": [],
    }) for clip in clips]
    if not settings.get("enabled") or not trend_data or trend_data.get("error"):
        return baseline

    candidate_by_clip = _candidate_matches(baseline, trend_data.get("candidates", []))
    relevance_by_id = {
        str(item.get("candidate_id", "")): item
        for item in trend_data.get("relevance", [])
        if isinstance(item, dict)
    }
    terms = [item for item in trend_data.get("terms", []) if isinstance(item, dict)]
    signals_by_key = {
        _normalize(str(item.get("term", ""))): item
        for item in trend_data.get("signals", [])
        if isinstance(item, dict)
    }
    from clipfinder.trends.terms import BUILTIN_STOPLIST

    stoplist = {
        _normalize(str(term))
        for term in (*BUILTIN_STOPLIST, *settings.get("term_stoplist", []))
    }
    min_relevance = float(settings.get("min_trend_relevance", 40))
    weight = max(0.0, float(settings.get("trend_weight", 0.15)))
    max_boost = max(0.0, float(settings.get("trend_max_boost", 10)))
    minimum_base = float(settings.get("min_transcript_score_for_boost", 50))
    scored: list[Clip] = []
    for clip, candidate_ids in zip(baseline, candidate_by_clip):
        candidate_judgments = [relevance_by_id[item] for item in candidate_ids if item in relevance_by_id]
        judged_terms = {
            _normalize(str(term.get("term", ""))): (float(term.get("trend_relevance", 0)), judgment)
            for judgment in candidate_judgments
            for term in judgment.get("terms", [])
            if isinstance(term, dict)
        }
        details: list[ClipTrendTerm] = []
        qualified: list[tuple[float, float, str, dict[str, Any], str]] = []
        for term in terms:
            normalized = str(term.get("normalized_term") or _normalize(str(term.get("term", ""))))
            if not any(candidate_id in term.get("clip_ids", []) for candidate_id in candidate_ids):
                continue
            text = str(term.get("term", ""))
            forms = [str(item) for item in term.get("surface_forms", [])]
            relevance, judgment = judged_terms.get(normalized, (0.0, {}))
            signal = signals_by_key.get(normalized, {})
            is_specific = bool(term.get("is_specific", False))
            in_range = term_in_range(text, transcript_segments, clip.start_seconds, clip.end_seconds, forms)
            disqualify_reason = _disqualification(
                in_range, is_specific, relevance, min_relevance, signal, normalized in stoplist,
            )
            qualified_flag = disqualify_reason is None
            details.append(ClipTrendTerm(
                term=text,
                surface_forms=forms,
                provider=signal.get("provider"),
                geo=signal.get("geo"),
                language=signal.get("language", settings.get("language")),
                timeframe=signal.get("timeframe"),
                signal_value=signal.get("value_0_100"),
                raw=signal.get("raw") or {},
                relevance=relevance,
                is_specific=is_specific,
                qualified=qualified_flag,
                disqualify_reason=disqualify_reason,
            ))
            if qualified_flag:
                contribution = float(signal["value_0_100"]) * relevance / 100.0
                reason = str(judgment.get("trend_reason", "")).strip()
                qualified.append((contribution, relevance, normalized, text, signal, reason))

        if not qualified:
            scored.append(clip.model_copy(update={
                "trend_score": 0.0,
                "trend_boost": 0.0,
                "trend_reason": "No trend term qualified for this clip.",
                "trend_terms": details,
                "boost_capped": False,
            }))
            continue
        contribution, relevance, normalized, winning_term, signal, reason = sorted(
            qualified, key=lambda item: (-item[0], -item[1], item[2])
        )[0]
        if clip.base_score < minimum_base:
            boost = 0.0
            boost_capped = False
            final_score = min(100.0, max(0.0, clip.base_score))
            explanation = (
                f"Trend boost blocked: base score {clip.base_score:.2f} is below "
                f"the minimum {minimum_base:.2f}."
            )
        else:
            signals_settings = settings.get("signals") or {}
            boosts, boost_capped = apply_score_boosts(
                clip.base_score,
                [{
                    "source": "trend",
                    "raw_boost": weight * contribution,
                    "cap": max_boost,
                    "min_base_score": minimum_base,
                }],
                max_total_boost=signals_settings.get("max_total_boost"),
            )
            boost = boosts["trend"]
            final_score = min(100.0, max(0.0, clip.base_score + boost))
            explanation = f"Winning term '{winning_term}' contributed {contribution:.2f}."
            if reason:
                explanation = f"{explanation} {reason}"
            if boost_capped:
                explanation = f"{explanation} Shared cap applied (boost_capped=true)."
        scored.append(clip.model_copy(update={
            "score": final_score,
            "trend_score": contribution,
            "trend_boost": boost,
            "trend_reason": explanation,
            "trend_terms": details,
            "boost_capped": boost_capped,
        }))
    return sorted(scored, key=lambda clip: -clip.score)


def term_in_range(
    term: str,
    transcript_segments: list[Segment],
    start: float,
    end: float,
    surface_forms: list[str] | None = None,
) -> bool:
    """Normalize term and aliases before checking transcript segments in range."""
    from clipfinder.trends.terms import term_in_range as check_term_in_range

    return check_term_in_range(term, transcript_segments, start, end, surface_forms or [])


def _disqualification(
    in_range: bool,
    is_specific: bool,
    relevance: float,
    minimum_relevance: float,
    signal: dict[str, Any],
    stoplisted: bool,
) -> str | None:
    if not in_range:
        return "term_not_in_clip_transcript_range"
    if not is_specific:
        return "term_not_specific"
    if relevance < minimum_relevance:
        return "relevance_below_minimum"
    if not signal or not signal.get("ok"):
        return "trend_signal_unavailable"
    if stoplisted:
        return "term_in_stoplist"
    return None


def _candidate_matches(clips: list[Clip], candidates: list[dict[str, Any]]) -> list[list[str]]:
    """Associate each final snapped clip with its strongest overlapping candidate."""
    matches: list[list[str]] = []
    for clip in clips:
        best_id = None
        best_overlap = 0.0
        for candidate in candidates:
            start = float(candidate.get("start_seconds", 0))
            end = float(candidate.get("end_seconds", 0))
            intersection = max(0.0, min(clip.end_seconds, end) - max(clip.start_seconds, start))
            shorter = min(clip.end_seconds - clip.start_seconds, end - start)
            overlap = intersection / shorter if shorter > 0 else 0.0
            if overlap > best_overlap:
                best_id = str(candidate.get("candidate_id", ""))
                best_overlap = overlap
        matches.append([best_id] if best_id and best_overlap >= 0.5 else [])
    return matches


def _normalize(value: str) -> str:
    from clipfinder.trends.terms import normalize_term

    return normalize_term(value)