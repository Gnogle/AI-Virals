"""LLM judgments of how strongly each extracted term describes a clip."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Event
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from clipfinder.llm.base import LLMProvider, _decode_json, complete_with_backoff
from clipfinder.progress import AnalysisCancelled, check_cancelled, report_progress, ProgressCallback

LOGGER = logging.getLogger(__name__)


class TermRelevance(BaseModel):
    """Relevance rating for one known extracted term."""

    model_config = ConfigDict(extra="forbid")

    term: str
    trend_relevance: float = Field(ge=0, le=100)


class CandidateRelevance(BaseModel):
    """Relevance results and one concise evidence note for a candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    terms: list[TermRelevance]
    trend_reason: str = Field(max_length=300)

    @field_validator("trend_reason")
    @classmethod
    def normalize_reason_line(cls, value: str) -> str:
        return " ".join(value.splitlines()).strip()


class RelevanceResponse(BaseModel):
    """Strict response wrapper; score and boost fields are not allowed."""

    model_config = ConfigDict(extra="forbid")

    candidates: list[CandidateRelevance]


def judge_relevance(
    provider: LLMProvider,
    candidates: list[Any],
    terms_by_candidate: dict[str, list[dict[str, Any]]],
    signals: list[dict[str, Any]],
    context: str,
    cache_dir: Path,
    batch_size: int = 4,
    excerpt_chars: int = 800,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> dict[str, dict[str, Any]]:
    """Judge aboutness in small cached batches; never ask the model to score clips."""
    if not 3 <= batch_size <= 5:
        raise ValueError("Trend relevance batch size must be between 3 and 5")
    cache_dir.mkdir(parents=True, exist_ok=True)
    signal_by_key = {_normalize(str(signal.get("term", ""))): signal for signal in signals}
    eligible = [candidate for candidate in candidates if terms_by_candidate.get(_candidate_id(candidate))]
    results: dict[str, dict[str, Any]] = {}
    system_prompt = (
        "Judge how much each clip is genuinely ABOUT each supplied term, using only the transcript excerpt. "
        "A passing mention or generic buzzword scores low. A strong clip without trending terms is fine and "
        "needs no boost. Return one short trend_reason at candidate level, outside the terms list, and "
        "relevance from 0 to 100 for each term. Each term object must contain only term and trend_relevance. "
        "Do not decide whether a term is present; code performs that check. Do not output any clip score, "
        "ranking, or boost. Return strict JSON only."
    )
    batches = [eligible[offset:offset + batch_size] for offset in range(0, len(eligible), batch_size)]
    for batch_index, batch in enumerate(batches):
        check_cancelled(cancel_event)
        input_candidates = []
        for candidate in batch:
            identifier = _candidate_id(candidate)
            supplied_terms = terms_by_candidate[identifier]
            input_candidates.append({
                "candidate_id": identifier,
                "transcript_excerpt": str(candidate.transcript_excerpt)[:excerpt_chars],
                "terms": [
                    {
                        "term": term["term"],
                        "surface_forms": term.get("surface_forms", []),
                        "signal_value_0_100": signal_by_key.get(_normalize(str(term["term"])), {}).get("value_0_100"),
                    }
                    for term in supplied_terms
                ],
            })
        user_prompt = json.dumps({
            "analysis_context": context or "No additional context provided.",
            "candidates": input_candidates,
            "output_schema": {
                "candidates": [{
                    "candidate_id": "candidate id",
                    "terms": [{"term": "provided term", "trend_relevance": 0}],
                    "trend_reason": "one concise line",
                }],
            },
        }, ensure_ascii=False, separators=(",", ":"))
        cache_path = _cache_path(cache_dir, batch_index, provider, system_prompt, user_prompt)
        try:
            if cache_path.is_file():
                raw = cache_path.read_text(encoding="utf-8")
                parsed = _parse_response(provider, raw, system_prompt, cancel_event)
            else:
                raw = complete_with_backoff(provider, system_prompt, user_prompt, cancel_event=cancel_event)
                parsed = _parse_response(provider, raw, system_prompt, cancel_event)
                cache_path.write_text(parsed.model_dump_json(), encoding="utf-8")
        except AnalysisCancelled:
            raise
        except Exception as error:
            LOGGER.warning("Trend relevance batch %d failed: %s", batch_index + 1, error)
            raise
        expected = {_candidate_id(candidate) for candidate in batch}
        for judgment in parsed.candidates:
            if judgment.candidate_id in expected:
                results[judgment.candidate_id] = judgment.model_dump(mode="json")
        report_progress(
            on_progress,
            "trends",
            60 + int(35 * (batch_index + 1) / max(len(batches), 1)),
            f"Judged trend relevance batch {batch_index + 1} of {len(batches)}",
        )
    return results


def _parse_response(
    provider: LLMProvider,
    raw: str,
    system_prompt: str,
    cancel_event: Event | None,
) -> RelevanceResponse:
    """Validate relevance JSON and use the existing one-shot repair pattern."""
    try:
        return RelevanceResponse.model_validate(_normalize_candidate_reasons(_decode_json(raw)))
    except (ValueError, ValidationError) as initial_error:
        check_cancelled(cancel_event)
        repair_prompt = (
            "Repair this as JSON matching exactly "
            '{"candidates":[{"candidate_id":"id","terms":[{"term":"provided term",'
            '"trend_relevance":0}],"trend_reason":"one concise line"}]}. '
            "Do not add scores or boosts. Return JSON only.\n\nResponse:\n" + raw
        )
        try:
            repaired = provider.complete(system_prompt, repair_prompt)
            check_cancelled(cancel_event)
            return RelevanceResponse.model_validate(_normalize_candidate_reasons(_decode_json(repaired)))
        except (ValueError, ValidationError) as repair_error:
            raise ValueError(f"LLM returned invalid trend relevance JSON after repair: {repair_error}") from initial_error


def _normalize_candidate_reasons(payload: Any) -> Any:
    """Promote legacy per-term reason notes to the candidate-level reason field."""
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        return payload
    normalized = dict(payload)
    normalized_candidates = []
    for candidate in payload["candidates"]:
        if not isinstance(candidate, dict):
            normalized_candidates.append(candidate)
            continue
        normalized_candidate = dict(candidate)
        terms = candidate.get("terms")
        if not isinstance(terms, list):
            normalized_candidates.append(normalized_candidate)
            continue
        normalized_terms = []
        term_reasons = []
        for term in terms:
            if not isinstance(term, dict):
                normalized_terms.append(term)
                continue
            normalized_term = dict(term)
            reason = normalized_term.pop("trend_reason", None)
            if isinstance(reason, str) and reason.strip():
                term_name = str(normalized_term.get("term", "Term")).strip() or "Term"
                term_reasons.append(f"{term_name}: {' '.join(reason.split())}")
            normalized_terms.append(normalized_term)
        normalized_candidate["terms"] = normalized_terms
        current_reason = normalized_candidate.get("trend_reason")
        if not isinstance(current_reason, str) or not current_reason.strip():
            if term_reasons:
                normalized_candidate["trend_reason"] = "; ".join(term_reasons)[:300]
        normalized_candidates.append(normalized_candidate)
    normalized["candidates"] = normalized_candidates
    return normalized


def _candidate_id(candidate: Any) -> str:
    from clipfinder.trends.extraction import candidate_id

    return candidate_id(candidate)


def _normalize(value: str) -> str:
    from clipfinder.trends.terms import normalize_term

    return normalize_term(value)


def _cache_path(
    cache_dir: Path,
    batch_index: int,
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
) -> Path:
    """Build a relevance cache key from prompts and model provider settings."""
    settings = {
        key: getattr(provider, key, None)
        for key in ("model", "base_url", "max_tokens", "reasoning_effort")
    }
    payload = {
        "version": 1,
        "provider": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "settings": settings,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"trend-relevance-{batch_index:04d}-{signature}.json"