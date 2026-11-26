"""Low-context batched extraction of specific trend-search phrases."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Event
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from clipfinder.llm.base import ContextLengthError, LLMProvider, _decode_json, complete_with_backoff
from clipfinder.progress import AnalysisCancelled, check_cancelled

LOGGER = logging.getLogger(__name__)


class ExtractedTerm(BaseModel):
    """A short search phrase suggested for one candidate clip."""

    term: str = Field(min_length=1, max_length=120)
    kind: str = Field(min_length=1, max_length=40)
    is_specific: bool


class CandidateTerms(BaseModel):
    """Terms associated with one stable candidate identifier."""

    candidate_id: str
    terms: list[ExtractedTerm] = Field(min_length=2, max_length=6)


class ExtractionResponse(BaseModel):
    """Validated wrapper returned by the term-extraction model."""

    candidates: list[CandidateTerms]


def extract_candidate_terms(
    provider: LLMProvider,
    candidates: list[Any],
    context: str,
    cache_dir: Path,
    batch_size: int = 4,
    excerpt_chars: int = 800,
    cancel_event: Event | None = None,
) -> dict[str, list[ExtractedTerm]]:
    """Extract terms in bounded batches and cache each provider/prompt response."""
    if not 3 <= batch_size <= 5:
        raise ValueError("Trend extraction batch size must be between 3 and 5")
    if excerpt_chars < 1:
        raise ValueError("Trend extraction excerpt length must be positive")
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[ExtractedTerm]] = {}
    system_prompt = (
        "Identify concrete entities and topics that people could search for in current trends. "
        "Return strict JSON only. Suggest 2-6 short, specific phrases per candidate when supported. "
        "Do not invent terms; use people, products, games, events, topics, or memes."
    )
    for batch_index, offset in enumerate(range(0, len(candidates), batch_size)):
        check_cancelled(cancel_event)
        batch = candidates[offset:offset + batch_size]
        prompt_data = {
            "analysis_context": context or "No additional context provided.",
            "candidates": [
                {
                    "candidate_id": candidate_id(candidate),
                    "transcript_excerpt": str(candidate.transcript_excerpt)[:excerpt_chars],
                }
                for candidate in batch
            ],
            "output_schema": {
                "candidates": [{
                    "candidate_id": "candidate id",
                    "terms": [
                        {"term": "specific phrase one", "kind": "entity type", "is_specific": True},
                        {"term": "specific phrase two", "kind": "entity type", "is_specific": True},
                    ],
                }],
            },
        }
        user_prompt = json.dumps(prompt_data, ensure_ascii=False, separators=(",", ":"))
        cache_path = _batch_cache_path(cache_dir, batch_index, provider, system_prompt, user_prompt)
        raw_response = cache_path.read_text(encoding="utf-8") if cache_path.is_file() else None
        if raw_response is None:
            try:
                raw_response = complete_with_backoff(provider, system_prompt, user_prompt, cancel_event=cancel_event)
                response = parse_extraction_response(provider, raw_response, system_prompt, cancel_event)
                cache_path.write_text(response.model_dump_json(), encoding="utf-8")
            except AnalysisCancelled:
                raise
            except ContextLengthError:
                raise
            except Exception as error:
                check_cancelled(cancel_event)
                LOGGER.warning("Trend-term extraction batch %d failed: %s", batch_index + 1, error)
                continue
        else:
            try:
                response = parse_extraction_response(provider, raw_response, system_prompt, cancel_event)
                cache_path.write_text(response.model_dump_json(), encoding="utf-8")
            except AnalysisCancelled:
                raise
            except ContextLengthError:
                raise
            except Exception as error:
                check_cancelled(cancel_event)
                LOGGER.warning("Cached trend-term extraction batch %d is invalid: %s", batch_index + 1, error)
                continue
        expected = {candidate_id(candidate) for candidate in batch}
        for candidate_terms in response.candidates:
            if candidate_terms.candidate_id in expected:
                result[candidate_terms.candidate_id] = candidate_terms.terms
    return result


def parse_extraction_response(
    provider: LLMProvider,
    raw_response: str,
    system_prompt: str,
    cancel_event: Event | None = None,
) -> ExtractionResponse:
    """Validate extraction JSON and issue one repair completion when malformed."""
    try:
        return ExtractionResponse.model_validate(_decode_json(raw_response))
    except (ValueError, ValidationError, json.JSONDecodeError) as initial_error:
        check_cancelled(cancel_event)
        repair_prompt = (
            "Repair this response into strict JSON matching "
            '{"candidates":[{"candidate_id":"id","terms":[{"term":"phrase",'
            '"kind":"topic","is_specific":true}]}]}. Return JSON only. Preserve valid facts.\n\n'
            f"Response:\n{raw_response}"
        )
        try:
            repaired = provider.complete(system_prompt, repair_prompt)
            check_cancelled(cancel_event)
            return ExtractionResponse.model_validate(_decode_json(repaired))
        except (ValueError, ValidationError, json.JSONDecodeError) as repair_error:
            raise ValueError(f"LLM returned invalid trend-term JSON after repair: {repair_error}") from initial_error


def candidate_id(candidate: Any) -> str:
    """Return a stable candidate identifier from timestamps and transcript content."""
    values = {
        "start_seconds": float(candidate.start_seconds),
        "end_seconds": float(candidate.end_seconds),
        "title": str(candidate.title),
        "transcript_excerpt": str(candidate.transcript_excerpt),
    }
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _cacheable_provider_value(provider: LLMProvider, attribute: str) -> str | int | float | bool | None:
    value = getattr(provider, attribute, None)
    return value if isinstance(value, (str, int, float, bool)) or value is None else None


def _batch_cache_path(
    cache_dir: Path,
    batch_index: int,
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
) -> Path:
    """Build a cache signature using the same prompt/provider inputs as map caching."""
    payload = {
        "cache_version": 1,
        "provider": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "model": _cacheable_provider_value(provider, "model"),
        "base_url": _cacheable_provider_value(provider, "base_url"),
        "max_tokens": _cacheable_provider_value(provider, "max_tokens"),
        "reasoning_effort": _cacheable_provider_value(provider, "reasoning_effort"),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"trend-batch-{batch_index:04d}-{signature}.json"