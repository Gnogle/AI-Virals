"""Cached LLM selection of a content-specific Google Trends anchor."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Event
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from clipfinder.llm.base import LLMProvider, _decode_json, complete_with_backoff
from clipfinder.progress import AnalysisCancelled, check_cancelled
from clipfinder.trends.terms import normalize_term

LOGGER = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "Choose one concise Google Trends anchor phrase for a video topic. "
    "Return strict JSON only. Base the phrase only on the supplied context and extracted topics. "
    "Prefer a recognizable umbrella topic central to several extracted terms, not a generic word. "
    "The anchor must not exactly duplicate any extracted topic phrase. "
    "Do not claim to know its search volume; a human-selected fallback is used if this fails."
)


class GoogleAnchorResponse(BaseModel):
    """Validated anchor suggestion returned by the configured LLM."""

    anchor_term: str = Field(min_length=2, max_length=120)


def select_google_anchor(
    provider: LLMProvider,
    topics: list[dict[str, Any]],
    context: str,
    cache_dir: Path,
    fallback: str,
    cancel_event: Event | None = None,
) -> tuple[str, bool]:
    """Select one content-specific anchor, returning (term, cache_hit)."""
    check_cancelled(cancel_event)
    normalized_topics = [
        {
            "term": str(topic.get("term", ""))[:120],
            "kind": str(topic.get("kind", "topic"))[:40],
            "clip_count": len(topic.get("clip_ids", [])),
        }
        for topic in topics
        if str(topic.get("term", "")).strip()
    ][:40]
    if not normalized_topics:
        return fallback, False
    provider_identity = {
        "type": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "model": getattr(provider, "model", None),
        "base_url": getattr(provider, "base_url", None),
        "max_tokens": getattr(provider, "max_tokens", None),
        "reasoning_effort": getattr(provider, "reasoning_effort", None),
    }
    cache_payload = {
        "version": 1,
        "provider": provider_identity,
        "context": context,
        "topics": normalized_topics,
    }
    cache_key = hashlib.sha256(
        json.dumps(cache_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]
    cache_path = cache_dir / f"google-anchor-{cache_key}.json"
    if cache_path.is_file():
        try:
            cached = GoogleAnchorResponse.model_validate_json(cache_path.read_text(encoding="utf-8"))
            return _validate_anchor(cached.anchor_term, normalized_topics), True
        except (OSError, ValueError, ValidationError) as error:
            LOGGER.warning("Ignoring invalid Google anchor cache %s: %s", cache_path, error)

    user_prompt = json.dumps({
        "analysis_context": context or "No additional context provided.",
        "extracted_topics": normalized_topics,
        "output_schema": {"anchor_term": "one concise, content-specific umbrella search phrase"},
    }, ensure_ascii=False, separators=(",", ":"))
    raw_response = complete_with_backoff(
        provider, _SYSTEM_PROMPT, user_prompt, cancel_event=cancel_event,
    )
    check_cancelled(cancel_event)
    try:
        response = GoogleAnchorResponse.model_validate(_decode_json(raw_response))
    except (ValueError, ValidationError) as initial_error:
        check_cancelled(cancel_event)
        repair_prompt = (
            'Repair the response into strict JSON matching {"anchor_term":"short topic phrase"}. '
            "Return JSON only and preserve the best supported phrase.\n\nResponse:\n" + raw_response
        )
        repaired = complete_with_backoff(
            provider, _SYSTEM_PROMPT, repair_prompt, cancel_event=cancel_event,
        )
        check_cancelled(cancel_event)
        try:
            response = GoogleAnchorResponse.model_validate(_decode_json(repaired))
        except (ValueError, ValidationError) as repair_error:
            raise ValueError(f"LLM returned an invalid Google anchor after repair: {repair_error}") from initial_error

    anchor_term = _validate_anchor(response.anchor_term, normalized_topics)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.model_dump_json(), encoding="utf-8")
    return anchor_term, False


def _validate_anchor(anchor_term: str, topics: list[dict[str, Any]]) -> str:
    """Require a nonblank umbrella phrase distinct from the lookup terms."""
    anchor_term = anchor_term.strip()
    if not anchor_term:
        raise ValueError("LLM returned a blank Google Trends anchor.")
    topic_keys = {normalize_term(str(topic["term"])) for topic in topics}
    if normalize_term(anchor_term) in topic_keys:
        raise ValueError("LLM selected an anchor identical to an extracted trend term.")
    return anchor_term
