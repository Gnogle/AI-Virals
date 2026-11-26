"""Provider-independent LLM contract and candidate response validation."""

from __future__ import annotations

import json
import logging
import time
from threading import Event
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError
from clipfinder.progress import check_cancelled

LOGGER = logging.getLogger(__name__)
_JSON_REPAIR_SYSTEM_PROMPT = (
    "You repair malformed clip data. Return only valid JSON matching the requested schema. "
    "Preserve the supplied clip information and do not add commentary."
)


class LLMProvider(Protocol):
    """Contract for providers that return text completions."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return a model completion as text."""


class ContextLengthError(RuntimeError):
    """The model server rejected a prompt because it exceeded its context window."""


class CandidateClip(BaseModel):
    """Unsnapped clip proposal returned by an LLM."""

    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    score: float = Field(ge=0, le=100)
    title: str = Field(min_length=1)
    hook: str
    reason: str
    transcript_excerpt: str


class CandidateResponse(BaseModel):
    """Strict JSON wrapper for candidate clip proposals."""

    clips: list[CandidateClip]


class RankedCandidate(BaseModel):
    """Reference to a mapped candidate selected by the ranking model."""

    candidate_index: int = Field(ge=1)
    score: float | None = Field(default=None, ge=0, le=100)


class CandidateRanking(BaseModel):
    """Compact ranking response that cannot rewrite candidate metadata."""

    ranked_candidates: list[RankedCandidate]


def parse_candidate_response(
    provider: LLMProvider,
    raw_response: str,
    system_prompt: str,
    cancel_event: Event | None = None,
) -> CandidateResponse:
    """Parse provider JSON and make one repair request if validation fails."""
    try:
        return _candidate_response(_decode_json(raw_response))
    except (ValueError, ValidationError, json.JSONDecodeError) as initial_error:
        check_cancelled(cancel_event)
        current_response = raw_response
        last_error: Exception = initial_error
        for _ in range(2):
            check_cancelled(cancel_event)
            repair_prompt = (
                "Correct the malformed response below. Return exactly one valid JSON object matching this schema: "
                '{"clips":[{"start_seconds":0,"end_seconds":0,"score":0,"title":"",'
                '"hook":"","reason":"","transcript_excerpt":""}]}. '
                "Use double-quoted JSON strings, escape quotes inside strings, include commas between fields, "
                "and do not include markdown or explanation. Preserve valid clip information. "
                "If the response is a list, wrap it in the clips array; if it has candidates or moments, "
                "rename that array to clips. "
                f"Previous validation error: {str(last_error)[:1200]}\n\nMalformed response:\n{current_response}"
            )
            try:
                repaired = provider.complete(_JSON_REPAIR_SYSTEM_PROMPT, repair_prompt)
            except (ValueError, ValidationError, json.JSONDecodeError) as repair_error:
                last_error = repair_error
                continue
            check_cancelled(cancel_event)
            current_response = repaired
            try:
                return _candidate_response(_decode_json(repaired))
            except (ValueError, ValidationError, json.JSONDecodeError) as repair_error:
                last_error = repair_error
        raise ValueError(f"LLM returned invalid clip JSON after repair: {last_error}") from initial_error


def parse_candidate_ranking(
    provider: LLMProvider,
    raw_response: str,
    system_prompt: str,
    candidate_count: int,
    cancel_event: Event | None = None,
) -> CandidateRanking:
    """Parse a compact list of ranked candidate indexes, repairing malformed JSON if needed."""
    try:
        return _candidate_ranking(_decode_json(raw_response), candidate_count)
    except (ValueError, ValidationError, json.JSONDecodeError) as initial_error:
        check_cancelled(cancel_event)
        current_response = raw_response
        last_error: Exception = initial_error
        for _ in range(2):
            check_cancelled(cancel_event)
            repair_prompt = (
                "Repair this response as compact valid JSON with this schema: "
                '{"ranked_candidates":[{"candidate_index":1,"score":0}]}. '
                "Use one-based candidate indexes only; include no other fields or commentary. "
                f"Previous error: {str(last_error)[:600]}\nMalformed response:\n{current_response}"
            )
            try:
                repaired = provider.complete(_JSON_REPAIR_SYSTEM_PROMPT, repair_prompt)
            except (ValueError, ValidationError, json.JSONDecodeError) as repair_error:
                last_error = repair_error
                continue
            check_cancelled(cancel_event)
            current_response = repaired
            try:
                return _candidate_ranking(_decode_json(repaired), candidate_count)
            except (ValueError, ValidationError, json.JSONDecodeError) as repair_error:
                last_error = repair_error
        raise ValueError(f"LLM returned invalid ranking JSON after repair: {last_error}") from initial_error


def _candidate_ranking(payload: Any, candidate_count: int) -> CandidateRanking:
    """Validate ranking references and discard duplicate or out-of-range indexes."""
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = payload.get("ranked_candidates", payload.get("candidates", payload.get("clips")))
    else:
        entries = None
    if not isinstance(entries, list):
        raise ValueError('LLM ranking must contain a "ranked_candidates" array')
    ranked: list[RankedCandidate] = []
    seen: set[int] = set()
    for index, entry in enumerate(entries, start=1):
        if isinstance(entry, int) and not isinstance(entry, bool):
            entry = {"candidate_index": entry}
        elif isinstance(entry, dict) and "candidate_index" not in entry:
            entry = {"candidate_index": index, "score": entry.get("score")}
        try:
            candidate = RankedCandidate.model_validate(entry)
        except (ValidationError, TypeError, ValueError) as error:
            LOGGER.warning("Ignoring invalid ranked candidate %d: %s", index, error)
            continue
        if candidate.candidate_index > candidate_count or candidate.candidate_index in seen:
            LOGGER.warning("Ignoring duplicate or out-of-range ranked candidate index %d", candidate.candidate_index)
            continue
        seen.add(candidate.candidate_index)
        ranked.append(candidate)
    return CandidateRanking(ranked_candidates=ranked)


def _candidate_response(payload: Any) -> CandidateResponse:
    """Validate clip entries independently so one malformed item cannot discard a whole batch."""
    if isinstance(payload, list):
        payload = {"clips": payload}
    elif isinstance(payload, dict) and not isinstance(payload.get("clips"), list):
        for alias in ("candidates", "moments"):
            if isinstance(payload.get(alias), list):
                payload = {"clips": payload[alias]}
                break
        else:
            if "start_seconds" in payload and "end_seconds" in payload:
                payload = {"clips": [payload]}
    if not isinstance(payload, dict) or not isinstance(payload.get("clips"), list):
        shape = type(payload).__name__
        keys = f" with keys {sorted(payload)}" if isinstance(payload, dict) else ""
        raise ValueError(f'LLM response must contain a "clips" array (got {shape}{keys})')
    clips: list[CandidateClip] = []
    invalid_count = 0
    for index, item in enumerate(payload["clips"]):
        try:
            if isinstance(item, dict) and not str(item.get("title") or "").strip():
                fallback_title = str(
                    item.get("hook") or item.get("transcript_excerpt") or item.get("reason") or ""
                ).strip()
                if fallback_title:
                    item = {**item, "title": fallback_title[:120]}
                    LOGGER.warning("Filled empty title for LLM clip candidate %d from its content", index + 1)
            clips.append(CandidateClip.model_validate(item))
        except (ValidationError, TypeError, ValueError) as error:
            invalid_count += 1
            LOGGER.warning("Ignoring invalid LLM clip candidate %d: %s", index + 1, error)
    if invalid_count:
        LOGGER.warning("Ignored %d malformed clip candidate(s); retaining %d valid candidate(s)", invalid_count, len(clips))
    return CandidateResponse(clips=clips)


def _decode_json(text: str) -> Any:
    """Decode JSON, tolerating fences and invalid escapes inside JSON strings."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as initial_error:
        if initial_error.msg == "Extra data":
            return _decode_first_json_value(stripped)
        normalized = _escape_invalid_json_string_escapes(stripped)
        if normalized == stripped:
            raise
        try:
            return json.loads(normalized)
        except json.JSONDecodeError as normalized_error:
            if normalized_error.msg == "Extra data":
                return _decode_first_json_value(normalized)
            raise


def _decode_first_json_value(text: str) -> Any:
    """Accept a complete JSON value when a model appends trailing commentary or data."""
    value, end = json.JSONDecoder().raw_decode(text)
    trailing = text[end:].strip()
    if trailing:
        LOGGER.warning("Ignoring %d trailing character(s) after LLM JSON response", len(trailing))
    return value


def _escape_invalid_json_string_escapes(text: str) -> str:
    """Escape unknown backslash sequences only while inside quoted JSON strings."""
    output: list[str] = []
    in_string = False
    index = 0
    while index < len(text):
        character = text[index]
        if not in_string:
            output.append(character)
            if character == '"':
                in_string = True
            index += 1
            continue
        if character == '"':
            output.append(character)
            in_string = False
            index += 1
            continue
        if character != "\\":
            output.append(character)
            index += 1
            continue

        following = text[index + 1] if index + 1 < len(text) else ""
        if following in '"\\/bfnrt':
            output.extend((character, following))
            index += 2
        elif (
            following == "u"
            and index + 5 < len(text)
            and all(digit in "0123456789abcdefABCDEF" for digit in text[index + 2:index + 6])
        ):
            output.append(text[index:index + 6])
            index += 6
        else:
            output.append("\\\\")
            index += 1
    return "".join(output)


def complete_with_backoff(
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    retries: int = 4,
    cancel_event: Event | None = None,
) -> str:
    """Retry rate-limited/server failures using bounded exponential backoff."""
    for attempt in range(retries + 1):
        check_cancelled(cancel_event)
        try:
            result = provider.complete(system_prompt, user_prompt)
            check_cancelled(cancel_event)
            return result
        except Exception as exc:
            if isinstance(exc, ContextLengthError):
                raise
            status = getattr(exc, "status_code", None)
            if attempt >= retries or not (status == 429 or (isinstance(status, int) and status >= 500)):
                raise
            delay = min(2**attempt, 30)
            LOGGER.warning("Transient LLM error; retrying in %s seconds", delay)
            if cancel_event is None:
                time.sleep(delay)
            elif cancel_event.wait(delay):
                check_cancelled(cancel_event)
    raise RuntimeError("LLM retries exhausted")