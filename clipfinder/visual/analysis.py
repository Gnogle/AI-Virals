"""Batch, validate, retry, and cache frame-level vision responses."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from clipfinder.progress import check_cancelled, report_progress, ProgressCallback
from clipfinder.visual.models import FrameInput, VisualBatchResponse, VisualObservation
from clipfinder.visual.providers import VisionProvider

LOGGER = logging.getLogger(__name__)


def _cache_key(video_id: str, timestamp: float, model: str, provider: VisionProvider) -> str:
    endpoint = getattr(provider, "base_url", None) or getattr(provider, "model_used", None) or ""
    identity = f"{type(provider).__module__}.{type(provider).__qualname__}:{endpoint}"
    return hashlib.sha256(
        f"{video_id}:{timestamp:.3f}:{model}:{identity}:v2".encode("utf-8")
    ).hexdigest()


def _parse_response(text: str) -> VisualBatchResponse:
    """Parse plain or fenced JSON into a validated visual batch."""
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        value = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    payload = json.loads(value)
    if isinstance(payload, list):
        payload = {"frames": payload}
    if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        payload["frames"] = _flatten_frame_wrappers(payload["frames"])
    return VisualBatchResponse.model_validate(payload)


def _flatten_frame_wrappers(items: list[object]) -> list[object]:
    """Unwrap models that redundantly place each observation inside a frames object."""
    flattened: list[object] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("frames"), list):
            flattened.extend(_flatten_frame_wrappers(item["frames"]))
        else:
            flattened.append(item)
    return flattened


def _request_with_retry(
    provider: VisionProvider,
    frames: list[FrameInput],
    retries: int,
    cancel_event: Event | None,
    prompt: str | None = None,
) -> str:
    """Call the vision provider with cancellation-aware exponential backoff."""
    request_prompt = prompt or (
        "Analyze each timestamped frame and return strict JSON only with this schema: "
        '{"frames":[{"timestamp":0,"description":"","people_count":0,'
        '"emotion_energy":"low|medium|high","on_screen_text":"",'
        '"notable_action":"","visual_interest":0}]}. '
        "Do not infer unseen events. Include exactly one result per supplied frame."
    )
    for attempt in range(retries + 1):
        check_cancelled(cancel_event)
        try:
            return provider.complete_frames(frames, request_prompt)
        except Exception as error:
            status = getattr(error, "status_code", None)
            if attempt >= retries or not (status == 429 or (isinstance(status, int) and status >= 500)):
                raise
            delay = min(2**attempt, 30)
            LOGGER.warning("Transient vision API error; retrying in %s seconds", delay)
            if cancel_event is None:
                time.sleep(delay)
            elif cancel_event.wait(delay):
                check_cancelled(cancel_event)
    raise RuntimeError("Vision retries exhausted")


def _parse_with_repair(
    provider: VisionProvider,
    frames: list[FrameInput],
    response_text: str,
    retries: int,
    cancel_event: Event | None,
) -> VisualBatchResponse:
    """Parse a frame batch, making one bounded repair request for malformed JSON."""
    try:
        return _parse_response(response_text)
    except (ValueError, ValidationError) as initial_error:
        timestamps = ", ".join(f"{frame.timestamp:.3f}" for frame in frames)
        repair_prompt = (
            "Repair this response as valid JSON matching the required frames schema. "
            f"Return exactly one result for each supplied timestamp ({timestamps}) and preserve those timestamps. "
            "Return JSON only.\n\n" + response_text
        )
        repaired = _request_with_retry(
            provider, frames, retries, cancel_event, prompt=repair_prompt,
        )
        try:
            return _parse_response(repaired)
        except (ValueError, ValidationError) as repair_error:
            raise ValueError(f"Vision provider returned invalid JSON after repair: {repair_error}") from initial_error


def _match_observation(
    frame: FrameInput,
    returned: dict[float, VisualObservation],
) -> VisualObservation | None:
    """Match exact timestamps first, then tolerate harmless decimal rounding."""
    observation = returned.get(round(frame.timestamp, 3))
    if observation is not None:
        return observation
    nearest = min(returned.values(), key=lambda item: abs(item.timestamp - frame.timestamp), default=None)
    if nearest is not None and abs(nearest.timestamp - frame.timestamp) <= 0.05:
        return nearest
    return None


def analyze_frames(
    video_id: str,
    frames: list[FrameInput],
    model: str,
    provider: VisionProvider,
    cache_path: Path,
    frames_per_request: int = 6,
    retries: int = 4,
    on_progress: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> list[VisualObservation]:
    """Analyze uncached frames in batches and persist each result incrementally."""
    if frames_per_request <= 0:
        raise ValueError("frames_per_request must be positive")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    except (OSError, ValueError):
        LOGGER.warning("Ignoring unreadable visual cache at %s", cache_path)
        payload = {}
    cached: dict[str, dict] = payload.get("frames", {}) if isinstance(payload, dict) else {}
    keyed_frames = [(_cache_key(video_id, frame.timestamp, model, provider), frame) for frame in frames]
    observations: dict[str, VisualObservation] = {}
    pending: list[tuple[str, FrameInput]] = []
    for key, frame in keyed_frames:
        if key in cached:
            observations[key] = VisualObservation.model_validate(cached[key])
        else:
            pending.append((key, frame))
    batch_count = (len(pending) + frames_per_request - 1) // frames_per_request
    for batch_index in range(batch_count):
        check_cancelled(cancel_event)
        batch_entries = pending[batch_index * frames_per_request:(batch_index + 1) * frames_per_request]
        batch_frames = [frame for _key, frame in batch_entries]
        response_text = _request_with_retry(provider, batch_frames, retries, cancel_event)
        parsed = _parse_with_repair(provider, batch_frames, response_text, retries, cancel_event)
        returned = {round(item.timestamp, 3): item for item in parsed.frames}
        missing_entries: list[tuple[str, FrameInput]] = []
        for key, frame in batch_entries:
            observation = _match_observation(frame, returned)
            if observation is None:
                missing_entries.append((key, frame))
                continue
            observations[key] = observation
            cached[key] = observation.model_dump(mode="json")
        cache_path.write_text(json.dumps({"frames": cached}, indent=2), encoding="utf-8")
        for key, frame in missing_entries:
            LOGGER.warning(
                "Vision response omitted frame at %.3fs; retrying it as a single-frame request",
                frame.timestamp,
            )
            retry_text = _request_with_retry(
                provider,
                [frame],
                retries,
                cancel_event,
                prompt=(
                    "Analyze this one timestamped frame. Return strict JSON only with schema "
                    '{"frames":[{"timestamp":0,"description":"","people_count":0,'
                    '"emotion_energy":"low|medium|high","on_screen_text":"",'
                    '"notable_action":"","visual_interest":0}]}. '
                    f"Return exactly one frame with timestamp {frame.timestamp:.3f}."
                ),
            )
            single = _parse_with_repair(provider, [frame], retry_text, retries, cancel_event)
            retried = {round(item.timestamp, 3): item for item in single.frames}
            observation = _match_observation(frame, retried)
            if observation is None:
                LOGGER.warning("Vision provider still omitted frame at %.3fs; keeping other frame results", frame.timestamp)
                continue
            observations[key] = observation
            cached[key] = observation.model_dump(mode="json")
            cache_path.write_text(json.dumps({"frames": cached}, indent=2), encoding="utf-8")
        report_progress(
            on_progress,
            "visual",
            int(100 * (batch_index + 1) / max(1, batch_count)),
            f"Analyzed visual batch {batch_index + 1} of {batch_count}",
        )
    check_cancelled(cancel_event)
    return [observations[key] for key, _frame in keyed_frames if key in observations]