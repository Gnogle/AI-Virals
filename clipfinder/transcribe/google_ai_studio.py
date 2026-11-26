"""Google AI Studio Gemini speech transcription backend."""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import time
from pathlib import Path
from threading import Event
from typing import Any

from clipfinder.audio import split_audio
from clipfinder.models import Segment, Transcript, Word
from clipfinder.progress import ProgressCallback, check_cancelled, report_progress
from clipfinder.transcribe.base import deduplicate_segments

LOGGER = logging.getLogger(__name__)
DEFAULT_TRANSCRIPTION_MODEL = "gemini-3.5-transcribe"
TRANSCRIPTION_CHUNK_SECONDS = 600
TRANSCRIPTION_OVERLAP_SECONDS = 5


class GoogleAIStudioTranscriber:
    """Transcribe audio with Gemini and preserve its word-level timestamps."""

    def __init__(
        self,
        model: str = DEFAULT_TRANSCRIPTION_MODEL,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        client: Any | None = None,
        bin_dir: Path | None = None,
        retries: int = 3,
        timeout_sec: int = 300,
    ) -> None:
        keys = list(dict.fromkeys(
            key.strip() for key in [*(api_keys or []), api_key or ""] if key and key.strip()
        ))
        self.api_keys = keys
        if timeout_sec <= 0:
            raise ValueError("Google transcription timeout must be greater than zero seconds")
        self.timeout_sec = timeout_sec
        if client is None:
            if not keys:
                raise ValueError("Set GOOGLE_API_KEY for Google AI Studio transcription")
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise RuntimeError(
                    "Google AI Studio transcription requires google-genai: pip install google-genai"
                ) from exc
            http_options = types.HttpOptions(timeout=timeout_sec * 1000)
            self.clients = [genai.Client(api_key=key, http_options=http_options) for key in keys]
        else:
            self.clients = [client]
        self.client = self.clients[0]
        self._active_client_index = 0
        self.model = model.strip().removeprefix("models/") or DEFAULT_TRANSCRIPTION_MODEL
        self.bin_dir = bin_dir
        self.retries = retries
        self._isolate_interaction_requests = client is None

    def transcribe(
        self,
        audio_path: Path,
        video_id: str,
        language: str | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        duration: float | None = None,
    ) -> Transcript:
        """Transcribe overlapping chunks, offsetting every returned word."""
        audio_stat = audio_path.stat()
        cache_identity = (
            f"{audio_path.resolve()}:{audio_stat.st_size}:{audio_stat.st_mtime_ns}:"
            f"{TRANSCRIPTION_CHUNK_SECONDS}:{TRANSCRIPTION_OVERLAP_SECONDS}:{self.model}:{language or 'auto'}"
        )
        cache_key = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()[:12]
        chunk_dir = audio_path.parent / f"{video_id}-google-transcription-chunks-{cache_key}"
        chunks = split_audio(
            audio_path,
            chunk_dir,
            chunk_seconds=TRANSCRIPTION_CHUNK_SECONDS,
            overlap_seconds=TRANSCRIPTION_OVERLAP_SECONDS,
            bin_dir=self.bin_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        chunk_dir.mkdir(parents=True, exist_ok=True)
        all_segments: list[dict[str, object]] = []
        selected_language = None if language in (None, "", "auto") else language
        for index, (chunk_path, offset) in enumerate(chunks):
            check_cancelled(cancel_event)
            chunk_cache = chunk_dir / f"transcript-{index:04d}.json"
            cached_segments = _load_chunk_cache(chunk_cache)
            was_cached = cached_segments is not None
            if cached_segments is None:
                interaction = self._transcribe_chunk(
                    chunk_path,
                    selected_language,
                    cancel_event,
                    on_progress=on_progress,
                    chunk_number=index + 1,
                    chunk_count=len(chunks),
                )
                cached_segments = _word_segments(interaction)
            cached_segments, invalid_timestamps = _discard_reversed_timestamps(cached_segments)
            if invalid_timestamps:
                LOGGER.warning(
                    "Discarded %d Google transcript timestamp(s) with end before start in chunk %d of %d",
                    invalid_timestamps, index + 1, len(chunks),
                )
                report_progress(
                    on_progress,
                    "transcribe",
                    int(100 * index / max(1, len(chunks))),
                    f"Discarded {invalid_timestamps} invalid timestamp(s) in chunk {index + 1} of {len(chunks)}",
                )
            if not was_cached or invalid_timestamps:
                _save_chunk_cache(chunk_cache, cached_segments)
            for item in cached_segments:
                item["start"] = max(0.0, float(item["start"]) + offset)
                item["end"] = max(0.0, float(item["end"]) + offset)
                for word in item["words"]:
                    word["start"] = max(0.0, float(word["start"]) + offset)
                    word["end"] = max(0.0, float(word["end"]) + offset)
                all_segments.append(item)
            report_progress(
                on_progress,
                "transcribe",
                int(100 * (index + 1) / max(1, len(chunks))),
                f"{'Loaded cached' if was_cached else 'Transcribed'} "
                f"chunk {index + 1} of {len(chunks)}",
            )
        check_cancelled(cancel_event)
        segments = [Segment.model_validate(item) for item in deduplicate_segments(all_segments)]
        return Transcript(video_id=video_id, language=selected_language, segments=segments)

    def _transcribe_chunk(
        self,
        chunk_path: Path,
        language: str | None,
        cancel_event: Event | None,
        on_progress: ProgressCallback | None = None,
        chunk_number: int = 1,
        chunk_count: int = 1,
    ) -> Any:
        """Upload a chunk and request verbatim transcription with word timing."""
        failed_clients: set[int] = set()
        failover_round = 0
        max_attempts = self.retries + len(self.clients)
        for attempt in range(max_attempts):
            check_cancelled(cancel_event)
            uploaded = None
            client_index = self._active_client_index
            client = self.clients[client_index]
            completed_percent = int(100 * (chunk_number - 1) / max(1, chunk_count))
            report_progress(
                on_progress,
                "transcribe",
                completed_percent,
                f"Starting transcription chunk {chunk_number} of {chunk_count} with key "
                f"{client_index + 1} of {len(self.clients)} (attempt {attempt + 1} of {max_attempts})",
            )
            request_stage = "audio upload"
            try:
                report_progress(
                    on_progress,
                    "transcribe",
                    completed_percent,
                    f"Uploading audio for transcription chunk {chunk_number} of {chunk_count} with key "
                    f"{client_index + 1} of {len(self.clients)} (request timeout: {self.timeout_sec}s)",
                )
                uploaded = client.files.upload(
                    file=chunk_path,
                    config={"http_options": {"timeout": self.timeout_sec * 1000}},
                )
                configuration: dict[str, Any] = {
                    "transcription_config": {
                        "mode": {"type": "verbatim", "timestamp_granularities": ["word"]},
                    }
                }
                if language:
                    configuration["transcription_config"]["language_codes"] = [language]
                request_stage = "Gemini transcription request"
                report_progress(
                    on_progress,
                    "transcribe",
                    completed_percent,
                    f"Submitting Gemini transcription request for chunk {chunk_number} of {chunk_count} "
                    f"with key {client_index + 1} of {len(self.clients)} "
                    f"(request timeout: {self.timeout_sec}s)",
                )
                audio_uri = _get(uploaded, "uri")
                mime_type = _get(uploaded, "mime_type") or _audio_mime_type(chunk_path)
                if self._isolate_interaction_requests:
                    response = _run_with_hard_timeout(
                        _create_interaction_in_worker,
                        (
                            self.api_keys[client_index], self.model, audio_uri, mime_type,
                            configuration, self.timeout_sec,
                        ),
                        self.timeout_sec,
                    )
                else:
                    response = client.interactions.create(
                        model=self.model,
                        input=[{"type": "audio", "uri": audio_uri, "mime_type": mime_type}],
                        generation_config=configuration,
                        timeout=self.timeout_sec,
                    )
                check_cancelled(cancel_event)
                return response
            except Exception as exc:
                error_detail = _safe_error_detail(exc, self.api_keys)
                quota_error = _is_rate_limited(exc)
                timeout_error = _is_timeout(exc)
                failover_error = quota_error or timeout_error
                if failover_error and len(self.clients) > 1 and attempt + 1 < max_attempts:
                    failed_clients.add(client_index)
                    next_client = next(
                        (
                            (client_index + step) % len(self.clients)
                            for step in range(1, len(self.clients) + 1)
                            if (client_index + step) % len(self.clients) not in failed_clients
                        ),
                        None,
                    )
                    if next_client is None:
                        delay = min(2**failover_round, 30)
                        failover_round += 1
                        LOGGER.warning(
                            "Google transcription failed on all keys during %s for chunk %d of %d; "
                            "retrying after %s seconds (%s)",
                            request_stage, chunk_number, chunk_count, delay, error_detail,
                        )
                        report_progress(
                            on_progress,
                            "transcribe",
                            completed_percent,
                            f"All Google API keys failed during {request_stage} on chunk "
                            f"{chunk_number} of {chunk_count}; "
                            f"retrying in {delay}s. Last error: {error_detail}",
                        )
                        if cancel_event is None:
                            time.sleep(delay)
                        elif cancel_event.wait(delay):
                            check_cancelled(cancel_event)
                        failed_clients.clear()
                        next_client = (client_index + 1) % len(self.clients)
                    self._active_client_index = next_client
                    failure_kind = "timeout" if timeout_error else "quota error"
                    LOGGER.warning(
                        "Google transcription %s during %s on chunk %d of %d using key %d; "
                        "switching to key %d: %s",
                        failure_kind, request_stage, chunk_number, chunk_count, client_index + 1,
                        next_client + 1, error_detail,
                    )
                    report_progress(
                        on_progress,
                        "transcribe",
                        completed_percent,
                        f"Google {'timeout' if timeout_error else 'quota error'} during {request_stage} "
                        f"on chunk "
                        f"{chunk_number} of {chunk_count} with key {client_index + 1}; "
                        f"switching to key {next_client + 1}. Error: {error_detail}",
                    )
                    continue
                if failover_error:
                    failure_kind = "timeout" if timeout_error else "quota error"
                    LOGGER.error(
                        "Google transcription %s during %s on chunk %d of %d using key %d: %s",
                        failure_kind, request_stage, chunk_number, chunk_count, client_index + 1,
                        error_detail,
                    )
                    report_progress(
                        on_progress,
                        "transcribe",
                        completed_percent,
                        f"Google {failure_kind} during {request_stage} on chunk "
                        f"{chunk_number} of {chunk_count}; "
                        f"no alternate key is available. Error: {error_detail}",
                    )
                if attempt >= self.retries or not _is_retryable(exc):
                    if not quota_error:
                        LOGGER.error(
                            "Google transcription failed during %s on chunk %d of %d using key %d: %s",
                            request_stage, chunk_number, chunk_count, client_index + 1, error_detail,
                        )
                        report_progress(
                            on_progress,
                            "transcribe",
                            completed_percent,
                            f"Google transcription failed during {request_stage} on chunk "
                            f"{chunk_number} of {chunk_count} "
                            f"using key {client_index + 1}: {error_detail}",
                        )
                    raise
                delay = min(2**attempt, 30)
                LOGGER.warning(
                    "Transient Google transcription error on chunk %d of %d using key %d; "
                    "retrying in %s seconds: %s",
                    chunk_number, chunk_count, client_index + 1, delay, error_detail,
                )
                report_progress(
                    on_progress,
                    "transcribe",
                    completed_percent,
                    f"Transient Google error on chunk {chunk_number} of {chunk_count}; "
                    f"retrying in {delay}s. Error: {error_detail}",
                )
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    check_cancelled(cancel_event)
            finally:
                if uploaded is not None:
                    name = _get(uploaded, "name")
                    if name:
                        try:
                            client.files.delete(name=name)
                        except Exception:
                            LOGGER.warning("Could not delete temporary Google audio upload %s", name)
        raise RuntimeError("Google transcription retries exhausted")


class _RemoteInteractionError(RuntimeError):
    """Preserve enough child-process error data for parent-side retry decisions."""

    def __init__(self, error_type: str, message: str, status_code: Any = None, code: Any = None) -> None:
        super().__init__(f"{error_type}: {message}")
        self.status_code = status_code
        self.code = code


def _run_with_hard_timeout(target: Any, args: tuple[Any, ...], timeout_sec: int) -> Any:
    """Run a blocking SDK operation in a killable process with a wall-clock deadline."""
    context = multiprocessing.get_context("spawn")
    result_pipe, worker_pipe = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(worker_pipe, *args), daemon=True)
    try:
        process.start()
        worker_pipe.close()
        if not result_pipe.poll(timeout_sec):
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
            raise TimeoutError(
                f"Google interaction exceeded {timeout_sec}s; the local request worker was terminated. "
                "Google may still finish processing the submitted request."
            )
        try:
            result = result_pipe.recv()
        except (EOFError, OSError) as error:
            process.join(5)
            raise RuntimeError(
                f"Google interaction worker exited without a result (exit code {process.exitcode})"
            ) from error
        process.join(5)
        if result[0] == "error":
            raise _RemoteInteractionError(*result[1:])
        return result[1]
    finally:
        result_pipe.close()
        worker_pipe.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()


def _create_interaction_in_worker(
    result_pipe: Any,
    api_key: str,
    model: str,
    audio_uri: str,
    mime_type: str,
    configuration: dict[str, Any],
    timeout_sec: int,
) -> None:
    """Create an interaction in an isolated process so the parent can kill a hang."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_sec * 1000),
        )
        response = client.interactions.create(
            model=model,
            input=[{"type": "audio", "uri": audio_uri, "mime_type": mime_type}],
            generation_config=configuration,
            timeout=timeout_sec,
        )
        payload = response.model_dump(mode="json") if hasattr(response, "model_dump") else response
        result_pipe.send(("ok", payload))
    except BaseException as error:
        result_pipe.send((
            "error", type(error).__name__, str(error),
            getattr(error, "status_code", None), getattr(error, "code", None),
        ))
    finally:
        result_pipe.close()

def _word_segments(interaction: Any) -> list[dict[str, object]]:
    """Convert Google word-info annotations into transcript segments."""
    result: list[dict[str, object]] = []
    for step in _as_list(_get(interaction, "steps", [])):
        for content in _as_list(_get(step, "content", [])):
            for annotation in _as_list(_get(content, "annotations", [])):
                if _get(annotation, "type") != "word_info":
                    continue
                text = str(_get(annotation, "text", "")).strip()
                start = _seconds(_get(annotation, "start_offset"))
                end = _seconds(_get(annotation, "end_offset"))
                if text and start is not None and end is not None:
                    result.append({
                        "text": text,
                        "start": start,
                        "end": end,
                        "words": [{"text": text, "start": start, "end": end}],
                    })
    if not result:
        raise ValueError("Google transcription returned no word-level timestamps")
    return result


def _discard_reversed_timestamps(
    segments: list[dict[str, object]],
) -> tuple[list[dict[str, object]], int]:
    """Drop invalid timing entries while retaining valid transcript text and segment bounds."""
    valid_segments: list[dict[str, object]] = []
    discarded = 0
    for segment in segments:
        if float(segment["end"]) < float(segment["start"]):
            discarded += max(1, len(segment.get("words", [])))
            continue
        valid_segment = dict(segment)
        valid_words = []
        for word in segment.get("words", []):
            if float(word["end"]) < float(word["start"]):
                discarded += 1
            else:
                valid_words.append(word)
        valid_segment["words"] = valid_words
        valid_segments.append(valid_segment)
    return valid_segments, discarded


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _as_list(value: Any) -> list[Any]:
    return list(value or [])


def _seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).removesuffix("s"))


def _audio_mime_type(path: Path) -> str:
    return {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/m4a",
        ".aac": "audio/aac",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".opus": "audio/opus",
        ".webm": "audio/webm",
    }.get(path.suffix.lower(), "audio/mpeg")


def _safe_error_detail(error: Exception, keys: list[str]) -> str:
    """Format an API error for logs while redacting configured API keys."""
    detail = f"{type(error).__name__}: {error}"
    for key in keys:
        if key:
            detail = detail.replace(key, "[REDACTED]")
    return detail


def _load_chunk_cache(path: Path) -> list[dict[str, object]] | None:
    """Read a completed chunk's local-time word segments, discarding corrupt cache data."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        LOGGER.warning("Ignoring unreadable Google transcription chunk cache: %s", path)
        path.unlink(missing_ok=True)
        return None
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        LOGGER.warning("Ignoring invalid Google transcription chunk cache: %s", path)
        path.unlink(missing_ok=True)
        return None
    return payload


def _save_chunk_cache(path: Path, segments: list[dict[str, object]]) -> None:
    """Atomically persist a completed chunk before moving to the next API request."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(segments, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _is_retryable(error: Exception) -> bool:
    """Recognize rate-limit and server failures without SDK coupling."""
    if _is_rate_limited(error):
        return True
    if _is_timeout(error):
        return True
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None
    return status == 429 or (status is not None and status >= 500)


def _is_timeout(error: Exception) -> bool:
    """Recognize socket and SDK timeout exceptions across HTTP client versions."""
    if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower():
        return True
    message = str(error).lower()
    return any(marker in message for marker in ("timed out", "timeout", "deadline exceeded"))


def _is_rate_limited(error: Exception) -> bool:
    """Recognize Google quota errors across SDK versions."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    try:
        if int(status) == 429:
            return True
    except (TypeError, ValueError):
        pass
    message = str(error).upper()
    return any(marker in message for marker in (
        "RESOURCE_EXHAUSTED", "RATE LIMIT", "RATE_LIMIT", "TOO MANY REQUESTS",
    ))