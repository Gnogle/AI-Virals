"""Chunked transcription using the OpenAI audio transcription API."""

from __future__ import annotations

import logging
import hashlib
import time
from pathlib import Path
from threading import Event
from typing import Any
from urllib.request import Request, urlopen

from clipfinder.audio import split_audio
from clipfinder.models import Segment, Transcript, Word
from clipfinder.progress import ProgressCallback, check_cancelled, report_progress
from clipfinder.transcribe.base import deduplicate_segments

LOGGER = logging.getLogger(__name__)
MAX_TRANSCRIPTION_UPLOAD_BYTES = 25 * 1024 * 1024


def chunk_offset(start: float, offset: float) -> float:
    """Convert a chunk-local timestamp to a source-relative timestamp."""
    return max(0.0, start + offset)


class OpenAITranscriber:
    """Transcribe audio in overlapping chunks to respect API upload limits."""

    def __init__(
        self,
        model: str = "whisper-1",
        chunk_seconds: int = 600,
        overlap_seconds: int = 5,
        client: Any | None = None,
        bin_dir: Path | None = None,
        retries: int = 4,
        api_key: str | None = None,
        base_url: str | None = None,
        max_upload_bytes: int = MAX_TRANSCRIPTION_UPLOAD_BYTES,
        unload_after_transcription: bool = False,
    ) -> None:
        if max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("API transcription requires the openai package: pip install openai") from exc
            client = OpenAI(api_key=api_key, base_url=base_url)
        self.client = client
        self.model = model
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.bin_dir = bin_dir
        self.retries = retries
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") if base_url else None
        self.unload_after_transcription = unload_after_transcription
        self.max_upload_bytes = max_upload_bytes

    def transcribe(
        self,
        audio_path: Path,
        video_id: str,
        language: str | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        duration: float | None = None,
    ) -> Transcript:
        """Transcribe chunks, restoring absolute offsets and removing overlap duplicates."""
        audio_stat = audio_path.stat()
        cache_identity = (
            f"{audio_path.resolve()}:{audio_stat.st_size}:{audio_stat.st_mtime_ns}:"
            f"{self.chunk_seconds}:{self.overlap_seconds}"
        )
        cache_key = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()[:12]
        chunk_dir = audio_path.parent / f"{video_id}-transcription-chunks-{cache_key}"
        chunks = split_audio(
            audio_path,
            chunk_dir,
            chunk_seconds=self.chunk_seconds,
            overlap_seconds=self.overlap_seconds,
            bin_dir=self.bin_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        collected: list[dict[str, object]] = []
        detected_language = None if language in (None, "auto") else language
        for index, (chunk_path, offset) in enumerate(chunks):
            check_cancelled(cancel_event)
            response = self._transcribe_chunk(chunk_path, detected_language, cancel_event=cancel_event)
            detected_language = detected_language or getattr(response, "language", None)
            for raw_segment in getattr(response, "segments", []) or []:
                raw_words = raw_segment.get("words", []) if isinstance(raw_segment, dict) else getattr(raw_segment, "words", [])
                words: list[dict[str, Any]] = []
                for word in raw_words or []:
                    word_start = word.get("start", 0) if isinstance(word, dict) else getattr(word, "start", 0)
                    word_end = word.get("end", 0) if isinstance(word, dict) else getattr(word, "end", 0)
                    word_text = word.get("word", "") if isinstance(word, dict) else getattr(word, "word", "")
                    words.append({
                        "text": str(word_text),
                        "start": chunk_offset(float(word_start), offset),
                        "end": chunk_offset(float(word_end), offset),
                    })
                get_value = (lambda key, default=None: raw_segment.get(key, default)) if isinstance(raw_segment, dict) else (lambda key, default=None: getattr(raw_segment, key, default))
                collected.append({
                    "text": str(get_value("text", "")).strip(),
                    "start": chunk_offset(float(get_value("start", 0)), offset),
                    "end": chunk_offset(float(get_value("end", 0)), offset),
                    "words": words,
                })
            report_progress(on_progress, "transcribe", int(100 * (index + 1) / max(1, len(chunks))), f"Transcribed chunk {index + 1} of {len(chunks)}")
        segments = [Segment.model_validate(item) for item in deduplicate_segments(collected)]
        check_cancelled(cancel_event)
        transcript = Transcript(video_id=video_id, language=detected_language, segments=segments)
        if self.unload_after_transcription:
            self._unload_model(on_progress)
        return transcript

    def _unload_model(self, on_progress: ProgressCallback | None = None) -> None:
        """Release a compatible local server's model after successful transcription."""
        if not self.base_url:
            LOGGER.warning("Cannot unload transcription model without a configured API base URL")
            return
        request = Request(
            f"{self.base_url}/models/unload",
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
        )
        report_progress(on_progress, "transcribe", 100, "Releasing local Whisper model")
        try:
            with urlopen(request, timeout=10):
                pass
        except Exception as exc:
            LOGGER.warning("Local Whisper model unload failed; keeping completed transcript: %s", exc)
            report_progress(
                on_progress,
                "transcribe",
                100,
                f"Could not unload local Whisper model; transcript is complete: {exc}",
            )

    def _transcribe_chunk(
        self, chunk_path: Path, language: str | None, cancel_event: Event | None = None
    ) -> Any:
        """Call the API with bounded exponential retry for transient failures."""
        chunk_size = chunk_path.stat().st_size
        if chunk_size > self.max_upload_bytes:
            limit_mb = self.max_upload_bytes / (1024 * 1024)
            actual_mb = chunk_size / (1024 * 1024)
            raise ValueError(
                f"Transcription chunk is {actual_mb:.1f} MiB, exceeding the "
                f"{limit_mb:.0f} MiB upload limit; reduce transcription chunk duration"
            )
        for attempt in range(self.retries + 1):
            check_cancelled(cancel_event)
            try:
                with chunk_path.open("rb") as audio_file:
                    response = self.client.audio.transcriptions.create(
                        model=self.model,
                        file=audio_file,
                        response_format="verbose_json",
                        timestamp_granularities=["segment", "word"],
                        **({"language": language} if language else {}),
                    )
                check_cancelled(cancel_event)
                return response
            except Exception as exc:
                if attempt >= self.retries or not _is_retryable(exc):
                    raise
                delay = min(2**attempt, 30)
                LOGGER.warning("Transient transcription error; retrying in %s seconds", delay)
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    check_cancelled(cancel_event)
        raise RuntimeError("Transcription retries exhausted")


def _is_retryable(error: Exception) -> bool:
    """Recognize rate-limit and server errors without coupling tests to SDK types."""
    status = getattr(error, "status_code", None)
    return status == 429 or (isinstance(status, int) and status >= 500)