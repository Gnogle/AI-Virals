"""Local transcription using faster-whisper."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Event

from clipfinder.models import Segment, Transcript, Word
from clipfinder.progress import ProgressCallback, check_cancelled, report_progress

LOGGER = logging.getLogger(__name__)


class FasterWhisperTranscriber:
    """Transcribe locally with faster-whisper's timestamped segment output."""

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "auto",
        compute_type: str = "default",
        vad_filter: bool = True,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Local transcription requires faster-whisper. Install it with: pip install faster-whisper"
            ) from exc
        LOGGER.info("Loading faster-whisper model %s on %s", model_size, device)
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.vad_filter = vad_filter

    def transcribe(
        self,
        audio_path: Path,
        video_id: str,
        language: str | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        duration: float | None = None,
    ) -> Transcript:
        """Transcribe an audio file with optional VAD filtering."""
        selected_language = None if language in (None, "auto") else language
        segments, info = self.model.transcribe(
            str(audio_path),
            language=selected_language,
            word_timestamps=True,
            vad_filter=self.vad_filter,
        )
        transcript_segments: list[Segment] = []
        for segment in segments:
            check_cancelled(cancel_event)
            words = [
                Word(text=word.word, start=float(word.start), end=float(word.end))
                for word in (segment.words or [])
            ]
            transcript_segments.append(
                Segment(text=segment.text.strip(), start=float(segment.start), end=float(segment.end), words=words)
            )
            percent = int(100 * float(segment.end) / duration) if duration else 0
            report_progress(on_progress, "transcribe", min(99, percent), f"Transcribed through {float(segment.end):.0f}s")
        check_cancelled(cancel_event)
        return Transcript(video_id=video_id, language=info.language, segments=transcript_segments)