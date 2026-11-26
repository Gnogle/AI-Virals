"""Typed data models shared by the Clip Finder pipeline."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def format_timestamp(seconds: float) -> str:
    """Format non-negative seconds as ``HH:MM:SS``."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_remainder = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_remainder:02d}"


class SourceMetadata(BaseModel):
    """Metadata identifying an input video or audio source."""

    model_config = ConfigDict(extra="allow")

    video_id: str
    title: str
    duration: float = Field(ge=0)
    uploader: str | None = None
    source_url: str | None = None
    webpage_url: str | None = None
    thumbnail_url: str | None = None
    is_local: bool = False
    extractor_key: str | None = Field(default=None, exclude=True)
    heatmap: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    subtitle_languages: list[str] = Field(default_factory=list, exclude=True)


class Word(BaseModel):
    """A recognized word with absolute timestamps in the source media."""

    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_order(self) -> Word:
        if self.end < self.start:
            raise ValueError("word end must not precede its start")
        return self


class Segment(BaseModel):
    """A transcript segment with optional word-level alignment."""

    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    words: list[Word] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_order(self) -> Segment:
        if self.end < self.start:
            raise ValueError("segment end must not precede its start")
        return self


class Transcript(BaseModel):
    """Cached transcript with absolute media timestamps."""

    video_id: str
    language: str | None = None
    segments: list[Segment] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        """Return the end time of the final transcript segment."""
        return max((segment.end for segment in self.segments), default=0.0)


class SignalValue(BaseModel):
    """One common-grid observation retaining its source bucket width."""

    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    value: float = Field(ge=0, le=1)
    native_bucket_sec: float = Field(gt=0)
    native_start_seconds: float | None = Field(default=None, ge=0)
    native_end_seconds: float | None = Field(default=None, ge=0)


class SignalPeak(BaseModel):
    """Detected peak with both grid and native source boundaries."""

    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    value: float = Field(ge=0, le=1)
    prominence: float = Field(ge=0, le=1)
    native_start_seconds: float = Field(ge=0)
    native_end_seconds: float = Field(ge=0)


class SignalTrack(BaseModel):
    """Normalized time-aligned signal data kept separate from clip records."""

    name: str
    source: str
    native_resolution_sec: float = Field(ge=0)
    grid_sec: float = Field(gt=0)
    values: list[SignalValue] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0, le=1)
    available: bool = True
    reason: str | None = None
    role: str = "context"
    peaks: list[SignalPeak] = Field(default_factory=list)


class ClipTrendTerm(BaseModel):
    """Per-term evidence and qualification outcome attached to a clip."""

    term: str
    surface_forms: list[str] = Field(default_factory=list)
    provider: str | None = None
    geo: str | None = None
    language: str | None = None
    timeframe: str | None = None
    signal_value: float | None = Field(default=None, ge=0, le=100)
    raw: dict[str, Any] = Field(default_factory=dict)
    relevance: float = Field(default=0, ge=0, le=100)
    is_specific: bool = True
    qualified: bool = False
    disqualify_reason: str | None = None


class Clip(BaseModel):
    """A ranked, timestamped moment suitable for a short-form clip."""

    id: str
    video_id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    start_hms: str
    end_hms: str
    duration: float = Field(ge=0)
    score: float = Field(ge=0, le=100)
    title: str
    hook: str
    reason: str
    transcript_excerpt: str
    url_with_timestamp: str | None = None
    visual_summary: str | None = None
    visual_score: float | None = Field(default=None, ge=0, le=100)
    visual_tags: list[str] = Field(default_factory=list)
    base_score: float | None = Field(default=None, ge=0, le=100)
    trend_score: float | None = Field(default=None, ge=0, le=100)
    trend_boost: float | None = Field(default=None, ge=0, le=100)
    trend_reason: str | None = None
    trend_terms: list[ClipTrendTerm] = Field(default_factory=list)
    signal_score: float | None = Field(default=None, ge=0, le=100)
    signal_boost: float | None = Field(default=None, ge=0, le=100)
    signal_reason: str | None = None
    signal_evidence: dict[str, float] = Field(default_factory=dict)
    boost_capped: bool = False

    @field_validator("start_hms", "end_hms")
    @classmethod
    def validate_timestamp_format(cls, value: str) -> str:
        if len(value.split(":")) != 3:
            raise ValueError("timestamps must use HH:MM:SS format")
        return value

    @model_validator(mode="after")
    def validate_duration(self) -> Clip:
        if self.end_seconds < self.start_seconds:
            raise ValueError("clip end must not precede its start")
        if abs(self.duration - (self.end_seconds - self.start_seconds)) > 0.1:
            raise ValueError("clip duration must match its start and end")
        return self


def seconds_from_timedelta(value: timedelta) -> float:
    """Convert a timedelta to seconds, clamped at zero."""
    return max(0.0, value.total_seconds())


def model_from_mapping(model_type: type[BaseModel], values: dict[str, Any]) -> BaseModel:
    """Validate a mapping into a Pydantic model."""
    return model_type.model_validate(values)