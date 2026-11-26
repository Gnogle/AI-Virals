"""Validated data contracts for frame-level visual analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FrameInput(BaseModel):
    """A sampled frame and its source-relative timestamp."""

    timestamp: float = Field(ge=0)
    path: str


class VisualObservation(BaseModel):
    """Validated visual description for one sampled video frame."""

    timestamp: float = Field(ge=0)
    description: str
    people_count: int | None = Field(default=None, ge=0)
    emotion_energy: Literal["low", "medium", "high"] = "medium"
    on_screen_text: str = ""
    notable_action: str = ""
    visual_interest: float = Field(ge=0, le=100)


class VisualBatchResponse(BaseModel):
    """Strict JSON response containing observations for a frame batch."""

    frames: list[VisualObservation]