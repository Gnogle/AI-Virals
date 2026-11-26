"""Helpers for stage-tagged non-fatal analysis warnings."""

from __future__ import annotations

from typing import Literal, TypedDict


class StageWarning(TypedDict):
    stage: str
    level: Literal["info", "warning"]
    message: str


def make_stage_warning(
    stage: str,
    message: str,
    level: Literal["info", "warning"] = "warning",
) -> StageWarning:
    """Build a normalized warning record while leaving legacy text untouched."""
    return {"stage": stage, "level": level, "message": message}