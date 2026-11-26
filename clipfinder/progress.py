"""Shared progress and cancellation primitives for analysis jobs."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event

ProgressCallback = Callable[[str, int, str], None]


class AnalysisCancelled(RuntimeError):
    """Raised when a user requests cancellation of an analysis job."""


def check_cancelled(cancel_event: Event | None) -> None:
    """Raise promptly when the optional cancellation event is set."""
    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelled("Analysis cancelled")


def report_progress(callback: ProgressCallback | None, stage: str, percent: int, message: str) -> None:
    """Send a normalized stage progress update when a callback is configured."""
    if callback is not None:
        callback(stage, max(0, min(100, int(percent))), message)