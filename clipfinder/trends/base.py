"""Provider-independent models and errors for trend lookups."""

from __future__ import annotations

from datetime import datetime
from threading import Event
from collections.abc import Callable
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from clipfinder.progress import check_cancelled


class ProviderError(RuntimeError):
    """A trend-provider request failed permanently or unexpectedly."""


class RateLimited(ProviderError):
    """A provider returned a rate-limit response."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RequestRateLimiter:
    """Enforce a minimum interval between provider requests with cancellation."""

    def __init__(
        self,
        interval_sec: float,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.interval_sec = max(0.0, interval_sec)
        self.sleep = sleep or time.sleep
        self.monotonic = monotonic or time.monotonic

    def wait(self, last_request_at: float | None, cancel_event: Event | None = None) -> None:
        """Wait only for the remaining interval and observe cancellation."""
        if last_request_at is None or self.interval_sec <= 0:
            return
        delay = self.interval_sec - (self.monotonic() - last_request_at)
        if delay <= 0:
            return
        if cancel_event is not None:
            if cancel_event.wait(delay):
                check_cancelled(cancel_event)
        else:
            self.sleep(delay)


class TrendSignal(BaseModel):
    """A normalized popularity signal, including provider diagnostics."""

    term: str
    provider: str
    geo: str
    timeframe: str
    value_0_100: float = Field(ge=0, le=100)
    raw: dict[str, Any] = Field(default_factory=dict)
    fetched_at: datetime
    ok: bool
    error: str | None = None


class TrendProvider(Protocol):
    """Contract implemented by trend-signal providers."""

    name: str

    def lookup(
        self,
        terms: list[str],
        geo: str,
        language: str,
        timeframe: str,
        cancel_event: Event | None = None,
        on_progress: Callable[[int, int, bool, int], None] | None = None,
    ) -> list[TrendSignal]:
        """Look up trends with cancellation and per-term cache/request progress."""