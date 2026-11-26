"""YouTube Data API v3 provider with conservative persistent quota accounting.

The score combines log-normalized recent daily video count and views (60% level)
with their recent-to-baseline rate ratios (40% surge). ``search.list`` totals
and the returned samples are approximate, capped observations, not complete
platform-wide view counts. Each search and statistics request reserves one unit
before sending; a namespaced record in the existing trend_cache table stores
the daily tally, so clip/storage tables and their schema remain unchanged.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from clipfinder.progress import check_cancelled
from clipfinder.storage import ClipStorage
from clipfinder.trends.base import ProviderError, RateLimited, RequestRateLimiter, TrendSignal
from clipfinder.trends.cache import TrendCache

LOGGER = logging.getLogger(__name__)
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
SEARCH_LIST_UNIT_COST = 1
VIDEOS_LIST_UNIT_COST = 1
YOUTUBE_DAILY_QUOTA = ZoneInfo("America/Los_Angeles")
LEDGER_PROVIDER = "__clipfinder_youtube_quota_ledger_v1__"
LEDGER_TERM = "daily-units"
LEDGER_GEO = "GLOBAL"
LEDGER_LANGUAGE = ""
LEDGER_TIMEFRAME = "v1"
FORMULA = {
    "level_weight": 0.6,
    "surge_weight": 0.4,
    "count_reference_per_day": 50.0,
    "views_reference_per_day": 100_000.0,
    "baseline_floor": 1.0,
    "surge_full_score_ratio": 4.0,
}


def score_youtube_attention(
    recent_count: float,
    recent_views: float,
    recent_days: float,
    baseline_count: float,
    baseline_views: float,
    baseline_days: float,
) -> tuple[float, dict[str, Any]]:
    """Score count/view activity level and their recent-vs-baseline surge."""
    recent_days = max(1.0, recent_days)
    baseline_days = max(1.0, baseline_days)
    recent_count_rate = max(0.0, recent_count) / recent_days
    baseline_count_rate = max(0.0, baseline_count) / baseline_days
    recent_view_rate = max(0.0, recent_views) / recent_days
    baseline_view_rate = max(0.0, baseline_views) / baseline_days
    if recent_count_rate == 0 and recent_view_rate == 0:
        return 0.0, {
            "all_zero": True,
            "recent_count_per_day": 0.0,
            "recent_views_per_day": 0.0,
            "baseline_count_per_day": baseline_count_rate,
            "baseline_views_per_day": baseline_view_rate,
            "count_surge_ratio": 0.0,
            "view_surge_ratio": 0.0,
        }
    count_level = _log_level(recent_count_rate, FORMULA["count_reference_per_day"])
    view_level = _log_level(recent_view_rate, FORMULA["views_reference_per_day"])
    level = (count_level + view_level) / 2
    count_ratio = recent_count_rate / max(baseline_count_rate, FORMULA["baseline_floor"])
    view_ratio = recent_view_rate / max(baseline_view_rate, FORMULA["baseline_floor"])
    count_surge = _surge_score(count_ratio)
    view_surge = _surge_score(view_ratio)
    surge = (count_surge + view_surge) / 2
    result = FORMULA["level_weight"] * level + FORMULA["surge_weight"] * surge
    return round(min(100.0, max(0.0, result)), 2), {
        "all_zero": False,
        "recent_count_per_day": round(recent_count_rate, 4),
        "recent_views_per_day": round(recent_view_rate, 4),
        "baseline_count_per_day": round(baseline_count_rate, 4),
        "baseline_views_per_day": round(baseline_view_rate, 4),
        "count_surge_ratio": round(count_ratio, 4),
        "view_surge_ratio": round(view_ratio, 4),
        "count_level_score": round(count_level, 4),
        "view_level_score": round(view_level, 4),
        "count_surge_score": round(count_surge, 4),
        "view_surge_score": round(view_surge, 4),
    }


def resolve_youtube_api_key(transient_key: str | None = None) -> str | None:
    """Read a transient test value, environment variable, or OS credential."""
    if transient_key and transient_key.strip():
        return transient_key.strip()
    if key := os.environ.get("YOUTUBE_API_KEY", "").strip():
        return key
    try:
        from clipfinder.secure_credentials import load_credentials

        return load_credentials(("youtube",)).get("youtube")
    except Exception as error:
        LOGGER.warning("Could not access the saved YouTube API credential: %s", error)
        return None


class YouTubeQuotaLedger:
    """Atomically reserve daily units in the existing trend_cache table."""

    def __init__(self, database_path: Path, now: Callable[[], datetime] | None = None) -> None:
        self.database_path = database_path
        self._now = now or (lambda: datetime.now(timezone.utc))

    def reserve(
        self, units: int, daily_cap: int, search_calls: int = 0,
        search_daily_cap: int = 100,
    ) -> tuple[bool, int, int]:
        """Reserve units and search calls, resetting tallies at Pacific midnight."""
        day = self._now().astimezone(YOUTUBE_DAILY_QUOTA).date().isoformat()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path, timeout=30)) as connection:
            ClipStorage._initialize(connection)
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT payload FROM trend_cache WHERE provider=? AND normalized_term=? "
                "AND geo=? AND language=? AND timeframe=?",
                (LEDGER_PROVIDER, LEDGER_TERM, LEDGER_GEO, LEDGER_LANGUAGE, LEDGER_TIMEFRAME),
            ).fetchone()
            try:
                payload = json.loads(row[0]) if row else {}
            except (TypeError, ValueError):
                payload = {}
            spent = int(payload.get("units", 0)) if payload.get("date") == day else 0
            searches = int(payload.get("search_calls", 0)) if payload.get("date") == day else 0
            if (
                spent + units > max(0, daily_cap)
                or searches + search_calls > max(0, search_daily_cap)
            ):
                connection.rollback()
                return False, spent, searches
            new_spent = spent + units
            new_searches = searches + search_calls
            connection.execute(
                "INSERT INTO trend_cache(provider, normalized_term, geo, language, timeframe, payload, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(provider, normalized_term, geo, language, timeframe) "
                "DO UPDATE SET payload=excluded.payload, fetched_at=excluded.fetched_at",
                (
                    LEDGER_PROVIDER, LEDGER_TERM, LEDGER_GEO, LEDGER_LANGUAGE, LEDGER_TIMEFRAME,
                    json.dumps({"date": day, "units": new_spent, "search_calls": new_searches}),
                    self._now().astimezone(timezone.utc).isoformat(),
                ),
            )
            connection.commit()
            return True, new_spent, new_searches

    def current(self) -> int:
        """Return units counted for the current Pacific calendar date."""
        if not self.database_path.exists():
            return 0
        day = self._now().astimezone(YOUTUBE_DAILY_QUOTA).date().isoformat()
        try:
            with closing(sqlite3.connect(self.database_path)) as connection:
                row = connection.execute(
                    "SELECT payload FROM trend_cache WHERE provider=? AND normalized_term=? "
                    "AND geo=? AND language=? AND timeframe=?",
                    (LEDGER_PROVIDER, LEDGER_TERM, LEDGER_GEO, LEDGER_LANGUAGE, LEDGER_TIMEFRAME),
                ).fetchone()
            payload = json.loads(row[0]) if row else {}
            return int(payload.get("units", 0)) if payload.get("date") == day else 0
        except (sqlite3.Error, OSError, TypeError, ValueError):
            return 0

    def current_search_calls(self) -> int:
        """Return search.list calls counted for the current Pacific date."""
        if not self.database_path.exists():
            return 0
        day = self._now().astimezone(YOUTUBE_DAILY_QUOTA).date().isoformat()
        try:
            with closing(sqlite3.connect(self.database_path)) as connection:
                row = connection.execute(
                    "SELECT payload FROM trend_cache WHERE provider=? AND normalized_term=? "
                    "AND geo=? AND language=? AND timeframe=?",
                    (LEDGER_PROVIDER, LEDGER_TERM, LEDGER_GEO, LEDGER_LANGUAGE, LEDGER_TIMEFRAME),
                ).fetchone()
            payload = json.loads(row[0]) if row else {}
            return int(payload.get("search_calls", 0)) if payload.get("date") == day else 0
        except (sqlite3.Error, OSError, TypeError, ValueError):
            return 0


class YouTubeTrendProvider:
    """Estimate term attention using recent/baseline YouTube search windows."""

    name = "youtube"

    def __init__(
        self,
        database_path: Path,
        api_key: str | None = None,
        max_requests_per_run: int = 60,
        max_units_per_run: int = 40,
        max_units_per_day: int = 80,
        max_search_calls_per_day: int = 100,
        baseline_days: int = 90,
        min_request_interval_sec: float = 0.2,
        timeout_sec: float = 10.0,
        max_consecutive_failures: int = 3,
        cache: TrendCache | None = None,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.database_path = database_path
        self.api_key = api_key
        self.max_requests_per_run = max(0, max_requests_per_run)
        self.max_units_per_run = max(0, max_units_per_run)
        self.max_units_per_day = max(0, max_units_per_day)
        self.max_search_calls_per_day = max(0, max_search_calls_per_day)
        self.baseline_days = max(1, baseline_days)
        self.min_request_interval_sec = max(0.0, min_request_interval_sec)
        self.timeout_sec = max(0.1, timeout_sec)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.cache = cache
        self.client = client or httpx.Client(timeout=self.timeout_sec)
        self._owns_client = client is None
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep or time.sleep
        self._monotonic = monotonic or time.monotonic
        self._rate_limiter = RequestRateLimiter(
            self.min_request_interval_sec, sleep=self._sleep, monotonic=self._monotonic,
        )
        self._ledger = YouTubeQuotaLedger(database_path, now=self._now)
        self._last_request_at: float | None = None
        self.requests_made = 0
        self.units_spent = 0
        self.daily_units_spent = self._ledger.current()
        self.daily_search_calls_spent = self._ledger.current_search_calls()
        self.consecutive_failures = 0
        self.warnings: list[str] = []
        self.skipped_terms: list[str] = []
        self._stopped_for_quota = False

    def close(self) -> None:
        """Close an internally-created HTTP client."""
        if self._owns_client:
            self.client.close()

    def lookup(
        self,
        terms: list[str],
        geo: str,
        language: str,
        timeframe: str,
        cancel_event: Event | None = None,
        on_progress: Callable[[int, int, bool, int], None] | None = None,
    ) -> list[TrendSignal]:
        """Return cached attention estimates and honor both quota and request caps."""
        recent_days = _timeframe_days(timeframe)
        now = self._now().astimezone(timezone.utc)
        self.warnings = []
        self.skipped_terms = []
        if not terms:
            return []
        results: dict[str, TrendSignal] = {}
        cached_keys: set[str] = set()
        pending = []
        for term in terms:
            check_cancelled(cancel_event)
            cached = self.cache.get(self.name, term, geo, language, timeframe, now=now) if self.cache else None
            if cached is None:
                pending.append(term)
            else:
                results[term.casefold()] = cached.model_copy(update={"term": term})
                cached_keys.add(term.casefold())
        if on_progress:
            for index, term in enumerate(terms):
                if term.casefold() in cached_keys:
                    on_progress(index + 1, len(terms), True, self.requests_made)
        if not pending:
            return [results[term.casefold()] for term in terms]

        api_key = self.api_key or resolve_youtube_api_key()
        if not api_key:
            self._warn("YouTube trend lookup requires YOUTUBE_API_KEY or a saved YouTube credential in Settings.")
            for term in pending:
                results[term.casefold()] = self._error_signal(
                    term, geo, language, timeframe, "missing_api_key", now,
                )
            return [results.get(term.casefold()) or self._error_signal(
                term, geo, language, timeframe, "provider_unavailable", now
            ) for term in terms]

        for index, term in enumerate(pending):
            check_cancelled(cancel_event)
            if self._stopped_for_quota:
                self._skip_remaining(pending[index:], results, geo, language, timeframe, now, "quota_exceeded")
                break
            try:
                recent_start = now - timedelta(days=recent_days)
                baseline_start = recent_start - timedelta(days=self.baseline_days)
                recent_search = self._search(term, recent_start, now, geo, language, api_key, cancel_event)
                baseline_search = self._search(term, baseline_start, recent_start, geo, language, api_key, cancel_event)
                ids = _video_ids(recent_search) + _video_ids(baseline_search)
                unique_ids = list(dict.fromkeys(ids))
                stats = self._video_stats(unique_ids, api_key, cancel_event) if unique_ids else {}
                recent_view_sum = sum(stats.get(identifier, 0) for identifier in _video_ids(recent_search))
                baseline_view_sum = sum(stats.get(identifier, 0) for identifier in _video_ids(baseline_search))
                recent_count = _approximate_count(recent_search)
                baseline_count = _approximate_count(baseline_search)
                value, formula = score_youtube_attention(
                    recent_count, recent_view_sum, recent_days,
                    baseline_count, baseline_view_sum, self.baseline_days,
                )
                signal = TrendSignal(
                    term=term,
                    provider=self.name,
                    geo=geo,
                    language=language,
                    timeframe=timeframe,
                    value_0_100=value,
                    raw={
                        "recent_total_results_approx": recent_count,
                        "baseline_total_results_approx": baseline_count,
                        "recent_returned_video_count": len(_video_ids(recent_search)),
                        "baseline_returned_video_count": len(_video_ids(baseline_search)),
                        "recent_aggregate_views_sampled": recent_view_sum,
                        "baseline_aggregate_views_sampled": baseline_view_sum,
                        "recent_window_days": recent_days,
                        "baseline_window_days": self.baseline_days,
                        "quota_units_spent": self.units_spent,
                        **formula,
                    },
                    fetched_at=now,
                    ok=True,
                )
                results[term.casefold()] = signal
                self.consecutive_failures = 0
                if self.cache:
                    self.cache.set(signal, language)
            except _QuotaExceeded as error:
                self._stopped_for_quota = True
                self._warn(
                    f"YouTube API quota exceeded; stopped lookup for this run: {error}. "
                    f"Skipped terms: {', '.join(pending[index:])}"
                )
                self._skip_remaining(pending[index:], results, geo, language, timeframe, now, "quota_exceeded")
                break
            except (_RunCapReached, _DailyCapReached, _SearchDailyCapReached) as error:
                self._warn(f"{error}; skipped {len(pending[index:])} term(s): {', '.join(pending[index:])}")
                self.skipped_terms.extend(pending[index:])
                for skipped in pending[index:]:
                    results[skipped.casefold()] = self._error_signal(
                        skipped, geo, language, timeframe, str(error), now,
                    )
                break
            except Exception as error:
                check_cancelled(cancel_event)
                self.consecutive_failures += 1
                self._warn(f"YouTube lookup failed for term '{term}': {_redact(str(error), api_key)}")
                results[term.casefold()] = self._error_signal(term, geo, language, timeframe, "provider_error", now)
                if self.consecutive_failures >= self.max_consecutive_failures:
                    self._stopped_for_quota = True
                    remaining = pending[index + 1:]
                    if remaining:
                        self._warn(f"YouTube circuit breaker opened; skipped terms: {', '.join(remaining)}")
                        self._skip_remaining(remaining, results, geo, language, timeframe, now, "circuit_breaker_open")
                    break
            if on_progress:
                original_index = next(i for i, requested in enumerate(terms) if requested.casefold() == term.casefold())
                on_progress(original_index + 1, len(terms), False, self.requests_made)
        return [results.get(term.casefold()) or self._error_signal(
            term, geo, language, timeframe, "provider_unavailable", now
        ) for term in terms]

    def _search(
        self, term: str, start: datetime, end: datetime, geo: str, language: str,
        api_key: str, cancel_event: Event | None,
    ) -> dict[str, Any]:
        params = {
            "part": "snippet", "q": term, "type": "video", "maxResults": 50,
            "publishedAfter": _api_datetime(start), "publishedBefore": _api_datetime(end),
            "regionCode": geo, "relevanceLanguage": language,
        }
        return self._request(f"{YOUTUBE_API_BASE}/search", params, api_key, cancel_event, search_call=True)

    def _video_stats(
        self, video_ids: list[str], api_key: str, cancel_event: Event | None,
    ) -> dict[str, int]:
        params = {"part": "statistics", "id": ",".join(video_ids[:50])}
        response = self._request(f"{YOUTUBE_API_BASE}/videos", params, api_key, cancel_event)
        return {
            str(item.get("id")): int(item.get("statistics", {}).get("viewCount", 0))
            for item in response.get("items", [])
        }

    def _request(
        self,
        url: str,
        params: dict[str, Any],
        api_key: str,
        cancel_event: Event | None,
        search_call: bool = False,
    ) -> dict[str, Any]:
        for attempt in range(3):
            check_cancelled(cancel_event)
            if self.requests_made >= self.max_requests_per_run:
                raise _RunCapReached("YouTube max_requests_per_run reached")
            if self.units_spent + 1 > self.max_units_per_run:
                raise _RunCapReached("YouTube max_units_per_run reached")
            self._rate_limiter.wait(self._last_request_at, cancel_event)
            check_cancelled(cancel_event)
            reserved, daily_spent, daily_search_calls = self._ledger.reserve(
                1, self.max_units_per_day,
                search_calls=1 if search_call else 0,
                search_daily_cap=self.max_search_calls_per_day,
            )
            self.daily_units_spent = daily_spent
            self.daily_search_calls_spent = daily_search_calls
            if not reserved:
                if search_call and daily_search_calls >= self.max_search_calls_per_day:
                    raise _SearchDailyCapReached(
                        f"YouTube daily search.list cap reached "
                        f"({daily_search_calls}/{self.max_search_calls_per_day})"
                    )
                raise _DailyCapReached(f"YouTube daily unit cap reached ({daily_spent}/{self.max_units_per_day})")
            self.units_spent += 1
            self.requests_made += 1
            try:
                response = self.client.get(url, params={**params, "key": api_key}, timeout=self.timeout_sec)
            except httpx.HTTPError as error:
                self._last_request_at = self._monotonic()
                if attempt < 2 and _is_rate_limit(error):
                    self._sleep_retry(2 ** attempt, cancel_event)
                    continue
                raise ProviderError(_redact(str(error), api_key)) from error
            self._last_request_at = self._monotonic()
            try:
                payload = response.json()
            except (ValueError, TypeError):
                payload = {}
            if response.status_code >= 400:
                reason, message = _api_error(payload)
                if reason in {"quotaExceeded", "dailyLimitExceeded", "dailyLimitExceededUnreg"}:
                    raise _QuotaExceeded(message or reason)
                if response.status_code == 429 and attempt < 2:
                    self._sleep_retry(2 ** attempt, cancel_event)
                    continue
                raise ProviderError(f"YouTube API HTTP {response.status_code}: {message or reason or 'request failed'}")
            error = payload.get("error") if isinstance(payload, dict) else None
            if error:
                reason, message = _api_error(payload)
                if reason in {"quotaExceeded", "dailyLimitExceeded", "dailyLimitExceededUnreg"}:
                    raise _QuotaExceeded(message or reason)
                raise ProviderError(message or "YouTube API returned an error")
            return payload
        raise RateLimited("YouTube request retries exhausted")

    def _sleep_retry(self, delay: float, cancel_event: Event | None) -> None:
        if cancel_event is not None and cancel_event.wait(delay):
            check_cancelled(cancel_event)
        elif cancel_event is None:
            self._sleep(delay)

    def _skip_remaining(
        self, skipped: list[str], results: dict[str, TrendSignal], geo: str, language: str,
        timeframe: str, now: datetime, reason: str,
    ) -> None:
        self.skipped_terms.extend(term for term in skipped if term not in self.skipped_terms)
        for term in skipped:
            results[term.casefold()] = self._error_signal(term, geo, language, timeframe, reason, now)

    def _warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
            LOGGER.warning(message)

    @staticmethod
    def _error_signal(
        term: str, geo: str, language: str, timeframe: str, error: str, now: datetime,
    ) -> TrendSignal:
        return TrendSignal(
            term=term, provider="youtube", geo=geo, language=language, timeframe=timeframe,
            value_0_100=0, raw={}, fetched_at=now, ok=False, error=error,
        )


class _QuotaExceeded(ProviderError):
    pass


class _RunCapReached(ProviderError):
    pass


class _DailyCapReached(ProviderError):
    pass


class _SearchDailyCapReached(ProviderError):
    pass


class _LedgerError(ProviderError):
    pass


def _timeframe_days(timeframe: str) -> int:
    if timeframe == "24h":
        return 1
    if timeframe.endswith("d") and timeframe[:-1].isdigit() and int(timeframe[:-1]) > 0:
        return int(timeframe[:-1])
    raise ValueError("YouTube timeframe must be 24h or a positive day count such as 7d")


def _api_datetime(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _video_ids(payload: dict[str, Any]) -> list[str]:
    return [
        str(item.get("id", {}).get("videoId"))
        for item in payload.get("items", [])
        if item.get("id", {}).get("videoId")
    ]


def _approximate_count(payload: dict[str, Any]) -> int:
    value = payload.get("pageInfo", {}).get("totalResults")
    return max(0, int(value)) if value is not None else len(payload.get("items", []))


def _api_error(payload: dict[str, Any]) -> tuple[str, str]:
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    message = str(error.get("message", ""))
    errors = error.get("errors", [])
    reason = str(errors[0].get("reason", "")) if errors else ""
    if not reason:
        reason = str(error.get("status", ""))
    return reason, message


def _is_rate_limit(error: Exception) -> bool:
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) == 429 or "429" in str(error)


def _redact(text: str, api_key: str) -> str:
    return text.replace(api_key, "[redacted]") if api_key else text


def _log_level(rate_per_day: float, reference: float) -> float:
    return min(100.0, 100.0 * math.log1p(max(0.0, rate_per_day)) / math.log1p(reference))


def _surge_score(ratio: float) -> float:
    return min(100.0, max(0.0, (ratio - 1.0) / (FORMULA["surge_full_score_ratio"] - 1.0) * 100.0))