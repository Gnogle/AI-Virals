"""Optional Google Trends adapter using the unofficial ``pytrends`` library.

The score is 60% recent relative search level and 40% recent surge. Relative
level is the mean of the latest half of the non-partial daily observations,
clamped to 0..100. Surge maps a recent/earlier-half ratio of 1x to 0 and 3x
or more to 100. An anchor keyword is included in every batch and the current
batch is rescaled by ``first_batch_anchor_mean / current_anchor_mean`` before
scoring. These values remain comparative estimates, not search-volume counts.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from threading import Event
from typing import Any

from clipfinder.progress import check_cancelled
from clipfinder.trends.base import ProviderError, RequestRateLimiter, TrendSignal
from clipfinder.trends.cache import TrendCache
from clipfinder.trends.terms import normalize_term

LOGGER = logging.getLogger(__name__)
MAX_TERMS_PER_BATCH = 5
TERMS_PER_BATCH_EXCLUDING_ANCHOR = MAX_TERMS_PER_BATCH - 1
FORMULA = {
    "recent_level_weight": 0.6,
    "surge_weight": 0.4,
    "surge_baseline_floor": 0.5,
    "surge_full_score_ratio": 3.0,
}
TIMEFRAME_MAP = {
    "24h": "now 1-d",
    "1d": "now 1-d",
    "7d": "now 7-d",
    "30d": "today 1-m",
    "90d": "today 3-m",
}
_DAYS_TIMEFRAME = re.compile(r"^(\d+)d$")
_RETRY_DELAYS = (1.0, 2.0)


def map_google_timeframe(timeframe: str) -> str:
    """Map Clip Finder periods to pytrends' documented timeframe syntax."""
    if timeframe in TIMEFRAME_MAP:
        return TIMEFRAME_MAP[timeframe]
    match = _DAYS_TIMEFRAME.fullmatch(timeframe)
    if match and int(match.group(1)) > 0:
        days = int(match.group(1))
        if days == 30:
            return "today 1-m"
        if days == 90:
            return "today 3-m"
        return f"now {days}-d"
    raise ValueError("Google Trends timeframe must be 24h, 7d, 30d, or 90d")


def build_google_batches(terms: list[str], anchor_term: str) -> list[list[str]]:
    """Return stable batches of at most four phrases plus one shared anchor."""
    anchor = anchor_term.strip()
    if not anchor:
        raise ValueError("trends.google_anchor_term cannot be blank")
    unique: list[str] = []
    seen = {normalize_term(anchor)}
    for term in terms:
        text = str(term).strip()
        normalized = normalize_term(text)
        if text and normalized not in seen:
            unique.append(text)
            seen.add(normalized)
    return [[anchor, *unique[index:index + TERMS_PER_BATCH_EXCLUDING_ANCHOR]]
            for index in range(0, len(unique), TERMS_PER_BATCH_EXCLUDING_ANCHOR)]


def score_google_series(values: list[float]) -> tuple[float, dict[str, Any]]:
    """Score recent level/surge and return auditable formula inputs.

    The last half is the recent interval and the first half is its baseline.
    Relative levels are already on Google's 0..100 within-request scale.
    """
    clean = [float(value) for value in values if math.isfinite(float(value)) and float(value) >= 0]
    if not clean or not any(clean):
        return 0.0, {"all_zero": True, "recent_level": 0.0, "baseline_level": 0.0, "surge_ratio": 0.0}
    split = max(1, len(clean) // 2)
    baseline = clean[:split]
    recent = clean[split:] or clean[-1:]
    baseline_level = sum(baseline) / len(baseline)
    recent_level = sum(recent) / len(recent)
    surge_ratio = recent_level / max(baseline_level, FORMULA["surge_baseline_floor"])
    surge_score = min(
        100.0,
        max(0.0, (surge_ratio - 1.0) / (FORMULA["surge_full_score_ratio"] - 1.0) * 100.0),
    )
    level_score = min(100.0, recent_level)
    value = FORMULA["recent_level_weight"] * level_score + FORMULA["surge_weight"] * surge_score
    return round(min(100.0, max(0.0, value)), 2), {
        "all_zero": False,
        "recent_level": round(recent_level, 4),
        "baseline_level": round(baseline_level, 4),
        "surge_ratio": round(surge_ratio, 4),
        "level_score": round(level_score, 4),
        "surge_score": round(surge_score, 4),
    }


class GoogleTrendsProvider:
    """Fetch relative interest series through lazily imported pytrends."""

    name = "google_trends"

    def __init__(
        self,
        anchor_term: str = "YouTube",
        max_requests_per_run: int = 60,
        min_request_interval_sec: float = 2.0,
        timeout_sec: float = 15.0,
        max_consecutive_failures: int = 3,
        cache: TrendCache | None = None,
        client: Any = None,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if not anchor_term.strip():
            raise ValueError("trends.google_anchor_term cannot be blank")
        self.anchor_term = anchor_term.strip()
        self.cache = cache
        self.client = client
        self._owns_client = client is None
        self.max_requests_per_run = max(0, max_requests_per_run)
        self.min_request_interval_sec = max(2.0, min_request_interval_sec)
        self.timeout_sec = max(0.1, timeout_sec)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self._sleep = sleep or time.sleep
        self._monotonic = monotonic or time.monotonic
        self._rate_limiter = RequestRateLimiter(
            self.min_request_interval_sec, sleep=self._sleep, monotonic=self._monotonic,
        )
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._last_request_at: float | None = None
        self.requests_made = 0
        self.consecutive_failures = 0
        self.warnings: list[str] = []
        self.skipped_terms: list[str] = []

    @property
    def cache_provider(self) -> str:
        """Include the anchor in the signal-cache identity."""
        return f"{self.name}:{normalize_term(self.anchor_term)}"

    def close(self) -> None:
        """Close the pytrends session when this provider created it."""
        if self._owns_client and self.client is not None:
            session = getattr(self.client, "_session", None) or getattr(self.client, "session", None)
            close = getattr(session, "close", None)
            if callable(close):
                close()

    def lookup(
        self,
        terms: list[str],
        geo: str,
        language: str,
        timeframe: str,
        cancel_event: Event | None = None,
        on_progress: Callable[[int, int, bool, int], None] | None = None,
    ) -> list[TrendSignal]:
        """Return cached or anchor-rescaled Google Trends signals."""
        mapped_timeframe = map_google_timeframe(timeframe)
        self.warnings = []
        self.skipped_terms = []
        if not terms:
            return []
        now = self._now()
        results: dict[str, TrendSignal] = {}
        pending: list[str] = []
        cached_terms: set[str] = set()
        for term in terms:
            check_cancelled(cancel_event)
            cached = self.cache.get(self.cache_provider, term, geo, language, timeframe) if self.cache else None
            if cached is not None:
                results[normalize_term(term)] = cached.model_copy(update={"term": term})
                cached_terms.add(normalize_term(term))
            else:
                pending.append(term)
        if on_progress:
            for index, term in enumerate(terms):
                if normalize_term(term) in cached_terms:
                    on_progress(index + 1, len(terms), True, self.requests_made)

        if not pending:
            return [results[normalize_term(term)] for term in terms]
        try:
            client = self._get_client(language, geo, cancel_event)
        except _RequestBudgetExhausted:
            self.skipped_terms.extend(pending)
            self._warn(
                f"Google Trends request cap reached; skipped {len(pending)} term(s): {', '.join(pending)}"
            )
            for term in pending:
                results[normalize_term(term)] = self._error_signal(
                    term, geo, language, timeframe, "request_cap_exceeded", now,
                )
            return [results.get(normalize_term(term)) or self._error_signal(
                term, geo, language, timeframe, "provider_unavailable", now
            ) for term in terms]
        except _GoogleBlocked as error:
            self._warn("Google Trends blocked this lookup; blocked by Google, try again later.")
            LOGGER.debug("Google Trends setup block detail: %s", error)
            self.skipped_terms.extend(pending)
            for term in pending:
                results[normalize_term(term)] = self._error_signal(
                    term, geo, language, timeframe, "google_blocked", now,
                )
            return [results.get(normalize_term(term)) or self._error_signal(
                term, geo, language, timeframe, "provider_unavailable", now
            ) for term in terms]
        except Exception as error:
            self.consecutive_failures += 1
            self._warn(f"Google Trends client setup failed: {error}")
            self.skipped_terms.extend(pending)
            error_code = (
                "missing_optional_dependency"
                if "optional pytrends package" in str(error)
                else "provider_error"
            )
            for term in pending:
                results[normalize_term(term)] = self._error_signal(
                    term, geo, language, timeframe, error_code, now,
                )
            return [results.get(normalize_term(term)) or self._error_signal(
                term, geo, language, timeframe, "provider_unavailable", now
            ) for term in terms]

        batches = build_google_batches(pending, self.anchor_term)
        reference_anchor: float | None = None
        completed = len(cached_terms)
        for batch_index, batch in enumerate(batches):
            check_cancelled(cancel_event)
            user_terms = batch[1:]
            try:
                frame = self._query_batch(client, batch, mapped_timeframe, geo, language, cancel_event)
                anchor_values = _series(frame, self.anchor_term)
                anchor_values = _without_partial(frame, anchor_values)
                anchor_mean = _mean(anchor_values)
                if reference_anchor is None:
                    reference_anchor = anchor_mean
                ratio_valid = anchor_mean > 0 and reference_anchor is not None
                anchor_ratio = reference_anchor / anchor_mean if ratio_valid else 1.0
                for term in user_terms:
                    raw_values = _without_partial(frame, _series(frame, term))
                    adjusted = [min(100.0, value * anchor_ratio) for value in raw_values]
                    value, formula = score_google_series(adjusted)
                    signal = TrendSignal(
                        term=term,
                        provider=self.name,
                        geo=geo,
                        language=language,
                        timeframe=timeframe,
                        value_0_100=value,
                        raw={
                            "anchor_term": self.anchor_term,
                            "anchor_values": anchor_values,
                            "anchor_mean": anchor_mean,
                            "reference_anchor_mean": reference_anchor,
                            "anchor_rescale_ratio": anchor_ratio,
                            "anchor_zero_or_missing": not ratio_valid,
                            "raw_values": raw_values,
                            "rescaled_values": adjusted,
                            "timeframe_query": mapped_timeframe,
                            "partial_points_omitted": _partial_count(frame),
                            **formula,
                        },
                        fetched_at=now,
                        ok=True,
                    )
                    results[normalize_term(term)] = signal
                    if self.cache:
                        self.cache.set(signal, language, provider_key=self.cache_provider)
            except _GoogleBlocked as error:
                self._warn("Google Trends blocked this lookup; blocked by Google, try again later.")
                for term in pending[sum(len(item[1:]) for item in batches[:batch_index]):]:
                    results[normalize_term(term)] = self._error_signal(term, geo, language, timeframe, "google_blocked", now)
                self.skipped_terms.extend(user_terms)
                LOGGER.debug("Google Trends block detail: %s", error)
                break
            except _RequestBudgetExhausted:
                current_index = sum(len(item[1:]) for item in batches[:batch_index])
                skipped = pending[current_index:]
                self.skipped_terms.extend(skipped)
                self._warn(f"Google Trends request cap reached; skipped {len(skipped)} term(s): {', '.join(skipped)}")
                for term in skipped:
                    results[normalize_term(term)] = self._error_signal(term, geo, language, timeframe, "request_cap_exceeded", now)
                break
            except Exception as error:
                self.consecutive_failures += 1
                self._warn(f"Google Trends lookup failed for batch {batch_index + 1}: {error}")
                for term in user_terms:
                    results[normalize_term(term)] = self._error_signal(term, geo, language, timeframe, str(error), now)
                if self.consecutive_failures >= self.max_consecutive_failures:
                    current_index = sum(len(item[1:]) for item in batches[:batch_index + 1])
                    skipped = pending[current_index:]
                    self.skipped_terms.extend(skipped)
                    if skipped:
                        self._warn(f"Google Trends circuit breaker opened; skipped {len(skipped)} term(s): {', '.join(skipped)}")
                    for term in skipped:
                        results[normalize_term(term)] = self._error_signal(term, geo, language, timeframe, "circuit_breaker_open", now)
                    break
            else:
                self.consecutive_failures = 0
            completed += len(user_terms)
            if on_progress:
                for index, term in enumerate(user_terms, start=completed - len(user_terms)):
                    on_progress(index + 1, len(terms), False, self.requests_made)
        return [results.get(normalize_term(term)) or self._error_signal(
            term, geo, language, timeframe, "provider_unavailable", now
        ) for term in terms]

    def _get_client(self, language: str, geo: str, cancel_event: Event | None) -> Any:
        if self.client is None:
            try:
                from pytrends import request as pytrends_request
                from pytrends.request import TrendReq
            except ImportError as error:
                raise ProviderError(
                    "Google Trends requires the optional pytrends package. Install it with: "
                    "pip install 'clip-finder[google-trends]'. The unofficial integration may stop working."
                ) from error
            hl = f"{language}-{geo}" if geo else language
            provider = self

            class MeteredTrendReq(TrendReq):
                def GetGoogleCookie(self):
                    provider._before_http_request(cancel_event)
                    url = f"{pytrends_request.BASE_TRENDS_URL}/explore/?geo={self.hl[-2:]}"
                    request_args = dict(self.requests_args)
                    if "proxies" in request_args:
                        response = pytrends_request.requests.get(
                            url, timeout=self.timeout, **request_args,
                        )
                    else:
                        proxy = {"https": self.proxies[self.proxy_index]} if self.proxies else ""
                        response = pytrends_request.requests.get(
                            url, timeout=self.timeout, proxies=proxy, **request_args,
                        )
                    return {
                        name: value for name, value in response.cookies.items() if name == "NID"
                    }

                def _get_data(self, *args: Any, **kwargs: Any) -> Any:
                    provider._before_http_request()
                    return super()._get_data(*args, **kwargs)

            self._metered_client = True
            for attempt in range(len(_RETRY_DELAYS) + 1):
                check_cancelled(cancel_event)
                try:
                    self.client = MeteredTrendReq(
                        hl=hl,
                        tz=0,
                        timeout=(self.timeout_sec, self.timeout_sec),
                        retries=0,
                        backoff_factor=0,
                    )
                    break
                except _RequestBudgetExhausted:
                    raise
                except Exception as error:
                    if _is_google_block(error):
                        raise _GoogleBlocked(str(error)) from error
                    if _is_rate_limited(error):
                        if attempt < len(_RETRY_DELAYS):
                            self._sleep_retry(_RETRY_DELAYS[attempt], cancel_event)
                            continue
                        raise _GoogleBlocked(str(error)) from error
                    raise
        return self.client

    def _query_batch(
        self,
        client: Any,
        batch: list[str],
        timeframe: str,
        geo: str,
        language: str,
        cancel_event: Event | None,
    ) -> Any:
        for attempt in range(len(_RETRY_DELAYS) + 1):
            check_cancelled(cancel_event)
            try:
                if not getattr(self, "_metered_client", False):
                    self._before_http_request(cancel_event)
                client.build_payload(batch, timeframe=timeframe, geo=geo, cat=0, gprop="")
                if not getattr(self, "_metered_client", False):
                    self._before_http_request(cancel_event)
                frame = client.interest_over_time()
                return frame
            except Exception as error:
                if isinstance(error, _RequestBudgetExhausted):
                    raise
                if _is_google_block(error):
                    raise _GoogleBlocked(str(error)) from error
                if _is_rate_limited(error):
                    if attempt < len(_RETRY_DELAYS):
                        self._sleep_retry(_RETRY_DELAYS[attempt], cancel_event)
                        continue
                    raise _GoogleBlocked(str(error)) from error
                raise
        raise ProviderError("Google Trends retries exhausted")

    def _before_http_request(self, cancel_event: Event | None = None) -> None:
        """Reserve one actual pytrends HTTP operation before it is sent."""
        check_cancelled(cancel_event)
        if self.requests_made >= self.max_requests_per_run:
            raise _RequestBudgetExhausted
        self._rate_limiter.wait(self._last_request_at, cancel_event)
        check_cancelled(cancel_event)
        if self.requests_made >= self.max_requests_per_run:
            raise _RequestBudgetExhausted
        self.requests_made += 1
        self._last_request_at = self._monotonic()

    def _sleep_retry(self, delay: float, cancel_event: Event | None) -> None:
        if cancel_event is not None and cancel_event.wait(delay):
            check_cancelled(cancel_event)
        elif cancel_event is None:
            self._sleep(delay)

    def _warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
            LOGGER.warning(message)

    def _error_signal(
        self, term: str, geo: str, language: str, timeframe: str, error: str, now: datetime,
    ) -> TrendSignal:
        return TrendSignal(
            term=term, provider=self.name, geo=geo, language=language, timeframe=timeframe,
            value_0_100=0, raw={}, fetched_at=now, ok=False, error=error,
        )


class _GoogleBlocked(ProviderError):
    pass


class _RequestBudgetExhausted(ProviderError):
    pass


def _series(frame: Any, column: str) -> list[float]:
    if isinstance(frame, Mapping):
        values = frame.get(column, [])
    else:
        values = frame[column]
        if hasattr(values, "tolist"):
            values = values.tolist()
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 0:
            result.append(number)
    return result


def _without_partial(frame: Any, values: list[float]) -> list[float]:
    partial = _series_any(frame, "isPartial")
    if not partial or len(partial) != len(values):
        return values
    return [value for value, is_partial in zip(values, partial) if not bool(is_partial)]


def _partial_count(frame: Any) -> int:
    return sum(bool(value) for value in _series_any(frame, "isPartial"))


def _series_any(frame: Any, column: str) -> list[Any]:
    if isinstance(frame, Mapping):
        return list(frame.get(column, []))
    values = frame[column]
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _is_rate_limited(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".casefold()
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) == 429 or "429" in text or "too many requests" in text


def _is_google_block(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".casefold()
    return any(token in text for token in ("captcha", "unusual traffic", "automated queries", "blocked"))