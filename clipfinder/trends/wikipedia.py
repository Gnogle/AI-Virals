"""Wikipedia search and Pageviews popularity provider.

Wikipedia ignores geo; ``language`` selects the edition (for example, ``en``
uses en.wikipedia.org). The score is 60% surge and 40% popularity: surge maps
1x baseline to 0 and 3x or more to 100; popularity is logarithmic, reaching
100 at approximately 100,000 mean daily views.
"""

from __future__ import annotations

import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from threading import Event
from typing import Any, Callable
from urllib.parse import quote

import httpx

from clipfinder.progress import check_cancelled
from clipfinder.trends.base import ProviderError, RateLimited, RequestRateLimiter, TrendSignal
from clipfinder.trends.cache import TrendCache
from clipfinder.trends.terms import normalize_term

LOGGER = logging.getLogger(__name__)
USER_AGENT_PLACEHOLDER = "REPLACE_WITH_CONTACT"
FORMULA = {
    "surge_weight": 0.6,
    "popularity_weight": 0.4,
    "baseline_floor": 1.0,
    "surge_cap": 3.0,
    "popularity_reference": 100_000.0,
}
_TIMEFRAME = re.compile(r"^(\d+)d$")


class WikipediaTrendProvider:
    """Look up daily pageviews using Wikipedia and Wikimedia REST APIs."""

    name = "wikipedia"

    def __init__(
        self,
        user_agent: str,
        max_requests_per_run: int = 60,
        baseline_days: int = 90,
        min_request_interval_sec: float = 0.2,
        timeout_sec: float = 8,
        cache: TrendCache | None = None,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
        max_consecutive_failures: int = 3,
    ) -> None:
        if not user_agent.strip() or USER_AGENT_PLACEHOLDER in user_agent:
            raise ValueError(
                "Set trends.user_agent to an application name and a real contact address "
                "before using Wikipedia trends; replace REPLACE_WITH_CONTACT."
            )
        self.user_agent = user_agent
        self.max_requests_per_run = max(0, max_requests_per_run)
        self.baseline_days = max(1, baseline_days)
        self.min_request_interval_sec = max(0.0, min_request_interval_sec)
        self.timeout_sec = max(0.1, timeout_sec)
        self.cache = cache
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(self.timeout_sec), headers={"User-Agent": user_agent}
        )
        self._owns_client = client is None
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep or time.sleep
        self._rate_limiter = RequestRateLimiter(self.min_request_interval_sec, sleep=self._sleep)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.requests_made = 0
        self._last_request_at: float | None = None
        self.consecutive_failures = 0
        self.warnings: list[str] = []
        self.skipped_terms: list[str] = []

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
        """Return popularity signals, continuing after individual provider errors."""
        days_match = _TIMEFRAME.fullmatch(timeframe)
        if days_match is None or int(days_match.group(1)) < 1:
            raise ValueError("Wikipedia timeframe must use a positive day count, such as 7d")
        results: list[TrendSignal] = []
        self.warnings = []
        self.skipped_terms = []
        for index, term in enumerate(terms):
            check_cancelled(cancel_event)
            cached = self.cache.get(self.name, term, geo, language, timeframe) if self.cache else None
            if cached is not None:
                results.append(cached.model_copy(update={"term": term}))
                if on_progress is not None:
                    on_progress(index + 1, len(terms), True, self.requests_made)
                continue
            try:
                signal = self._lookup_one(term, geo, language, int(days_match.group(1)), timeframe, cancel_event)
            except _RequestBudgetExhausted:
                skipped = terms[index:]
                self.skipped_terms.extend(skipped)
                self._warn(
                    f"Wikipedia request cap reached; skipped {len(skipped)} trend term(s): "
                    f"{', '.join(skipped)}"
                )
                break
            except _ProviderUnavailable as error:
                skipped = terms[index + 1:]
                self.skipped_terms.extend(skipped)
                self._warn(f"Wikipedia is unreachable on the first request; trend lookup stopped: {error}")
                if skipped:
                    self._warn(f"Skipped {len(skipped)} remaining trend term(s): {', '.join(skipped)}")
                results.append(self._error_signal(term, geo, language, timeframe, str(error)))
                break
            except _CircuitBreakerTripped as error:
                skipped = terms[index + 1:]
                self.skipped_terms.extend(skipped)
                self._warn(f"Wikipedia circuit breaker opened after {self.consecutive_failures} consecutive connection errors/timeouts: {error}")
                if skipped:
                    self._warn(f"Skipped {len(skipped)} remaining trend term(s): {', '.join(skipped)}")
                results.append(self._error_signal(term, geo, language, timeframe, str(error)))
                break
            except RateLimited as error:
                self._warn(f"Wikipedia rate-limited term '{term}' after retries; continuing: {error}")
                signal = self._error_signal(term, geo, language, timeframe, str(error))
            except Exception as error:
                check_cancelled(cancel_event)
                self._warn(f"Wikipedia lookup failed for term '{term}'; continuing: {error}")
                signal = self._error_signal(term, geo, language, timeframe, str(error))
            if self.cache:
                self.cache.set(signal, language)
            results.append(signal)
            if on_progress is not None:
                on_progress(index + 1, len(terms), False, self.requests_made)
        no_match_terms = [signal.term for signal in results if signal.error == "no_confident_match"]
        if no_match_terms:
            self._warn(
                f"Wikipedia found no confident article matches for {len(no_match_terms)} term(s): "
                f"{', '.join(no_match_terms)}"
            )
        if self.cache:
            for warning in self.cache.warnings:
                self._warn(warning, log=False)
        return results

    def _warn(self, message: str, log: bool = True) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
            if log:
                LOGGER.warning(message)

    def _lookup_one(
        self,
        term: str,
        geo: str,
        language: str,
        recent_days: int,
        timeframe: str,
        cancel_event: Event | None,
    ) -> TrendSignal:
        search_url = f"https://{language}.wikipedia.org/w/api.php"
        search = self._request(
            search_url,
            {
                "action": "query", "generator": "search", "gsrsearch": term, "gsrlimit": 5,
                "prop": "pageprops", "redirects": 1, "format": "json",
            },
            cancel_event,
        ).json()
        pages = list(search.get("query", {}).get("pages", {}).values())
        page = next((
            item for item in pages
            if "disambiguation" not in item.get("pageprops", {})
            and _confident_title_match(term, str(item.get("title", "")))
        ), None)
        if page is None:
            return self._error_signal(term, geo, language, timeframe, "no_confident_match")

        now = self._now().astimezone(timezone.utc)
        yesterday = now.date() - timedelta(days=1)
        recent_start = yesterday - timedelta(days=recent_days - 1)
        baseline_end = recent_start - timedelta(days=1)
        baseline_start = baseline_end - timedelta(days=self.baseline_days - 1)
        title = quote(str(page["title"]).replace(" ", "_"), safe="_")
        views_url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            f"{language}.wikipedia/all-access/user/{title}/daily/"
            f"{baseline_start:%Y%m%d}/{yesterday:%Y%m%d}"
        )
        payload = self._request(views_url, None, cancel_event).json()
        items = payload.get("items", [])
        baseline_values = [
            int(item.get("views", 0)) for item in items
            if baseline_start.strftime("%Y%m%d") <= str(item.get("timestamp", ""))[:8] <= baseline_end.strftime("%Y%m%d")
        ]
        recent_values = [
            int(item.get("views", 0)) for item in items
            if recent_start.strftime("%Y%m%d") <= str(item.get("timestamp", ""))[:8] <= yesterday.strftime("%Y%m%d")
        ]
        baseline_mean = sum(baseline_values) / max(len(baseline_values), 1)
        recent_mean = sum(recent_values) / max(len(recent_values), 1)
        value = score_pageviews(recent_mean, baseline_mean)
        return TrendSignal(
            term=term, provider=self.name, geo=geo, language=language, timeframe=timeframe,
            value_0_100=value,
            raw={
                "article_title": page.get("title"), "baseline_mean_daily_views": baseline_mean,
                "recent_mean_daily_views": recent_mean, "baseline_days_returned": len(baseline_values),
                "recent_days_returned": len(recent_values),
            },
            fetched_at=now, ok=True,
        )

    def _request(self, url: str, params: dict[str, Any] | None, cancel_event: Event | None) -> httpx.Response:
        """Perform one counted HTTP request with bounded retry/backoff."""
        for attempt in range(4):
            check_cancelled(cancel_event)
            if self.requests_made >= self.max_requests_per_run:
                raise _RequestBudgetExhausted
            self._wait_for_interval(cancel_event)
            self.requests_made += 1
            try:
                response = self.client.get(
                    url, params=params, timeout=self.timeout_sec,
                    headers={"User-Agent": self.user_agent},
                )
            except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as error:
                self.consecutive_failures += 1
                if self.requests_made == 1:
                    raise _ProviderUnavailable(str(error)) from error
                if self.consecutive_failures >= self.max_consecutive_failures:
                    raise _CircuitBreakerTripped(str(error)) from error
                if attempt == 3:
                    raise ProviderError(str(error)) from error
                self._backoff(attempt, None, cancel_event)
                continue
            except httpx.HTTPError as error:
                if attempt == 3:
                    raise ProviderError(str(error)) from error
                self._backoff(attempt, None, cancel_event)
                continue
            self._last_request_at = time.monotonic()
            self.consecutive_failures = 0
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = _retry_after(response.headers.get("Retry-After"))
                if attempt == 3:
                    if response.status_code == 429:
                        raise RateLimited(f"Wikipedia rate limited the request ({response.status_code})", retry_after)
                    raise ProviderError(f"Wikipedia returned HTTP {response.status_code}")
                self._backoff(attempt, retry_after, cancel_event)
                continue
            if response.status_code >= 400:
                raise ProviderError(f"Wikipedia returned HTTP {response.status_code}")
            return response
        raise ProviderError("Wikipedia request retries exhausted")

    def _wait_for_interval(self, cancel_event: Event | None) -> None:
        self._rate_limiter.wait(self._last_request_at, cancel_event)

    def _backoff(self, attempt: int, retry_after: float | None, cancel_event: Event | None) -> None:
        delay = min(2**attempt, 8) if retry_after is None else max(0.0, retry_after)
        if cancel_event is not None and cancel_event.wait(delay):
            check_cancelled(cancel_event)
        elif cancel_event is None and delay:
            self._sleep(delay)

    def _error_signal(self, term: str, geo: str, language: str, timeframe: str, error: str) -> TrendSignal:
        return TrendSignal(
            term=term, provider=self.name, geo=geo, language=language, timeframe=timeframe,
            value_0_100=0, raw={}, fetched_at=self._now(), ok=False, error=error,
        )


class _RequestBudgetExhausted(RuntimeError):
    """Internal control flow for a gracefully exhausted request budget."""


class _ProviderUnavailable(ProviderError):
    """The first actual HTTP request could not connect or timed out."""


class _CircuitBreakerTripped(ProviderError):
    """Consecutive connection errors exceeded the per-run threshold."""


def score_pageviews(recent_mean: float, baseline_mean: float) -> float:
    """Combine normalized surge and log popularity into a bounded 0-100 signal."""
    surge_ratio = max(0.0, recent_mean) / max(baseline_mean, FORMULA["baseline_floor"])
    surge = min(100.0, max(0.0, (surge_ratio - 1.0) / (FORMULA["surge_cap"] - 1.0) * 100.0))
    popularity = min(
        100.0,
        max(0.0, 100.0 * math.log10(max(recent_mean, 1.0) / 1.0) / math.log10(FORMULA["popularity_reference"])),
    )
    return round(FORMULA["surge_weight"] * surge + FORMULA["popularity_weight"] * popularity, 2)


def _confident_title_match(term: str, title: str) -> bool:
    """Reject search results whose normalized title is not a plausible match."""
    normalized_term = normalize_term(term)
    normalized_title = normalize_term(title)
    if not normalized_term or not normalized_title:
        return False
    if re.search(rf"(?<![\w]){re.escape(normalized_term)}(?![\w])", normalized_title):
        return True
    term_tokens = set(normalized_term.split())
    title_tokens = set(normalized_title.split())
    overlap = len(term_tokens & title_tokens) / max(len(term_tokens), 1)
    return overlap >= 0.5 or SequenceMatcher(None, normalized_term, normalized_title).ratio() >= 0.72


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None