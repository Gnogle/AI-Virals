"""SQLite time-to-live cache for trend signals."""

from __future__ import annotations

import sqlite3
import logging
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from clipfinder.storage import ClipStorage
from clipfinder.trends.base import TrendSignal
from clipfinder.trends.terms import normalize_term

LOGGER = logging.getLogger(__name__)


class TrendCache:
    """Store provider signals under their complete lookup context."""

    def __init__(self, database_path: Path, ttl_hours: float = 24, negative_ttl_hours: float = 6):
        self.database_path = database_path
        self.ttl_hours = max(0.0, ttl_hours)
        self.negative_ttl_hours = max(0.0, negative_ttl_hours)
        self.enabled = True
        self.warnings: list[str] = []

    def get(
        self,
        provider: str,
        term: str,
        geo: str,
        language: str,
        timeframe: str,
        now: datetime | None = None,
        provider_key: str | None = None,
    ) -> TrendSignal | None:
        """Return a cached signal when its positive or negative TTL is valid."""
        if not self.enabled or not self.database_path.exists():
            return None
        try:
            with closing(sqlite3.connect(self.database_path)) as connection:
                with connection:
                    ClipStorage._initialize(connection)
                    row = connection.execute(
                        "SELECT payload FROM trend_cache WHERE provider=? AND normalized_term=? "
                        "AND geo=? AND language=? AND timeframe=?",
                        (provider_key or provider, normalize_term(term), geo, language, timeframe),
                    ).fetchone()
                    if row is None:
                        return None
                    signal = TrendSignal.model_validate_json(row[0])
                    current = now or datetime.now(timezone.utc)
                    fetched_at = _utc(signal.fetched_at)
                    ttl = self.ttl_hours if signal.ok else self.negative_ttl_hours
                    if current - fetched_at >= timedelta(hours=ttl):
                        connection.execute(
                            "DELETE FROM trend_cache WHERE provider=? AND normalized_term=? "
                            "AND geo=? AND language=? AND timeframe=?",
                            (provider_key or provider, normalize_term(term), geo, language, timeframe),
                        )
                        return None
                    return signal
        except (sqlite3.Error, OSError, ValueError) as error:
            self._disable(error)
            return None

    def set(
        self, signal: TrendSignal, language: str = "en", provider_key: str | None = None,
    ) -> None:
        """Persist successful signals and no-confident-match negatives only."""
        if not self.enabled or (not signal.ok and signal.error != "no_confident_match"):
            return
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.database_path)) as connection:
                with connection:
                    ClipStorage._initialize(connection)
                    connection.execute(
                        "INSERT INTO trend_cache(provider, normalized_term, geo, language, timeframe, payload, fetched_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(provider, normalized_term, geo, language, timeframe) "
                        "DO UPDATE SET payload=excluded.payload, fetched_at=excluded.fetched_at",
                        (
                            provider_key or signal.provider, normalize_term(signal.term), signal.geo, language,
                            signal.timeframe, signal.model_dump_json(), _utc(signal.fetched_at).isoformat(),
                        ),
                    )
        except (sqlite3.Error, OSError, ValueError) as error:
            self._disable(error)

    def _disable(self, error: Exception) -> None:
        """Disable cache use after a database fault, preserving provider lookups."""
        self.enabled = False
        warning = f"Trend cache disabled for this run after a database error: {error}"
        if warning not in self.warnings:
            self.warnings.append(warning)
            LOGGER.warning(warning)


def _utc(value: datetime) -> datetime:
    """Normalize naive and aware datetimes for TTL comparisons."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)