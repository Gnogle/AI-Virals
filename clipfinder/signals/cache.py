"""Versioned per-video aggregate signal cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

from clipfinder.models import SignalTrack
from clipfinder.warnings import make_stage_warning

LOGGER = logging.getLogger(__name__)
SIGNAL_CACHE_SCHEMA = 2


class SignalCache:
    """Persist only normalized track aggregates, never source chat content."""

    def __init__(self, path: Path, video_id: str, source_fingerprint: str) -> None:
        self.path = path
        self.video_id = video_id
        self.source_fingerprint = source_fingerprint
        self.warnings: list[dict[str, str]] = []
        self._payload: dict[str, Any] | None = None

    @staticmethod
    def signature(provider: str, settings: dict[str, Any], video_id: str, fingerprint: str) -> str:
        payload = {
            "schema": SIGNAL_CACHE_SCHEMA,
            "provider": provider,
            "settings": settings,
            "video_id": video_id,
            "source_fingerprint": fingerprint,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def load(self, provider: str, signature: str) -> list[SignalTrack] | None:
        payload = self._read()
        if payload is None:
            return None
        entry = payload.get("providers", {}).get(provider)
        if not isinstance(entry, dict):
            return None
        if entry.get("signature") != signature:
            self.warnings.append(make_stage_warning("signals", f"Cached {provider} track is stale; rebuilding."))
            return None
        try:
            tracks = [SignalTrack.model_validate(item) for item in entry.get("tracks", [])]
        except Exception as error:
            self.warnings.append(make_stage_warning("signals", f"Cached {provider} track is invalid; rebuilding: {error}"))
            return None
        return tracks

    def load_warnings(self, provider: str) -> list[dict[str, str]]:
        payload = self._read()
        if payload is None:
            return []
        entry = payload.get("providers", {}).get(provider, {})
        if not isinstance(entry, dict) or not isinstance(entry.get("warnings", []), list):
            return []
        return [
            {"stage": str(item.get("stage", "signals")),
             "level": str(item.get("level", "warning")),
             "message": str(item.get("message", ""))}
            for item in entry.get("warnings", [])
            if isinstance(item, dict) and item.get("level") in {"info", "warning"}
        ]

    def store(
        self,
        provider: str,
        signature: str,
        tracks: list[SignalTrack],
        warnings: list[dict[str, str]] | None = None,
    ) -> None:
        payload = self._read(silent=True) or {
            "schema_version": SIGNAL_CACHE_SCHEMA,
            "video_id": self.video_id,
            "source_fingerprint": self.source_fingerprint,
            "providers": {},
        }
        payload["schema_version"] = SIGNAL_CACHE_SCHEMA
        payload["video_id"] = self.video_id
        payload["source_fingerprint"] = self.source_fingerprint
        payload.setdefault("providers", {})[provider] = {
            "signature": signature,
            "tracks": [track.model_dump(mode="json") for track in tracks],
            "warnings": warnings or [],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, self.path)
            self._payload = payload
        except OSError as error:
            temporary.unlink(missing_ok=True)
            self.warnings.append(make_stage_warning("signals", f"Could not save signals.json: {error}"))

    def _read(self, silent: bool = False) -> dict[str, Any] | None:
        if self._payload is not None:
            return self._payload
        if not self.path.is_file():
            return None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != SIGNAL_CACHE_SCHEMA:
                raise ValueError("unsupported signal cache schema")
            if payload.get("video_id") != self.video_id:
                raise ValueError("cached video ID does not match")
            if payload.get("source_fingerprint") != self.source_fingerprint:
                raise ValueError("source fingerprint changed")
            if not isinstance(payload.get("providers"), dict):
                raise ValueError("provider cache map is invalid")
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            if not silent:
                message = f"Signal cache is invalid; rebuilding: {error}"
                self.warnings.append(make_stage_warning("signals", message))
                LOGGER.warning(message)
            return None
        self._payload = payload
        return payload