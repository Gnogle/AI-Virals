"""Signal provider protocol and registry."""

from __future__ import annotations

from threading import Event
from typing import Any, Protocol

from clipfinder.models import SignalTrack


class SignalContext(Protocol):
    metadata: Any
    source: str
    duration: float
    settings: dict[str, Any]
    grid_sec: float
    cache_dir: Any
    downloader: Any
    on_progress: Any


class SignalProvider(Protocol):
    name: str
    requires: tuple[str, ...]

    def compute(self, context: SignalContext, cancel_event: Event | None) -> list[SignalTrack]: ...


SIGNAL_PROVIDER_REGISTRY: dict[str, type[SignalProvider]] = {}


def register_signal_provider(provider_type: type[SignalProvider]) -> type[SignalProvider]:
    if provider_type.name in SIGNAL_PROVIDER_REGISTRY:
        raise ValueError(f"Duplicate signal provider: {provider_type.name}")
    SIGNAL_PROVIDER_REGISTRY[provider_type.name] = provider_type
    return provider_type


def create_signal_provider(name: str) -> SignalProvider:
    try:
        provider_type = SIGNAL_PROVIDER_REGISTRY[name]
    except KeyError as error:
        raise ValueError(f"Unknown signal provider: {name}") from error
    return provider_type()