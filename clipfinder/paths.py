"""Application paths that work from source checkouts and frozen bundles."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def remove_stale_updater() -> bool:
    """Delete a leftover updater executable beside a frozen application."""
    if not getattr(sys, "frozen", False):
        return False
    updater = Path(sys.executable).resolve().parent / "ClipFinderUpdater.exe"
    try:
        updater.unlink(missing_ok=True)
    except OSError:
        LOGGER.warning("Could not remove leftover updater executable at %s", updater, exc_info=True)
        return False
    return True


def application_bin_dir() -> Path:
    """Return the app's bin directory, including PyInstaller's onedir data path."""
    if getattr(sys, "frozen", False):
        adjacent_bin = Path(sys.executable).resolve().parent / "bin"
        if adjacent_bin.is_dir():
            return adjacent_bin
        bundle_root = getattr(sys, "_MEIPASS", None)
        bundled_bin = Path(bundle_root) / "bin" if bundle_root else None
        if bundled_bin is not None and bundled_bin.is_dir():
            return bundled_bin
        return adjacent_bin
    return Path(__file__).resolve().parent.parent / "bin"


def application_model_dir() -> Path:
    """Return a writable per-user directory for optional downloaded models."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return root / "ClipFinder" / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "ClipFinder" / "models"
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "clipfinder" / "models"


def application_resource_path(name: str) -> Path:
    """Resolve a bundled resource or its source-checkout equivalent."""
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root) / name
        return Path(sys.executable).resolve().parent / "_internal" / name
    return Path(__file__).resolve().parent.parent / name