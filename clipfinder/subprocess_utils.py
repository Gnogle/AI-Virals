"""Helpers for launching child processes from windowed applications."""

from __future__ import annotations

import os
import subprocess
import sys


def no_console_options() -> dict[str, int]:
    """Hide child console windows in a windowed Windows application."""
    if os.name == "nt" and sys.stderr is None:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}