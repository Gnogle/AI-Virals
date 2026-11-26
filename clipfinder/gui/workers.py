"""Qt worker objects for long-running application operations."""

from __future__ import annotations

import logging
import traceback
from threading import Event
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal, Slot

from clipfinder.pipeline import run_analysis

LOGGER = logging.getLogger(__name__)


class AnalysisWorker(QObject):
    """Run shared analysis outside the UI thread and expose Qt-only signals."""

    progress = Signal(str, int, str)
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str, str)

    def __init__(self, config: dict[str, Any], cancel_event: Event | None = None) -> None:
        super().__init__()
        self.config = config
        self.cancel_event = cancel_event or Event()

    @Slot()
    def run(self) -> None:
        """Execute the pipeline and emit the terminal result or error."""
        try:
            result = run_analysis(self.config, on_progress=self._on_progress, cancel_event=self.cancel_event)
        except Exception as error:
            LOGGER.exception("Analysis worker failed")
            self.failed.emit(str(error), traceback.format_exc())
        else:
            self.finished.emit(result)

    def _on_progress(self, stage: str, percent: int, message: str) -> None:
        self.progress.emit(stage, percent, message)
        self.log.emit(f"[{stage}] {message}")


class CallableWorker(QObject):
    """Execute an auxiliary slow operation off the UI thread."""

    progress = Signal(int, str)
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str, str)

    def __init__(self, function: Callable[..., Any], with_progress: bool = False) -> None:
        super().__init__()
        self.function = function
        self.with_progress = with_progress

    @Slot()
    def run(self) -> None:
        try:
            result = self.function(self.progress.emit) if self.with_progress else self.function()
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
        else:
            self.finished.emit(result)