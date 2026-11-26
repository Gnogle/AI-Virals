"""Qt application startup."""

from __future__ import annotations

import multiprocessing
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from clipfinder import __version__
from clipfinder.gui.main_window import MainWindow
from clipfinder.gui.theme import apply_theme
from clipfinder.paths import application_resource_path, remove_stale_updater


def main() -> int:
    """Create and run the Clip Finder Qt application."""
    remove_stale_updater()
    application = QApplication(sys.argv)
    application.setApplicationName("Clip Finder")
    application.setApplicationVersion(__version__)
    application.setOrganizationName("Clip Finder")
    icon = QIcon(str(application_resource_path("favicon.ico")))
    application.setWindowIcon(icon)
    apply_theme(application)
    window = MainWindow()
    window.setWindowIcon(icon)
    window.show()
    QTimer.singleShot(2500, lambda: window._check_for_updates(interactive=False))
    return application.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())