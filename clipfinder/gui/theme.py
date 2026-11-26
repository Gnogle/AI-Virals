"""OS-aware theme helpers for the desktop UI."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


def apply_theme(application: QApplication) -> None:
    """Use a restrained Fusion theme that follows the active OS palette."""
    application.setStyle("Fusion")
    palette = application.palette()
    dark = application.styleHints().colorScheme() == Qt.ColorScheme.Dark
    if dark:
        palette.setColor(QPalette.ColorRole.Window, QColor("#202426"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#e6eceb"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#15191a"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#252b2d"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#e6eceb"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#30383a"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#f1f4f3"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#2a9d8f"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    else:
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#237a70"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    application.setPalette(palette)
    application.setStyleSheet(
        "QPushButton { padding: 6px 11px; border-radius: 4px; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 5px; border-radius: 3px; }"
        "QGroupBox { font-weight: 600; margin-top: 10px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
        "QTableView { gridline-color: palette(mid); selection-background-color: palette(highlight); }"
    )