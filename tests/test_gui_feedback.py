from __future__ import annotations

import json
import sqlite3
from time import perf_counter
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLineEdit, QMessageBox

from clipfinder.gui.main_window import MainWindow
from clipfinder.gui.widgets.feedback_panel import FeedbackPanel, FeedbackTableModel
from clipfinder.models import Clip, SourceMetadata
from clipfinder.storage import ClipStorage


def make_clip(clip_id: str = "clip-1", start: float = 10) -> Clip:
    return Clip(
        id=clip_id, video_id="video-1", start_seconds=start, end_seconds=start + 20,
        start_hms="00:00:10", end_hms="00:00:30", duration=20, score=80,
        title=clip_id, hook="Hook", reason="Reason", transcript_excerpt="private transcript",
        base_score=75, trend_boost=2, signal_score=82, signal_boost=3,
        signal_evidence={"loudness": 0.8},
    )


def make_window(qtbot, monkeypatch, tmp_path: Path, clips: list[Clip] | None = None) -> MainWindow:
    monkeypatch.setattr("clipfinder.gui.main_window.ClipStorage.list_history", lambda _storage: [])
    window = MainWindow()
    qtbot.addWidget(window)
    window.output_dir = tmp_path
    window.feedback_panel.storage = ClipStorage(tmp_path)
    window.feedback_panel.model.storage = window.feedback_panel.storage
    window._metadata = SourceMetadata(
        video_id="video-1", title="Test", duration=100,
        source_url="https://youtu.be/video-1", extractor_key="Youtube",
    )
    window._config.update({
        "llm_provider": "local", "llm_model": "test-model", "analysis_context": "test context",
    })
    window.model.set_video_duration(100)
    window.model.replace_clips(clips or [make_clip()])
    window._refresh_rating_column()
    window.feedback_panel.refresh()
    window.log_feedback_checkbox.setChecked(True)
    window.table.selectRow(0)
    return window


def test_rating_toggle_latest_state_snapshot_and_disabled_column(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)

    window._rate_selected("good")
    window._rate_selected("good")

    events = ClipStorage(tmp_path).list_feedback()
    assert [event["event_type"] for event in reversed(events)] == ["rate_good", "rate_clear"]
    assert ClipStorage(tmp_path).feedback_ratings("video-1") == {}
    snapshot = events[-1]["snapshot"]
    assert snapshot["base_score"] == 75
    assert snapshot["signal_contributions"] == {"loudness": 0.8}
    assert snapshot["platform"] == "Youtube"
    assert snapshot["llm_model"] == "test-model"
    assert snapshot["analysis_context"] == "test context"
    assert snapshot["rank"] == 1

    window.log_feedback_checkbox.setChecked(False)
    window._rate_selected("bad")
    assert window.table.isColumnHidden(14)
    assert not window.clear_rating_button.isEnabled()
    assert len(ClipStorage(tmp_path).list_feedback()) == 2


def test_clear_rating_button_clears_selected_clip(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    window._rate_selected("good")
    assert window.model.data(window.model.index(0, 14)) == "Good"

    window.clear_rating_button.click()

    assert ClipStorage(tmp_path).feedback_ratings("video-1") == {}
    assert window.model.data(window.model.index(0, 14)) == ""
    assert ClipStorage(tmp_path).list_feedback()[0]["event_type"] == "rate_clear"


def test_cell_retime_coalesces_bounds_and_ignores_small_change(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    window.model.setData(window.model.index(0, 3), "00:00:11.000")
    window.model.setData(window.model.index(0, 4), "00:00:31.000")
    qtbot.waitUntil(lambda: ClipStorage(tmp_path).count_feedback(event_type="retimed") == 1, timeout=2500)
    event = ClipStorage(tmp_path).list_feedback(event_type="retimed")[0]
    assert (event["start_before"], event["end_before"]) == (10, 30)
    assert (event["start_after"], event["end_after"]) == (11, 31)

    window.model.setData(window.model.index(0, 3), "00:00:11.100")
    assert not window._retime_timer.isActive()
    assert ClipStorage(tmp_path).count_feedback(event_type="retimed") == 1


def test_timeline_drag_records_only_on_release(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    window._timeline_range_changed(12, 32)
    window._timeline_range_changed(13, 33)
    assert ClipStorage(tmp_path).count_feedback(event_type="retimed") == 0

    window._timeline_range_committed(13, 33)

    events = ClipStorage(tmp_path).list_feedback(event_type="retimed")
    assert len(events) == 1
    assert (events[0]["start_before"], events[0]["end_before"]) == (10, 30)
    assert (events[0]["start_after"], events[0]["end_after"]) == (13, 33)


def test_manual_add_checkbox_records_positive_or_nonpositive_event(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path, clips=[])

    def fake_exec(dialog: QDialog) -> int:
        fields = dialog.findChildren(QLineEdit)
        fields[0].setText("Manual moment")
        fields[1].setText("00:00:05.000")
        fields[2].setText("00:00:25.000")
        dialog.findChild(QCheckBox).setChecked(next(answers))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    answers = iter((True, False))
    window._add_manual_clip()
    window._add_manual_clip()

    events = ClipStorage(tmp_path).list_feedback(event_type="manual_added")
    assert len(events) == 2
    assert [event["snapshot"]["count_as_good_moment"] for event in reversed(events)] == [True, False]


def test_delete_and_render_export_log_per_clip_and_failure_does_not_interrupt(
    qtbot, monkeypatch, tmp_path: Path,
) -> None:
    clips = [make_clip("clip-1"), make_clip("clip-2", 40)]
    window = make_window(qtbot, monkeypatch, tmp_path, clips)
    warnings = []
    monkeypatch.setattr(window, "_feedback_warning", warnings.append)
    monkeypatch.setattr(
        ClipStorage, "log_feedback",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    window._delete_selected()
    assert [clip.id for clip in window.model.clips] == ["clip-2"]
    assert warnings

    window.model.setData(window.model.index(0, 3), "00:00:41.000")
    window._retime_timer.stop()
    window._flush_retime_events()
    assert window.model.clip_at(0).start_seconds == 41
    assert len(warnings) >= 2

    monkeypatch.setattr(QMessageBox, "information", lambda *_args, **_kwargs: None)
    window._export_completed([tmp_path / "clip-2.mp4"], tmp_path, clips=[clips[1]])
    assert [clip.id for clip in window.model.clips] == ["clip-2"]
    assert len(warnings) >= 3


def test_delete_snapshot_and_successful_exports_are_per_clip(qtbot, monkeypatch, tmp_path: Path) -> None:
    clips = [make_clip("clip-1"), make_clip("clip-2", 40)]
    window = make_window(qtbot, monkeypatch, tmp_path, clips)
    window._delete_selected()
    deleted = ClipStorage(tmp_path).list_feedback(event_type="deleted")
    assert len(deleted) == 1
    assert deleted[0]["clip_id"] == "clip-1"
    assert deleted[0]["snapshot"]["title"] == "clip-1"
    assert deleted[0]["snapshot"]["start_seconds"] == 10
    assert [clip.id for clip in window.model.clips] == ["clip-2"]

    monkeypatch.setattr(
        "clipfinder.gui.main_window.QFileDialog.getSaveFileName",
        lambda *_args, **_kwargs: (str(tmp_path / "clips.csv"), "CSV (*.csv)"),
    )
    window._export_data()
    exports = ClipStorage(tmp_path).list_feedback(event_type="exported")
    assert len(exports) == 1
    assert exports[0]["snapshot"]["export_format"] == "csv"

    monkeypatch.setattr(QMessageBox, "information", lambda *_args, **_kwargs: None)
    window._export_completed([tmp_path / "clip-2.mp4"], tmp_path, clips=[clips[1]])
    exports = ClipStorage(tmp_path).list_feedback(event_type="exported")
    assert [event["snapshot"]["export_format"] for event in reversed(exports)] == ["csv", "mp4"]


def test_feedback_panel_filters_deletes_selected_and_confirms_bulk_delete(qtbot, monkeypatch, tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.save(SourceMetadata(video_id="video-1", title="Test", duration=60), [make_clip()])
    storage.log_feedback("video-1", "clip-1", "rate_good", {"title": "clip-1", "rank": 1}, rating="good")
    storage.log_feedback("video-1", "clip-1", "exported", {"title": "clip-1"})
    panel = FeedbackPanel(storage)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_confirm", lambda *_args: True)

    panel.video_filter.setCurrentIndex(panel.video_filter.findData("video-1"))
    panel.event_filter.setCurrentIndex(panel.event_filter.findData("rate_good"))
    assert panel.model.rowCount() == 1
    assert "Top 3: 100% good (n=1)" in panel.summary.text()
    assert "Fewer than 20 rated clips" in panel.summary.text()
    panel.table.selectRow(0)
    panel._delete_selected()
    assert storage.count_feedback(event_type="rate_good") == 0
    panel.video_filter.setCurrentIndex(0)
    panel.event_filter.setCurrentIndex(0)
    panel._delete_all()
    assert storage.count_feedback() == 0


def test_feedback_table_pages_thousands_of_events(qtbot, tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(storage.database_path) as connection:
        ClipStorage._initialize(connection)
        connection.executemany(
            "INSERT INTO feedback(created_at, video_id, clip_id, event_type, snapshot, app_version) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (f"2026-01-{index % 28 + 1:02d}", "video-1", f"clip-{index}",
                 "rate_good" if index % 2 else "exported", json.dumps({"title": f"clip-{index}"}), "0.3.0")
                for index in range(3000)
            ],
        )

    started = perf_counter()
    panel = FeedbackPanel(storage)
    qtbot.addWidget(panel)
    assert panel.model.rowCount() == 200
    assert panel.model.canFetchMore()
    panel.event_filter.setCurrentIndex(panel.event_filter.findData("rate_good"))
    assert panel.model.rowCount() == 200
    assert panel.model.canFetchMore()
    panel.model.fetchMore()
    assert panel.model.rowCount() == 400
    assert perf_counter() - started < 5


def test_rating_shortcuts_do_not_replace_existing_shortcuts(qtbot, monkeypatch, tmp_path: Path) -> None:
    window = make_window(qtbot, monkeypatch, tmp_path)
    shortcuts = {shortcut.key().toString() for shortcut in window._shortcuts}
    assert {"Ctrl+V", "Del", "Space", "Alt+Shift+G", "Alt+Shift+B"} <= shortcuts