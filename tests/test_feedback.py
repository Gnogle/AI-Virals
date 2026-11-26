from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from clipfinder.evaluation.labels import load_labels
from clipfinder.feedback import EVENT_TYPES, LABEL_MAPPING, derive_label, export_feedback_labels, summarize_feedback
from clipfinder.models import Clip, SourceMetadata
from clipfinder.storage import ClipStorage
from clipfinder.cli import build_parser, main


def make_clip(clip_id: str) -> Clip:
    return Clip(
        id=clip_id, video_id="video-1", start_seconds=10, end_seconds=30,
        start_hms="00:00:10", end_hms="00:00:30", duration=20, score=80,
        title=clip_id, hook="Hook", reason="Reason", transcript_excerpt="private excerpt",
    )


def log(storage: ClipStorage, clip_id: str, event_type: str, snapshot: dict, **kwargs) -> int:
    return storage.log_feedback("video-1", clip_id, event_type, snapshot, **kwargs)


def test_feedback_schema_is_complete_and_latest_explicit_rating_wins() -> None:
    assert LABEL_MAPPING == {
        "rate_good": "strong_positive", "rate_bad": "strong_negative",
        "rate_clear": "clear_explicit_rating", "kept": "strong_positive",
        "exported": "weak_positive", "deleted": "weak_negative",
        "retimed": "correction", "manual_added": "strong_positive",
    }
    events = [
        {"id": 1, "created_at": "2026-01-01", "event_type": "rate_good"},
        {"id": 2, "created_at": "2026-01-02", "event_type": "rate_bad"},
        {"id": 3, "created_at": "2026-01-03", "event_type": "rate_clear"},
        {"id": 4, "created_at": "2026-01-04", "event_type": "exported"},
    ]
    assert derive_label(events) == "weak_positive"


def test_storage_appends_raw_events_and_reads_pages_without_rewriting(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.save(SourceMetadata(video_id="video-1", title="Test", duration=100), [make_clip("clip-a")])
    snapshot = {"title": "clip-a", "start_seconds": 10, "end_seconds": 30}
    first_id = log(storage, "clip-a", "rate_good", snapshot, rating="good")
    log(storage, "clip-a", "rate_bad", snapshot, rating="bad")

    events = storage.list_feedback(video_id="video-1", limit=1)

    assert events[0]["id"] > first_id
    assert events[0]["snapshot"] == snapshot
    assert len(storage.list_feedback(event_type="rate_good")) == 1
    assert storage.delete_feedback([first_id]) == 1
    assert [event["event_type"] for event in storage.list_feedback()] == ["rate_bad"]


def test_feedback_migration_is_lazy_idempotent_and_preserves_old_clip_reads(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.output_dir.mkdir(exist_ok=True)
    with sqlite3.connect(storage.database_path) as connection:
        connection.execute(
            "CREATE TABLE videos (video_id TEXT PRIMARY KEY, title TEXT NOT NULL, duration REAL NOT NULL, "
            "uploader TEXT, source_url TEXT, metadata TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE clips (clip_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, start_seconds REAL NOT NULL, "
            "score REAL NOT NULL, payload TEXT NOT NULL)"
        )
        legacy = make_clip("legacy")
        connection.execute(
            "INSERT INTO clips VALUES (?, ?, ?, ?, ?)",
            (legacy.id, legacy.video_id, legacy.start_seconds, legacy.score, legacy.model_dump_json()),
        )
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'",
        ).fetchone()

    assert storage.list_clips("video-1")[0].id == "legacy"
    with sqlite3.connect(storage.database_path) as connection:
        ClipStorage._initialize(connection)
        ClipStorage._initialize(connection)
        feedback_tables = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='feedback'",
        ).fetchone()[0]
        assert connection.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 1
    assert feedback_tables == 1


def test_feedback_summary_reports_event_counts_and_rank_agreement() -> None:
    events = []
    for index, (rank, event_type) in enumerate(((1, "rate_good"), (2, "rate_bad"), (7, "rate_good")), 1):
        events.append({
            "id": index, "created_at": str(index), "video_id": "video-1", "clip_id": f"clip-{index}",
            "event_type": event_type, "snapshot": {"rank": rank},
        })
    summary = summarize_feedback(events)

    assert summary["event_counts"]["rate_good"] == 2
    assert summary["videos_with_positive_label"] == 1
    assert summary["ranking_agreement"]["top_3"] == {"share_good": 0.5, "good": 1, "sample_size": 2}
    assert summary["ranking_agreement"]["top_5"]["sample_size"] == 2
    assert summary["ranking_agreement"]["top_10"]["sample_size"] == 3
    assert summary["small_sample_warning"] is True


def test_label_export_uses_corrections_excludes_bad_and_respects_export_flag(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path / "db")
    storage.save(
        SourceMetadata(video_id="video-1", title="Test", duration=100, source_url="https://example.test/v"),
        [make_clip(f"clip-{index}") for index in range(5)],
    )
    good = {"title": "Do not export", "transcript_excerpt": "private excerpt", "start_seconds": 10, "end_seconds": 30}
    log(storage, "clip-1", "rate_good", good, rating="good")
    storage.log_feedback(
        "video-1", "clip-1", "retimed", {**good, "start_seconds": 11, "end_seconds": 31},
        start_before=10, end_before=30, start_after=11, end_after=31,
    )
    log(storage, "clip-2", "rate_good", good, rating="good")
    log(storage, "clip-2", "rate_bad", good, rating="bad")
    log(storage, "clip-3", "exported", good)
    log(storage, "clip-4", "manual_added", {**good, "count_as_good_moment": False})
    log(storage, "clip-5", "manual_added", {**good, "count_as_good_moment": True})

    destination = tmp_path / "labels.json"
    report = export_feedback_labels(storage, destination, include_exported=False)
    payload = json.loads(destination.read_text(encoding="utf-8"))
    labels = load_labels(destination)

    assert report["videos_written"] == 1
    assert [moment["start_seconds"] for moment in labels[0]["good_moments"]] == [11.0, 10.0]
    assert all("note" not in moment for moment in payload["videos"][0]["good_moments"])
    assert "private excerpt" not in destination.read_text(encoding="utf-8")
    assert "Do not export" not in destination.read_text(encoding="utf-8")
    rejected = json.loads((tmp_path / "labels.rejected.json").read_text(encoding="utf-8"))
    assert rejected["rejected_moments"][0]["reason"] == "explicit_bad_rating"

    included_path = tmp_path / "with-exported.json"
    export_feedback_labels(storage, included_path, include_exported=True, include_excerpts=True)
    included = load_labels(included_path)
    assert len(included[0]["good_moments"]) == 3
    assert "private excerpt" in included_path.read_text(encoding="utf-8")


def test_label_export_reports_unknown_source_and_minimum_positive_skips(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path / "db")
    storage.save(SourceMetadata(video_id="video-1", title="Test", duration=100, source_url=""), [make_clip("clip-a")])
    log(storage, "clip-a", "rate_good", {"start_seconds": 10, "end_seconds": 30}, rating="good")
    storage.log_feedback("unknown-video", "clip-b", "manual_added", {"start_seconds": 1, "end_seconds": 3})

    report = export_feedback_labels(storage, tmp_path / "labels.json", min_positives=2)

    assert report["videos_written"] == 0
    assert {item["video_id"] for item in report["skipped_videos"]} == {"video-1", "unknown-video"}


def test_feedback_cli_workflow_exports_parser_compatible_labels_and_confirms_delete(
    tmp_path: Path, capsys, monkeypatch,
) -> None:
    storage = ClipStorage(tmp_path / "output")
    storage.save(
        SourceMetadata(
            video_id="video-1", title="Test", duration=100, source_url="https://youtu.be/video-1",
        ),
        [make_clip("clip-a")],
    )
    storage.log_feedback(
        "video-1", "clip-a", "rate_good",
        {"title": "Private title", "transcript_excerpt": "private excerpt", "start_seconds": 10,
         "end_seconds": 30, "rank": 1},
        rating="good",
    )
    assert build_parser().parse_args([
        "feedback-list", "--video", "video-1", "--type", "rate_good", "--output-dir", str(storage.output_dir),
    ]).command == "feedback-list"

    labels_path = tmp_path / "generated.json"
    assert main([
        "feedback-export-labels", str(labels_path), "--output-dir", str(storage.output_dir),
    ]) == 0
    output = capsys.readouterr().out
    assert '"videos_written": 1' in output
    assert "Private title" not in labels_path.read_text(encoding="utf-8")
    assert "private excerpt" not in labels_path.read_text(encoding="utf-8")
    loaded = load_labels(labels_path)
    assert loaded[0]["good_moments"] == [{"start_seconds": 10.0, "end_seconds": 30.0, "note": ""}]
    assert (tmp_path / "generated.rejected.json").is_file()
    assert main([
        "evaluate", str(labels_path), "--dry-run", "--variants", "trends_off", "--top-n", "1",
        "--output-dir", str(storage.output_dir),
    ]) == 0
    capsys.readouterr()

    assert main(["feedback-summary", "--output-dir", str(storage.output_dir)]) == 0
    assert '"rated_clips": 1' in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["feedback-delete", "--video", "video-1", "--output-dir", str(storage.output_dir)]) == 0
    assert storage.count_feedback() == 0