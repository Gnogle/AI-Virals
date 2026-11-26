from pathlib import Path
import csv
import json
import sqlite3

import pytest

from clipfinder.models import Clip, SourceMetadata
from clipfinder.storage import CSV_FIELDS, ClipStorage


def make_clip(score: float, clip_id: str) -> Clip:
    return Clip(
        id=clip_id,
        video_id="video-1",
        start_seconds=10,
        end_seconds=35,
        start_hms="00:00:10",
        end_hms="00:00:35",
        duration=25,
        score=score,
        title=f"Clip {clip_id}",
        hook="A strong hook",
        reason="A clear payoff",
        transcript_excerpt="Some words",
        url_with_timestamp="https://youtu.be/video-1?t=10",
    )


def test_storage_saves_json_sqlite_and_exports(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test video", duration=100, source_url="https://youtu.be/video-1")
    clips = [make_clip(75, "lower"), make_clip(95, "higher")]

    json_path = storage.save(metadata, clips)

    assert json_path.exists()
    assert (tmp_path / "video-1" / "clips.csv").exists()
    assert (tmp_path / "video-1" / "clips.md").exists()
    assert (tmp_path / "clips.db").exists()
    assert [clip.score for clip in storage.list_clips("video-1")] == [95, 75]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "signal_score" not in payload["clips"][0]
    assert not {"signal_score", "signal_boost", "signal_reason"} & set(CSV_FIELDS)


def test_storage_deduplicates_repeated_snapped_clip_ids_consistently(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test video", duration=100)
    first = make_clip(70, "same-id").model_copy(update={"title": "Lower-scored first"})
    duplicate = make_clip(90, "same-id").model_copy(update={"title": "Higher-scored duplicate"})
    other = make_clip(80, "other-id")

    json_path = storage.save(metadata, [first, other, duplicate])

    loaded = storage.list_clips("video-1")
    assert [clip.id for clip in loaded] == ["same-id", "other-id"]
    assert loaded[0].title == "Higher-scored duplicate"
    assert [clip["title"] for clip in json.loads(json_path.read_text(encoding="utf-8"))["clips"]] == [
        "Higher-scored duplicate", "Clip other-id",
    ]
    with (tmp_path / "video-1" / "clips.csv").open(encoding="utf-8-sig", newline="") as file:
        assert len(list(csv.DictReader(file))) == 2


def test_signals_off_csv_matches_golden_bytes(tmp_path: Path) -> None:
    destination = tmp_path / "clips.csv"
    ClipStorage.export_csv([make_clip(80, "clip")], destination)

    expected = (
        b"\xef\xbb\xbf"
        b"id,video_id,start_seconds,end_seconds,start_hms,end_hms,duration,score,title,hook,reason,"
        b"transcript_excerpt,url_with_timestamp,visual_summary,visual_score,visual_tags,base_score,"
        b"trend_boost,trend_score,trend_terms,trend_reason\r\n"
        b"clip,video-1,10.0,35.0,00:00:10,00:00:35,25.0,80.0,Clip clip,A strong hook,A clear payoff,"
        b"Some words,https://youtu.be/video-1?t=10,,,[],,,,,\r\n"
    )

    assert destination.read_bytes() == expected


def test_storage_persists_signal_audit_in_json_and_sqlite_payload(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test video", duration=100)
    clip = make_clip(80, "signal").model_copy(update={
        "signal_score": 75,
        "signal_boost": 3,
        "signal_reason": "Positive evidence",
        "signal_evidence": {"laughter": .75},
        "boost_capped": True,
    })

    path = storage.save(metadata, [clip])

    json_payload = json.loads(path.read_text(encoding="utf-8"))["clips"][0]
    with sqlite3.connect(storage.database_path) as connection:
        sqlite_payload = json.loads(connection.execute(
            "SELECT payload FROM clips WHERE clip_id = ?", ("signal",),
        ).fetchone()[0])
    assert json_payload["signal_score"] == sqlite_payload["signal_score"] == 75
    assert json_payload["signal_evidence"] == sqlite_payload["signal_evidence"] == {"laughter": .75}
    with (tmp_path / "video-1" / "clips.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        row = next(reader)
        assert reader.fieldnames == CSV_FIELDS + [
            "signal_score", "signal_boost", "signal_terms", "injected", "boost_capped",
        ]
    assert row["signal_score"] == "75"
    assert row["signal_boost"] == "3"
    assert row["signal_terms"] == "laughter:75.0:yes"
    assert row["injected"] == "False"
    assert row["boost_capped"] == "True"
    markdown = (tmp_path / "video-1" / "clips.md").read_text(encoding="utf-8")
    assert "(base 77.0 + trend 0.0 + signal 3.0)" in markdown
    assert "**Signal tracks:** laughter" in markdown


def test_list_falls_back_to_json_when_database_missing(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test video", duration=100)
    storage.save(metadata, [make_clip(80, "clip")])
    storage.database_path.unlink()

    assert storage.list_clips("video-1")[0].id == "clip"


def test_history_uses_clips_json_file_timestamps(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.save(SourceMetadata(video_id="older", title="Older", duration=100), [make_clip(70, "old")])
    storage.save(SourceMetadata(video_id="newer", title="Newer", duration=100), [make_clip(90, "new")])

    history = storage.list_history()

    assert [entry["video_id"] for entry in history] == ["newer", "older"]
    assert history[0]["clip_count"] == 1
    assert history[0]["analyzed_at"] is not None


def test_delete_video_removes_its_files_and_sqlite_records_only(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.save(SourceMetadata(video_id="video-1", title="Delete me", duration=100), [make_clip(80, "clip")])
    other_clip = make_clip(70, "other").model_copy(update={"video_id": "video-2"})
    storage.save(SourceMetadata(video_id="video-2", title="Keep me", duration=100), [other_clip])
    deleted_file = tmp_path / "video-1" / "transcript.json"
    deleted_file.write_text("cached transcript", encoding="utf-8")

    storage.delete_video("video-1")

    assert not (tmp_path / "video-1").exists()
    assert not deleted_file.exists()
    assert [entry["video_id"] for entry in storage.list_history()] == ["video-2"]
    assert storage.list_clips("video-1") == []
    assert [clip.id for clip in storage.list_clips("video-2")] == ["other"]


def test_delete_video_rejects_path_traversal(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)

    with pytest.raises(ValueError, match="Invalid video ID"):
        storage.delete_video("../outside")


def test_storage_migrates_legacy_sqlite_and_exports_visual_fields(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(storage.database_path) as connection:
        connection.execute(
            "CREATE TABLE videos (video_id TEXT PRIMARY KEY, title TEXT NOT NULL, duration REAL NOT NULL, "
            "uploader TEXT, source_url TEXT, metadata TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE clips (clip_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, start_seconds REAL NOT NULL, "
            "score REAL NOT NULL, payload TEXT NOT NULL)"
        )

    clip = make_clip(80, "visual")
    clip = ClipStorage(tmp_path)
    visual_clip = make_clip(80, "visual").model_copy(update={
        "visual_summary": "Two people laugh",
        "visual_score": 92,
        "visual_tags": ["energy:high", "on-screen-text"],
    })
    metadata = SourceMetadata(video_id="video-1", title="Video", duration=60)
    json_path = storage.save(metadata, [visual_clip])

    loaded = storage.list_clips("video-1")[0]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    with sqlite3.connect(storage.database_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(clips)")}
        stored_fields = connection.execute(
            "SELECT visual_summary, visual_score, visual_tags FROM clips WHERE clip_id = ?", ("visual",)
        ).fetchone()

    with (tmp_path / "video-1" / "clips.csv").open(encoding="utf-8-sig", newline="") as file:
        csv_row = next(csv.DictReader(file))
    markdown = (tmp_path / "video-1" / "clips.md").read_text(encoding="utf-8")
    assert {"visual_summary", "visual_score", "visual_tags"} <= columns
    assert loaded.visual_summary == payload["clips"][0]["visual_summary"] == "Two people laugh"
    assert loaded.visual_score == 92
    assert stored_fields == ("Two people laugh", 92.0, '["energy:high", "on-screen-text"]')
    assert csv_row["visual_score"] == "92"
    assert "**Visual:** Two people laugh" in markdown


def test_legacy_clip_json_loads_with_empty_visual_fields(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    video_dir = tmp_path / "legacy"
    video_dir.mkdir()
    clip_data = make_clip(75, "old").model_dump(exclude={"visual_summary", "visual_score", "visual_tags"})
    (video_dir / "clips.json").write_text(
        json.dumps({"metadata": {"video_id": "legacy"}, "clips": [clip_data]}), encoding="utf-8"
    )

    loaded = storage.list_clips("legacy")[0]

    assert loaded.visual_summary is None
    assert loaded.visual_score is None
    assert loaded.visual_tags == []

    ClipStorage.export_csv([loaded], tmp_path / "legacy.csv")
    ClipStorage.export_markdown(SourceMetadata(video_id="legacy", title="Legacy", duration=100), [loaded], tmp_path / "legacy.md")
    assert "signal_score" not in (tmp_path / "legacy.csv").read_text(encoding="utf-8-sig").splitlines()[0]