from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from clipfinder.models import Clip, ClipTrendTerm, SourceMetadata
from clipfinder.storage import CSV_FIELDS, ClipStorage
from clipfinder.cli import _trends_explain, build_parser

OLD_CSV_FIELDS = [
    "id", "video_id", "start_seconds", "end_seconds", "start_hms", "end_hms", "duration", "score",
    "title", "hook", "reason", "transcript_excerpt", "url_with_timestamp",
    "visual_summary", "visual_score", "visual_tags",
]


def make_clip(clip_id: str, score: float = 80, **updates) -> Clip:
    values = {
        "id": clip_id,
        "video_id": "video-1",
        "start_seconds": 10,
        "end_seconds": 40,
        "start_hms": "00:00:10",
        "end_hms": "00:00:40",
        "duration": 30,
        "score": score,
        "title": clip_id,
        "hook": "A hook",
        "reason": "A payoff",
        "transcript_excerpt": "Alpha is the main topic",
        "url_with_timestamp": None,
    }
    values.update(updates)
    return Clip(**values)


def test_old_clips_json_loads_with_optional_trend_fields_unchanged(tmp_path: Path) -> None:
    video_dir = tmp_path / "video-1"
    video_dir.mkdir()
    old_clips = [make_clip("lower", 70), make_clip("higher", 90)]
    legacy_data = [
        clip.model_dump(exclude={"base_score", "trend_score", "trend_boost", "trend_reason", "trend_terms"})
        for clip in old_clips
    ]
    (video_dir / "clips.json").write_text(json.dumps({"clips": legacy_data}), encoding="utf-8")

    loaded = ClipStorage(tmp_path).list_clips("video-1")

    assert [clip.id for clip in loaded] == ["higher", "lower"]
    assert all(clip.base_score is None and clip.trend_boost is None and clip.trend_terms == [] for clip in loaded)


def test_old_sqlite_migrates_idempotently_and_saves_new_trend_payload(tmp_path: Path) -> None:
    storage = ClipStorage(tmp_path)
    storage.output_dir.mkdir(exist_ok=True)
    with sqlite3.connect(storage.database_path) as connection:
        connection.execute(
            "CREATE TABLE videos (video_id TEXT PRIMARY KEY, title TEXT NOT NULL, duration REAL NOT NULL, "
            "uploader TEXT, source_url TEXT, metadata TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE clips (clip_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, start_seconds REAL NOT NULL, "
            "score REAL NOT NULL, payload TEXT NOT NULL, FOREIGN KEY(video_id) REFERENCES videos(video_id))"
        )
        metadata = SourceMetadata(video_id="video-1", title="Test", duration=100)
        connection.execute(
            "INSERT INTO videos VALUES (?, ?, ?, ?, ?, ?)",
            ("video-1", "Test", 100, None, None, metadata.model_dump_json()),
        )
        for clip in [make_clip("low", 70), make_clip("high", 90)]:
            connection.execute(
                "INSERT INTO clips(clip_id, video_id, start_seconds, score, payload) VALUES (?, ?, ?, ?, ?)",
                (clip.id, clip.video_id, clip.start_seconds, clip.score, clip.model_dump_json()),
            )

    before = storage.list_clips("video-1")
    with sqlite3.connect(storage.database_path) as connection:
        ClipStorage._initialize(connection)
        ClipStorage._initialize(connection)
        migrated_columns = {row[1] for row in connection.execute("PRAGMA table_info(clips)")}
    assert [clip.id for clip in before] == ["high", "low"]
    assert {"base_score", "trend_score", "trend_boost", "trend_reason"} <= migrated_columns

    details = [ClipTrendTerm(
        term="Alpha", surface_forms=["Alpha"], provider="wikipedia", geo="US", language="en",
        timeframe="7d", signal_value=88, raw={"recent_mean_daily_views": 100}, relevance=90,
        qualified=True,
    )]
    newer = make_clip(
        "high", 95, base_score=90, trend_score=79.2, trend_boost=5,
        trend_reason="Winning term 'Alpha'. About the central subject.", trend_terms=details,
    )
    storage.save(metadata, [newer, make_clip("low", 70, base_score=70)])
    loaded = storage.list_clips("video-1")
    assert [clip.id for clip in loaded] == ["high", "low"]
    assert loaded[0].base_score == 90
    assert loaded[0].trend_terms[0].term == "Alpha"
    with sqlite3.connect(storage.database_path) as connection:
        columns = connection.execute(
            "SELECT base_score, trend_score, trend_boost, trend_reason FROM clips WHERE clip_id='high'"
        ).fetchone()
        payload = json.loads(connection.execute("SELECT payload FROM clips WHERE clip_id='high'").fetchone()[0])
    assert columns[:3] == (90.0, 79.2, 5.0)
    assert "Winning term 'Alpha'" in columns[3]
    assert payload["trend_terms"][0]["raw"] == {"recent_mean_daily_views": 100}


def test_csv_appends_trend_columns_and_serializes_compact_terms(tmp_path: Path) -> None:
    clip = make_clip(
        "trended", 90, base_score=80, trend_score=50, trend_boost=10,
        trend_reason="Winning term Alpha.",
        trend_terms=[ClipTrendTerm(term="Alpha", signal_value=80, relevance=62.5, qualified=True)],
    )
    destination = tmp_path / "clips.csv"

    ClipStorage.export_csv([clip], destination)

    with destination.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        row = next(reader)
        headers = reader.fieldnames
    assert headers[:len(OLD_CSV_FIELDS)] == OLD_CSV_FIELDS
    assert headers[-5:] == ["base_score", "trend_boost", "trend_score", "trend_terms", "trend_reason"]
    assert row["trend_terms"] == "Alpha:80.0:62.5"


def test_markdown_is_unchanged_without_boost_and_shows_boost_breakdown(tmp_path: Path) -> None:
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=100)
    baseline = make_clip("baseline", 80)
    baseline_path = tmp_path / "baseline.md"
    ClipStorage.export_markdown(metadata, [baseline], baseline_path)
    text = baseline_path.read_text(encoding="utf-8")
    assert text == (
        "# Clips: Test\n\nVideo ID: `video-1`\n\n## baseline\n"
        "**00:00:10 - 00:00:40** (30.0s) | Score: 80/100\n\n"
        "**Hook:** A hook\n**Why it works:** A payoff\n> Alpha is the main topic\n"
    )
    assert "| Score: 80/100" in text
    assert "(base " not in text
    assert "**Trend:**" not in text

    boosted = make_clip(
        "boosted", 90, base_score=80, trend_score=65, trend_boost=10,
        trend_reason="Winning term 'Alpha' contributed 65. The clip focuses on Alpha.",
    )
    boosted_path = tmp_path / "boosted.md"
    ClipStorage.export_markdown(metadata, [boosted], boosted_path)
    boosted_text = boosted_path.read_text(encoding="utf-8")
    assert "Score: 90/100 (base 80.0 + trend 10.0)" in boosted_text
    assert "**Trend:** Winning term 'Alpha' contributed 65." in boosted_text


def test_trends_explain_prints_fixture_audit_output(tmp_path: Path, capsys) -> None:
    storage = ClipStorage(tmp_path)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=100)
    clip = make_clip(
        "clip-a", 90, base_score=80, trend_score=72, trend_boost=10,
        trend_reason="Winning term 'Alpha' contributed 72. The clip focuses on Alpha.",
        trend_terms=[ClipTrendTerm(
            term="Alpha", surface_forms=["Alpha"], provider="wikipedia", geo="US", language="en",
            timeframe="7d", signal_value=90, relevance=80, qualified=True,
        )],
    )
    storage.save(metadata, [clip])
    (tmp_path / "video-1" / "trends.json").write_text(json.dumps({
        "signals": [{"term": "Alpha", "value_0_100": 90, "raw": {"recent_mean_daily_views": 5000}}],
    }), encoding="utf-8")
    args = build_parser().parse_args(["trends-explain", "video-1", "--output-dir", str(tmp_path)])

    _trends_explain(args, {"output_dir": str(tmp_path)})
    output = capsys.readouterr().out

    assert "base_score: 80.00" in output
    assert "term: Alpha | signal=90.00 | relevance=80.00 | qualified=yes" in output
    assert "trend_score: 72.00" in output
    assert "trend_boost: 10.00" in output
    assert "final score: 90.00" in output