"""Persistence and export helpers for clip results."""

from __future__ import annotations

import csv
import json
import logging
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from clipfinder.models import Clip, SourceMetadata
from clipfinder.feedback import EVENT_TYPES

LOGGER = logging.getLogger(__name__)
CSV_FIELDS = [
    "id", "video_id", "start_seconds", "end_seconds", "start_hms", "end_hms", "duration", "score",
    "title", "hook", "reason", "transcript_excerpt", "url_with_timestamp",
    "visual_summary", "visual_score", "visual_tags",
    "base_score", "trend_boost", "trend_score", "trend_terms", "trend_reason",
]


class ClipStorage:
    """Store video results as JSON and SQLite, with convenient text exports."""

    def __init__(self, output_dir: Path = Path("output")) -> None:
        self.output_dir = output_dir
        self.database_path = output_dir / "clips.db"

    def save(
        self,
        metadata: SourceMetadata,
        clips: list[Clip],
        analysis_details: dict[str, object] | None = None,
    ) -> Path:
        """Persist metadata and clips, then generate per-video exports."""
        clips = deduplicate_clips_by_id(clips)
        video_dir = self.output_dir / metadata.video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": metadata.model_dump(mode="json"),
            "clips": [_clip_payload(clip) for clip in clips],
        }
        if metadata.extractor_key:
            payload["metadata"]["extractor_key"] = metadata.extractor_key
        if analysis_details:
            payload["analysis"] = analysis_details
        json_path = video_dir / "clips.json"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._save_sqlite(metadata, clips, analysis_details)
        self.export_csv(clips, video_dir / "clips.csv")
        self.export_markdown(metadata, clips, video_dir / "clips.md")
        return json_path

    def list_clips(self, video_id: str) -> list[Clip]:
        """Return stored clips for a video sorted by descending score."""
        if not self.database_path.exists():
            json_path = self.output_dir / video_id / "clips.json"
            if not json_path.exists():
                return []
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            return sorted((Clip.model_validate(item) for item in payload.get("clips", [])), key=lambda clip: -clip.score)
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                rows = connection.execute(
                    "SELECT payload FROM clips WHERE video_id = ? ORDER BY score DESC, start_seconds ASC",
                    (video_id,),
                ).fetchall()
        return [Clip.model_validate(json.loads(row[0])) for row in rows]

    def log_feedback(
        self,
        video_id: str,
        clip_id: str,
        event_type: str,
        snapshot: dict[str, object],
        *,
        rating: str | None = None,
        start_before: float | None = None,
        end_before: float | None = None,
        start_after: float | None = None,
        end_after: float | None = None,
    ) -> int:
        """Append one immutable raw feedback event and return its row ID."""
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unsupported feedback event type: {event_type}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                cursor = connection.execute(
                    "INSERT INTO feedback(created_at, video_id, clip_id, event_type, rating, start_before, "
                    "end_before, start_after, end_after, snapshot, app_version) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        datetime.now().astimezone().isoformat(timespec="seconds"), video_id, clip_id,
                        event_type, rating, start_before, end_before, start_after, end_after,
                        json.dumps(snapshot, ensure_ascii=False), _app_version(),
                    ),
                )
                return int(cursor.lastrowid)

    def list_feedback(
        self,
        *,
        video_id: str | None = None,
        event_type: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        """Read feedback rows newest-first, optionally in bounded pages."""
        if not self.database_path.is_file():
            return []
        clauses, values = [], []
        if video_id:
            clauses.append("video_id = ?")
            values.append(video_id)
        if event_type:
            clauses.append("event_type = ?")
            values.append(event_type)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        pagination = ""
        if limit is not None:
            pagination = " LIMIT ? OFFSET ?"
            values.extend((max(0, limit), max(0, offset)))
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                rows = connection.execute(
                    "SELECT id, created_at, video_id, clip_id, event_type, rating, start_before, end_before, "
                    "start_after, end_after, snapshot, app_version FROM feedback" + where
                    + " ORDER BY id DESC" + pagination,
                    values,
                ).fetchall()
        fields = (
            "id", "created_at", "video_id", "clip_id", "event_type", "rating", "start_before", "end_before",
            "start_after", "end_after", "snapshot", "app_version",
        )
        result = []
        for row in rows:
            event = dict(zip(fields, row))
            event["snapshot"] = json.loads(event["snapshot"] or "{}")
            result.append(event)
        return result

    def count_feedback(self, *, video_id: str | None = None, event_type: str | None = None) -> int:
        """Count matching feedback rows without loading snapshots into memory."""
        if not self.database_path.is_file():
            return 0
        clauses, values = [], []
        if video_id:
            clauses.append("video_id = ?")
            values.append(video_id)
        if event_type:
            clauses.append("event_type = ?")
            values.append(event_type)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                row = connection.execute(f"SELECT COUNT(*) FROM feedback{where}", values).fetchone()
        return int(row[0])

    def feedback_video_ids(self) -> list[str]:
        """Return distinct video IDs in feedback without decoding snapshots."""
        if not self.database_path.is_file():
            return []
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                return [row[0] for row in connection.execute("SELECT DISTINCT video_id FROM feedback ORDER BY video_id")]

    def feedback_ratings(self, video_id: str) -> dict[str, str]:
        """Return the current explicit rating for each clip in one video."""
        if not self.database_path.is_file():
            return {}
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                rows = connection.execute(
                    "SELECT clip_id, event_type FROM feedback WHERE video_id = ? "
                    "AND event_type IN ('rate_good', 'rate_bad', 'rate_clear') ORDER BY id",
                    (video_id,),
                ).fetchall()
        ratings: dict[str, str] = {}
        for clip_id, event_type in rows:
            if event_type == "rate_clear":
                ratings.pop(clip_id, None)
            else:
                ratings[clip_id] = "good" if event_type == "rate_good" else "bad"
        return ratings

    def delete_feedback(self, ids: list[int] | None = None, *, video_id: str | None = None) -> int:
        """Delete selected feedback rows, or all rows globally/per video."""
        if not self.database_path.is_file():
            return 0
        if ids is not None:
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            query, values = f"DELETE FROM feedback WHERE id IN ({placeholders})", ids
        elif video_id is not None:
            query, values = "DELETE FROM feedback WHERE video_id = ?", [video_id]
        else:
            query, values = "DELETE FROM feedback", []
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                cursor = connection.execute(query, values)
                return cursor.rowcount

    def feedback_video_metadata(self, video_id: str) -> dict[str, object] | None:
        """Return persisted source metadata needed by feedback label export."""
        if not self.database_path.is_file():
            return None
        with closing(sqlite3.connect(self.database_path)) as connection:
            row = connection.execute("SELECT metadata FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, json.JSONDecodeError):
            return None

    def list_history(self) -> list[dict[str, object]]:
        """Return analyzed videos ordered by clips-file modification time."""
        history: list[dict[str, object]] = []
        if not self.output_dir.exists():
            return history
        for video_dir in self.output_dir.iterdir():
            json_path = video_dir / "clips.json"
            if not video_dir.is_dir() or not json_path.is_file():
                continue
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                metadata = payload.get("metadata", {})
                history.append({
                    "video_id": str(metadata.get("video_id", video_dir.name)),
                    "title": str(metadata.get("title", video_dir.name)),
                    "analyzed_at": datetime.fromtimestamp(json_path.stat().st_mtime),
                    "clip_count": len(payload.get("clips", [])),
                    "source_url": metadata.get("source_url"),
                    "duration": float(metadata.get("duration", 0) or 0),
                })
            except (OSError, ValueError, TypeError):
                LOGGER.warning("Skipping unreadable history record: %s", json_path)
        return sorted(history, key=lambda entry: entry["analyzed_at"], reverse=True)

    def delete_video(self, video_id: str) -> None:
        """Delete one video's stored files and its SQLite video/clip records."""
        if not video_id or video_id in {".", ".."} or "/" in video_id or "\\" in video_id:
            raise ValueError("Invalid video ID")
        output_root = self.output_dir.resolve()
        video_dir = self.output_dir / video_id
        resolved_video_dir = video_dir.resolve()
        if resolved_video_dir.parent != output_root:
            raise ValueError("Video directory must be a direct child of the output directory")
        if video_dir.is_symlink():
            raise ValueError("Refusing to delete a symlinked video directory")

        if video_dir.is_dir():
            shutil.rmtree(video_dir)

        if self.database_path.is_file():
            with closing(sqlite3.connect(self.database_path)) as connection:
                with connection:
                    self._initialize(connection)
                    connection.execute("DELETE FROM clips WHERE video_id = ?", (video_id,))
                    connection.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))

    @staticmethod
    def export_csv(clips: list[Clip], destination: Path) -> Path:
        """Write clip fields to a UTF-8 CSV file."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        has_signal_data = any(_has_signal_data(clip) for clip in clips)
        fields = CSV_FIELDS + ([
            "signal_score", "signal_boost", "signal_terms", "injected", "boost_capped",
        ] if has_signal_data else [])
        with destination.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            rows = []
            for clip in clips:
                values = clip.model_dump()
                row = {field: values.get(field) for field in fields}
                row["trend_terms"] = ";".join(
                    f"{term.term}:{term.signal_value if term.signal_value is not None else ''}:{term.relevance}"
                    for term in clip.trend_terms
                )
                if has_signal_data:
                    row["signal_terms"] = ";".join(
                        f"{name}:{value * 100:.1f}:{'yes' if value > 0 else 'no'}"
                        for name, value in sorted(clip.signal_evidence.items())
                    )
                    row["injected"] = bool(getattr(clip, "injected", False))
                rows.append(row)
            writer.writerows(rows)
        return destination

    @staticmethod
    def export_markdown(metadata: SourceMetadata, clips: list[Clip], destination: Path) -> Path:
        """Write a human-readable ranked clip list to Markdown."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# Clips: {metadata.title}", "", f"Video ID: `{metadata.video_id}`", ""]
        for clip in sorted(clips, key=lambda item: -item.score):
            score_line = f"**{clip.start_hms} - {clip.end_hms}** ({clip.duration:.1f}s) | Score: {clip.score:.0f}/100"
            if clip.signal_boost:
                base_score = clip.base_score if clip.base_score is not None else clip.score - (clip.trend_boost or 0) - clip.signal_boost
                score_line += f" (base {base_score:.1f} + trend {clip.trend_boost or 0:.1f} + signal {clip.signal_boost:.1f})"
            elif clip.trend_boost:
                base_score = clip.score if clip.base_score is None else clip.base_score
                score_line += f" (base {base_score:.1f} + trend {clip.trend_boost:.1f})"
            lines.extend([
                f"## {clip.title}",
                score_line,
                "",
                f"**Hook:** {clip.hook}",
                f"**Why it works:** {clip.reason}",
                f"> {clip.transcript_excerpt}",
            ])
            if clip.trend_boost:
                lines.append(f"**Trend:** {clip.trend_reason or ''}")
            if clip.signal_boost:
                agreeing = sorted(name for name, value in clip.signal_evidence.items() if value > 0)
                lines.append(f"**Signal tracks:** {', '.join(agreeing) if agreeing else 'none'}")
                if getattr(clip, "injected", False):
                    lines.append("**Injected:** yes")
            if clip.visual_summary:
                lines.append(f"**Visual:** {clip.visual_summary}")
            if clip.visual_score is not None:
                lines.append(f"**Visual score:** {clip.visual_score:.0f}/100")
            if clip.visual_tags:
                lines.append(f"**Visual tags:** {', '.join(clip.visual_tags)}")
            if clip.url_with_timestamp:
                lines.append(f"[Open at timestamp]({clip.url_with_timestamp})")
            lines.append("")
        destination.write_text("\n".join(lines), encoding="utf-8")
        return destination

    def _save_sqlite(
        self,
        metadata: SourceMetadata,
        clips: list[Clip],
        analysis_details: dict[str, object] | None = None,
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection:
            with connection:
                self._initialize(connection)
                metadata_payload = metadata.model_dump(mode="json")
                if metadata.extractor_key:
                    metadata_payload["extractor_key"] = metadata.extractor_key
                if analysis_details:
                    metadata_payload["feedback_analysis"] = analysis_details
                connection.execute(
                    "INSERT INTO videos(video_id, title, duration, uploader, source_url, metadata) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(video_id) DO UPDATE SET "
                    "title=excluded.title, duration=excluded.duration, uploader=excluded.uploader, "
                    "source_url=excluded.source_url, metadata=excluded.metadata",
                    (
                        metadata.video_id, metadata.title, metadata.duration, metadata.uploader,
                        metadata.source_url, json.dumps(metadata_payload, ensure_ascii=False),
                    ),
                )
                connection.execute("DELETE FROM clips WHERE video_id = ?", (metadata.video_id,))
                connection.executemany(
                    "INSERT INTO clips(clip_id, video_id, start_seconds, score, payload, "
                    "visual_summary, visual_score, visual_tags, base_score, trend_score, trend_boost, trend_reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            clip.id,
                            clip.video_id,
                            clip.start_seconds,
                            clip.score,
                            json.dumps(_clip_payload(clip), ensure_ascii=False),
                            clip.visual_summary,
                            clip.visual_score,
                            json.dumps(clip.visual_tags, ensure_ascii=False) if clip.visual_tags else None,
                            clip.base_score,
                            clip.trend_score,
                            clip.trend_boost,
                            clip.trend_reason,
                        )
                        for clip in clips
                    ],
                )

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS videos (video_id TEXT PRIMARY KEY, title TEXT NOT NULL, duration REAL NOT NULL, "
            "uploader TEXT, source_url TEXT, metadata TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS clips (clip_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, "
            "start_seconds REAL NOT NULL, score REAL NOT NULL, payload TEXT NOT NULL, "
            "FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS trend_cache ("
            "provider TEXT NOT NULL, normalized_term TEXT NOT NULL, geo TEXT NOT NULL, "
            "language TEXT NOT NULL, timeframe TEXT NOT NULL, payload TEXT NOT NULL, "
            "fetched_at TEXT NOT NULL, PRIMARY KEY(provider, normalized_term, geo, language, timeframe))"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS feedback ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, video_id TEXT NOT NULL, "
            "clip_id TEXT NOT NULL, event_type TEXT NOT NULL, rating TEXT, start_before REAL, end_before REAL, "
            "start_after REAL, end_after REAL, snapshot TEXT NOT NULL, app_version TEXT NOT NULL)"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS feedback_by_video_clip ON feedback(video_id, clip_id, id)")
        existing_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(clips)").fetchall()
        }
        for column, declaration in (
            ("visual_summary", "TEXT"),
            ("visual_score", "REAL"),
            ("visual_tags", "TEXT"),
            ("base_score", "REAL"),
            ("trend_score", "REAL"),
            ("trend_boost", "REAL"),
            ("trend_reason", "TEXT"),
        ):
            if column not in existing_columns:
                connection.execute(f"ALTER TABLE clips ADD COLUMN {column} {declaration}")
        connection.execute("CREATE INDEX IF NOT EXISTS clips_by_video_score ON clips(video_id, score DESC)")


def _clip_payload(clip: Clip) -> dict[str, object]:
    """Serialize signal audit fields only when a signal result exists."""
    payload = clip.model_dump(mode="json")
    if not _has_signal_data(clip):
        for key in ("signal_score", "signal_boost", "signal_reason", "signal_evidence", "boost_capped"):
            payload.pop(key, None)
    return payload


def _has_signal_data(clip: Clip) -> bool:
    return any((
        clip.signal_score is not None,
        clip.signal_boost is not None,
        clip.signal_reason is not None,
        bool(clip.signal_evidence),
        clip.boost_capped,
        bool(getattr(clip, "injected", False)),
    ))


def _app_version() -> str:
    from clipfinder import __version__

    return __version__


def deduplicate_clips_by_id(clips: list[Clip]) -> list[Clip]:
    """Keep each ID's highest-scoring clip, retaining its first-ID position and tie order."""
    unique: list[Clip] = []
    positions: dict[str, int] = {}
    duplicate_count = 0
    for clip in clips:
        if clip.id in positions:
            duplicate_count += 1
            position = positions[clip.id]
            if clip.score > unique[position].score:
                unique[position] = clip
            continue
        positions[clip.id] = len(unique)
        unique.append(clip)
    if duplicate_count:
        LOGGER.warning("Omitted %d duplicate clip ID(s) before persistence", duplicate_count)
    return unique