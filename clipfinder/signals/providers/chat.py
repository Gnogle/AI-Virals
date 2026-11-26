"""Aggregate-only chat replay and user-log signal providers."""

from __future__ import annotations

import csv
import json
import math
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from clipfinder.models import SignalTrack, SignalValue
from clipfinder.progress import check_cancelled

CHAT_RATE_BASELINE_MULTIPLIER = 4.0


class YouTubeChatReplayProvider:
    name = "youtube_chat_replay"
    requires = ("yt-dlp live_chat subtitle",)

    def compute(self, context: Any, cancel_event=None) -> list[SignalTrack]:
        metadata = context.metadata
        if "live_chat" not in metadata.subtitle_languages:
            return [_unavailable_chat_track(context, self.name, "No archived live_chat subtitle is listed for this video.")]
        viewer = context.settings.get("viewer") or {}
        keep_raw = bool(viewer.get("keep_raw_chat"))
        if keep_raw:
            target_dir = context.cache_dir / "chat-replay"
            raw_path = context.downloader.download_live_chat(context.source, target_dir)
            aggregates, report = _aggregate_replay(raw_path, context.duration, context.grid_sec, viewer, cancel_event)
        else:
            with tempfile.TemporaryDirectory(prefix="clipfinder-chat-") as temporary:
                raw_path = context.downloader.download_live_chat(context.source, Path(temporary))
                aggregates, report = _aggregate_replay(raw_path, context.duration, context.grid_sec, viewer, cancel_event)
        if report:
            context.warnings.append({"stage": "signals", "level": "info", "message": report})
        if aggregates is None:
            return [_unavailable_chat_track(context, self.name, "The live_chat subtitle contained no usable timed messages.")]
        return _chat_tracks(context, self.name, aggregates, viewer)


class ChatImportProvider:
    name = "chat_import"
    requires = ("user-provided CSV or JSON chat log",)

    def compute(self, context: Any, cancel_event=None) -> list[SignalTrack]:
        viewer = context.settings.get("viewer") or {}
        path_value = viewer.get("chat_log_path")
        if not path_value:
            return [_unavailable_chat_track(context, self.name, "No chat log was configured.")]
        path = Path(str(path_value)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Chat log does not exist: {path}")
        buckets, bad_rows = _aggregate_import(path, context.duration, context.grid_sec, viewer, cancel_event)
        if bad_rows:
            context.warnings.append({
                "stage": "signals",
                "level": "warning",
                "message": f"Skipped {bad_rows} malformed chat-log row(s).",
            })
        if not any(buckets["message_counts"]):
            return [_unavailable_chat_track(context, self.name, "The chat log contained no valid timed messages.")]
        return _chat_tracks(context, self.name, buckets, viewer)


def _unavailable_chat_track(context: Any, source: str, reason: str) -> SignalTrack:
    return SignalTrack(
        name="chat_rate",
        source=source,
        native_resolution_sec=context.grid_sec,
        grid_sec=context.grid_sec,
        confidence=0,
        available=False,
        reason=reason,
    )


def _aggregate_import(
    path: Path,
    duration: float,
    grid_sec: float,
    viewer: dict[str, Any],
    cancel_event,
) -> tuple[dict[str, list[int]], int]:
    size = max(0, math.ceil(duration / grid_sec))
    counts = [0] * size
    reactions = [0] * size
    bad_rows = 0
    if path.suffix.casefold() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row_index, row in enumerate(reader):
                if row_index % 1000 == 0:
                    check_cancelled(cancel_event)
                timestamp = _row_value(row, ("timestamp", "time", "offset", "seconds"))
                text = _row_value(row, ("text", "message", "chat")) or ""
                if not _add_import_row(timestamp, text, counts, reactions, duration, grid_sec, viewer):
                    bad_rows += 1
    else:
        for row_index, row in enumerate(_read_json_rows(path)):
            if row_index % 1000 == 0:
                check_cancelled(cancel_event)
            if not isinstance(row, dict):
                bad_rows += 1
                continue
            timestamp = _row_value(row, ("timestamp", "time", "offset", "seconds"))
            text = _row_value(row, ("text", "message", "chat")) or ""
            if not _add_import_row(timestamp, text, counts, reactions, duration, grid_sec, viewer):
                bad_rows += 1
    return {"message_counts": counts, "reaction_counts": reactions}, bad_rows


def _read_json_rows(path: Path) -> Iterator[Any]:
    with path.open("r", encoding="utf-8-sig") as file:
        first = ""
        while character := file.read(1):
            if not character.isspace():
                first = character
                break
        file.seek(0)
        if first == "[":
            payload = json.load(file)
            if isinstance(payload, list):
                yield from payload
            return
        if first == "{":
            first_line = file.readline()
            try:
                payload = json.loads(first_line)
            except json.JSONDecodeError:
                file.seek(0)
            else:
                if isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                    yield from payload["messages"]
                    return
                file.seek(0)
        for line in file:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield None


def _add_import_row(timestamp: Any, text: str, counts: list[int], reactions: list[int], duration: float, grid: float, viewer: dict[str, Any]) -> bool:
    seconds = _parse_timestamp(timestamp)
    if seconds is None or seconds < 0 or seconds >= duration:
        return False
    index = int(seconds // grid)
    counts[index] += 1
    reactions[index] += int(_has_reaction(text, viewer.get("reaction_tokens", [])))
    return True


def _aggregate_replay(
    path: Path,
    duration: float,
    grid_sec: float,
    viewer: dict[str, Any],
    cancel_event,
) -> tuple[dict[str, list[int]] | None, str | None]:
    size = max(0, math.ceil(duration / grid_sec))
    offset_counts: dict[int, list[int]] = {}
    first_offset: float | None = None
    maximum_offset = -1.0
    skipped_negative = 0
    parsed = 0
    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file):
            if line_number % 1000 == 0:
                check_cancelled(cancel_event)
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            for offset, text in _extract_messages(event):
                parsed += 1
                if offset < 0:
                    skipped_negative += 1
                    continue
                first_offset = offset if first_offset is None else min(first_offset, offset)
                maximum_offset = max(maximum_offset, offset)
                bucket = int(offset // grid_sec)
                counts = offset_counts.setdefault(bucket, [0, 0])
                counts[0] += 1
                counts[1] += int(_has_reaction(text, viewer.get("reaction_tokens", [])))
    if parsed == 0:
        return None, None

    trim_origin = 0
    trimmed = bool(
        first_offset is not None
        and first_offset > grid_sec
        and maximum_offset >= duration
        and maximum_offset - first_offset < duration
    )
    if trimmed and first_offset is not None:
        trim_origin = int(first_offset // grid_sec)
    message_counts = [0] * size
    reaction_counts = [0] * size
    skipped_outside = 0
    for bucket, (message_count, reaction_count) in offset_counts.items():
        target = bucket - trim_origin
        if 0 <= target < size:
            message_counts[target] += message_count
            reaction_counts[target] += reaction_count
        else:
            skipped_outside += message_count
    report_parts = []
    if skipped_negative:
        report_parts.append(f"Ignored {skipped_negative} chat message(s) before the media start (negative offsets).")
    if trimmed:
        report_parts.append(f"Applied a {trim_origin * grid_sec:.1f}s chat offset correction for a likely trimmed VOD.")
    if skipped_outside:
        report_parts.append(f"Ignored {skipped_outside} chat message(s) after the media end.")
    report = " ".join(report_parts) or None
    return {"message_counts": message_counts, "reaction_counts": reaction_counts}, report


def _extract_messages(event: Any) -> Iterator[tuple[float, str]]:
    if not isinstance(event, dict):
        return
    replay = event.get("replayChatItemAction", event)
    if not isinstance(replay, dict):
        return
    raw_offset = replay.get("videoOffsetTimeMsec", replay.get("offset_msec"))
    if raw_offset is None:
        raw_offset = replay.get("offset_seconds", replay.get("time_in_seconds"))
        multiplier = 1.0
    else:
        multiplier = 0.001
    try:
        offset = float(raw_offset) * multiplier
    except (TypeError, ValueError):
        return
    actions = replay.get("actions", [])
    for action in actions if isinstance(actions, list) else []:
        for text in _renderer_texts(action):
            yield offset, text


def _renderer_texts(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith("Renderer") and isinstance(child, dict) and "message" in child:
                message = child.get("message") or {}
                runs = message.get("runs", []) if isinstance(message, dict) else []
                text = "".join(str(run.get("text", "")) for run in runs if isinstance(run, dict))
                if text:
                    yield text
            yield from _renderer_texts(child)
    elif isinstance(value, list):
        for item in value:
            yield from _renderer_texts(item)


def _chat_tracks(context: Any, source: str, aggregates: dict[str, list[int]], viewer: dict[str, Any]) -> list[SignalTrack]:
    counts = aggregates["message_counts"]
    reactions = aggregates["reaction_counts"]
    grid = context.grid_sec
    baseline_window = max(1, math.ceil(float(viewer.get("baseline_window_sec", 600)) / grid))
    fallback = sum(counts) / max(1, len(counts))
    rates: list[SignalValue] = []
    shares: list[SignalValue] = []
    for index, count in enumerate(counts):
        start = index * grid
        end = min(context.duration, (index + 1) * grid)
        history = counts[max(0, index - baseline_window):index]
        baseline = sum(history) / len(history) if history else fallback
        rate = count / max(1e-9, baseline)
        normalized_rate = min(1.0, max(0.0, (rate - 1.0) / (CHAT_RATE_BASELINE_MULTIPLIER - 1.0))) if baseline else float(count > 0)
        shares.append(SignalValue(
            start_seconds=start, end_seconds=end,
            value=reactions[index] / count if count else 0.0,
            native_bucket_sec=grid,
            native_start_seconds=start, native_end_seconds=end,
        ))
        rates.append(SignalValue(
            start_seconds=start, end_seconds=end,
            value=normalized_rate,
            native_bucket_sec=grid,
            native_start_seconds=start, native_end_seconds=end,
        ))
    return [
        SignalTrack(
            name="chat_rate", source=source, native_resolution_sec=grid,
            grid_sec=grid, values=rates, confidence=0.7,
        ),
        SignalTrack(
            name="chat_reaction_share", source=source, native_resolution_sec=grid,
            grid_sec=grid, values=shares, confidence=0.5,
        ),
    ]


def _row_value(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    folded = {str(key).casefold(): value for key, value in row.items()}
    return next((folded[name] for name in names if name in folded), None)


def _parse_timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        parts = text.split(":")
        if len(parts) != 3:
            return None
        try:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            return None
        if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
            return None
        return hours * 3600 + minutes * 60 + seconds


def _has_reaction(text: str, tokens: list[Any]) -> bool:
    normalized = text.casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(str(token).casefold())}(?!\w)", normalized)
        for token in tokens if str(token)
    )