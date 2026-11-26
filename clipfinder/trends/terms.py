"""Term normalization, filtering, deduplication, and transcript matching."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from clipfinder.models import Segment

BUILTIN_STOPLIST = frozenset({
    "today", "tomorrow", "yesterday", "this week", "last week", "next week",
    "this month", "last month", "next month", "video", "clip", "moment",
    "people", "person", "someone", "something", "thing", "stuff", "game",
    "show", "movie", "episode", "news", "story", "reaction", "interview",
})
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")
_ALPHA_NUMBER_GAP = re.compile(r"(?<=[a-z])\s+(?=\d+(?:\s|$))")


def normalize_term(value: str) -> str:
    """Normalize text for stable term keys and case-insensitive matching."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = _PUNCTUATION.sub(" ", normalized)
    normalized = _SPACE.sub(" ", normalized).strip()
    return _ALPHA_NUMBER_GAP.sub("", normalized)


@dataclass
class TermRecord:
    """A deduplicated extracted term with the candidates that mentioned it."""

    term: str
    normalized_term: str
    kind: str
    is_specific: bool = True
    surface_forms: list[str] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)
    candidate_scores: list[float] = field(default_factory=list)


def filter_and_dedupe_terms(
    extracted: Iterable[tuple[str, float, object]],
    max_terms: int,
    stoplist: Iterable[str] = (),
) -> list[TermRecord]:
    """Filter model suggestions, merge aliases, then prioritize broad/high-score terms."""
    blocked = BUILTIN_STOPLIST | {normalize_term(term) for term in stoplist}
    records: dict[str, TermRecord] = {}
    for clip_id, score, extracted_term in extracted:
        term = str(getattr(extracted_term, "term", "")).strip()
        kind = str(getattr(extracted_term, "kind", "topic")).strip() or "topic"
        if not getattr(extracted_term, "is_specific", False):
            continue
        normalized = normalize_term(term)
        words = normalized.split()
        if (
            len(normalized) < 2
            or len(normalized) > 60
            or len(words) > 6
            or not any(character.isalpha() for character in normalized)
            or normalized in blocked
        ):
            continue
        record = records.get(normalized)
        if record is None:
            record = TermRecord(term, normalized, kind)
            records[normalized] = record
        if term not in record.surface_forms:
            record.surface_forms.append(term)
        if clip_id not in record.clip_ids:
            record.clip_ids.append(clip_id)
            record.candidate_scores.append(float(score))
    ordered = sorted(
        records.values(),
        key=lambda record: (-len(record.clip_ids), -max(record.candidate_scores, default=0), record.normalized_term),
    )
    return ordered[:max(0, max_terms)]


def term_in_range(
    term: str | TermRecord,
    transcript_segments: Sequence[Segment],
    start: float,
    end: float,
    surface_forms: Iterable[str] = (),
) -> bool:
    """Check whether a term or one of its aliases occurs in overlapping segments."""
    aliases = list(surface_forms)
    if isinstance(term, TermRecord):
        aliases.extend(term.surface_forms)
        term_text = term.term
    else:
        term_text = term
    keys = {normalize_term(value) for value in [term_text, *aliases] if normalize_term(value)}
    if not keys:
        return False
    text = " ".join(
        segment.text for segment in transcript_segments
        if segment.end >= start and segment.start <= end
    )
    normalized_text = normalize_term(text)
    return any(_contains_normalized(normalized_text, key) for key in keys)


def _contains_normalized(text: str, term: str) -> bool:
    """Require term boundaries to avoid matching inside unrelated words."""
    return re.search(rf"(?<![\w]){re.escape(term)}(?![\w])", text, flags=re.UNICODE) is not None