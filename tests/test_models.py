import pytest
from pydantic import ValidationError

from clipfinder.models import Clip, Segment, Transcript, Word, format_timestamp


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00"), (65.9, "00:01:05"), (3600, "01:00:00"), (90061, "25:01:01")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


def test_transcript_reports_last_segment_end() -> None:
    transcript = Transcript(
        video_id="test",
        segments=[Segment(text="Hello", start=0, end=1.2), Segment(text="world", start=2, end=3)],
    )

    assert transcript.duration == 3


def test_rejects_word_with_reversed_timestamps() -> None:
    with pytest.raises(ValidationError):
        Word(text="word", start=2, end=1)


def test_clip_requires_consistent_duration() -> None:
    with pytest.raises(ValidationError):
        Clip(
            id="clip-1",
            video_id="video-1",
            start_seconds=1,
            end_seconds=3,
            start_hms="00:00:01",
            end_hms="00:00:03",
            duration=1,
            score=90,
            title="A moment",
            hook="Listen to this",
            reason="Strong payoff",
            transcript_excerpt="Example",
        )