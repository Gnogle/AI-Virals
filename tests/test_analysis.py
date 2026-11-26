from clipfinder.analysis.merge import deduplicate_snapped_clips, merge_candidates, overlap_ratio
from clipfinder.analysis.snapping import snap_candidate, timestamp_url
from clipfinder.llm.base import CandidateClip
from clipfinder.models import Clip, Segment, Transcript, Word, format_timestamp


def candidate(start: float, end: float, score: float, title: str = "Clip") -> CandidateClip:
    return CandidateClip(
        start_seconds=start,
        end_seconds=end,
        score=score,
        title=title,
        hook="A surprising opening",
        reason="Clear payoff",
        transcript_excerpt="Example transcript",
    )


def test_merge_candidates_keeps_higher_scoring_duplicate() -> None:
    lower = candidate(10, 50, 70, "Lower")
    higher = candidate(12, 51, 90, "Higher")

    merged = merge_candidates([lower, higher])

    assert len(merged) == 1
    assert merged[0].title == "Higher"
    assert overlap_ratio(lower, higher) > 0.9


def test_deduplicate_snapped_clips_uses_seventy_percent_of_shorter_interval() -> None:
    def make_clip(title: str, start: float, end: float, score: float) -> Clip:
        return Clip(
            id=title, video_id="v", start_seconds=start, end_seconds=end,
            start_hms=format_timestamp(start), end_hms=format_timestamp(end),
            duration=end - start, score=score, title=title, hook="hook", reason="reason",
            transcript_excerpt="excerpt",
        )

    lower = make_clip("Lower", 10, 50, 70)
    higher = make_clip("Higher", 12, 51, 90)
    below_threshold = make_clip("Distinct", 23.71, 62.71, 80)

    kept, duplicates = deduplicate_snapped_clips([lower, higher, below_threshold])

    assert [clip.title for clip in kept] == ["Higher", "Distinct"]
    assert [(duplicate.title, retained.title) for duplicate, retained, _ in duplicates] == [
        ("Lower", "Higher"),
    ]
    assert duplicates[0][2] > 0.7


def test_snap_uses_word_boundaries_padding_and_youtube_deep_link() -> None:
    words = [Word(text=f"w{index}", start=index * 5, end=index * 5 + 4) for index in range(12)]
    transcript = Transcript(
        video_id="abc123",
        segments=[Segment(text="A long sentence", start=0, end=59, words=words)],
    )

    clip = snap_candidate(
        candidate(11, 43, 92),
        transcript,
        "abc123",
        60,
        min_len=20,
        max_len=50,
        padding=0.5,
        source_url="https://www.youtube.com/watch?v=abc123",
    )

    assert clip is not None
    assert clip.start_seconds == 9.5
    assert clip.end_seconds == 44.5
    assert clip.url_with_timestamp == "https://youtu.be/abc123?t=9"


def test_snap_rejects_out_of_range_clip() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=0, end=100)])

    assert snap_candidate(candidate(1, 10, 80), transcript, "v", 100, min_len=20, max_len=90) is None


def test_snap_trims_oversized_candidate_to_transcript_boundaries() -> None:
    words = [Word(text=f"w{index}", start=index * 10, end=(index + 1) * 10) for index in range(6)]
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=0, end=60, words=words)])
    clip = snap_candidate(
        candidate(10, 50, 80), transcript, "v", 100,
        min_len=20, max_len=30, padding=0.5,
    )

    assert clip is not None
    assert clip.start_seconds == 9.5
    assert clip.end_seconds == 30.5
    assert clip.duration == 21


def test_snap_rescues_s1_candidate_fixture_without_changing_prior_passes() -> None:
    proposals = [
        (346, 446, 349.94, 448.88, 349.44, 439.38, 89.94),
        (842, 901, 842.78, 900.38, 842.28, 900.88, 58.60),
        (1805, 1841, 1805.02, 1840.78, 1804.52, 1841.28, 36.76),
        (816, 857, 815.77, 857.04, 815.27, 857.54, 42.27),
        (1573, 1601, 1573.52, 1601.10, 1573.02, 1601.60, 28.58),
        (2151, 2210, 2151.08, 2211.42, 2150.58, 2211.92, 61.34),
        (2624, 2672, 2623.78, 2671.95, 2623.28, 2672.45, 49.17),
        (623, 711, 622.82, 711.68, 622.32, 712.18, 89.86),
        (1055, 1115, 1055.42, 1110.73, 1054.92, 1111.23, 56.31),
        (2066, 2119, 2066.09, 2120.06, 2065.59, 2120.56, 54.97),
    ]
    words = [
        Word(text=f"w{index}", start=start, end=end)
        for index, (_proposed_start, _proposed_end, start, end, _final_start, _final_end, _expected_duration)
        in enumerate(proposals)
    ]
    words.extend([
        Word(text="middle", start=352, end=438.88),
        Word(text="outlier end", start=360, end=448.88),
    ])
    transcript = Transcript(
        video_id="v",
        segments=[Segment(text="x", start=349.94, end=2210, words=words)],
    )

    clips = [
        snap_candidate(
            candidate(proposed_start, proposed_end, 90), transcript, "v", 3000,
            min_len=20, max_len=90, padding=0.5,
        )
        for proposed_start, proposed_end, _start, _end, _final_start, _final_end, _duration in proposals
    ]

    assert all(clip is not None for clip in clips)
    assert len(clips) == 10
    assert [clip.duration for clip in clips if clip is not None] == [item[6] for item in proposals]
    assert [
        (clip.start_seconds, clip.end_seconds) for clip in clips if clip is not None
    ] == [
        (item[4], item[5]) for item in proposals
    ]


def test_snap_enforces_minimum_padding_and_accepts_exact_length_edges() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=10, end=30)])

    clip = snap_candidate(
        candidate(10, 30, 80), transcript, "v", 40,
        min_len=20, max_len=20.2, padding=0, min_padding=0.1,
    )

    assert clip is not None
    assert clip.start_seconds == 9.9
    assert clip.end_seconds == 30.1
    assert clip.duration == 20.2


def test_snap_accepts_exact_minimum_length() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=10, end=29.8)])

    clip = snap_candidate(
        candidate(10, 29.8, 80), transcript, "v", 40,
        min_len=20, max_len=40, padding=0.1,
    )

    assert clip is not None
    assert clip.duration == 20


def test_snap_reduces_padding_to_minimum_only_after_boundary_fit_fails() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=0, end=89.8)])
    diagnostics = []

    clip = snap_candidate(
        candidate(0, 89.8, 80), transcript, "v", 150,
        min_len=20, max_len=90, padding=5, min_padding=0.1,
        on_diagnostic=diagnostics.append,
    )

    assert clip is not None
    assert clip.start_seconds == 0
    assert clip.end_seconds == 89.9
    assert clip.duration == 89.9
    assert diagnostics[0]["padding"] == 0.1


def test_snap_diagnostic_callback_can_report_rejection_without_rejection_callback() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="x", start=0, end=100)])
    diagnostics = []

    clip = snap_candidate(
        candidate(0, 100, 80), transcript, "v", 100,
        min_len=20, max_len=90, padding=0.5, min_padding=0.5,
        on_diagnostic=diagnostics.append,
    )

    assert clip is None
    assert diagnostics[0]["status"] == "rejected"
    assert diagnostics[0]["reason"] == "duration 100.000s exceeds max_len 90.000s"


def test_snap_keeps_rounded_times_and_display_timestamps_in_sync() -> None:
    transcript = Transcript(
        video_id="abc123",
        segments=[Segment(
            text="A clip",
            start=9.9996,
            end=40.0004,
            words=[Word(text="A", start=9.9996, end=40.0004)],
        )],
    )

    clip = snap_candidate(
        candidate(10, 40, 90), transcript, "abc123", 60, min_len=1, max_len=50,
        padding=0, source_url="https://youtu.be/abc123",
    )

    assert clip is not None
    assert clip.start_seconds == 10.0
    assert clip.start_hms == "00:00:10"
    assert clip.url_with_timestamp == "https://youtu.be/abc123?t=10"
    assert clip.end_seconds == 40.0
    assert clip.end_hms == "00:00:40"


def test_snap_preserves_order_when_nearest_boundaries_cross() -> None:
    transcript = Transcript(
        video_id="v",
        segments=[
            Segment(text="Earlier", start=10, end=20),
            Segment(text="Later", start=30, end=40),
        ],
    )

    clip = snap_candidate(candidate(29, 29.5, 90), transcript, "v", 50, min_len=1, max_len=50, padding=0)

    assert clip is not None
    assert clip.start_seconds == 30
    assert clip.end_seconds == 40


def test_snap_clamps_padding_to_video_edges() -> None:
    transcript = Transcript(video_id="v", segments=[Segment(text="Full clip", start=0, end=40)])

    clip = snap_candidate(candidate(0, 40, 90), transcript, "v", 35, min_len=20, max_len=50, padding=10)

    assert clip is not None
    assert clip.start_seconds == 0
    assert clip.end_seconds == 35
    assert clip.duration == 35


def test_unknown_deep_link_is_null() -> None:
    assert timestamp_url("https://example.com/watch/abc", "abc", 10) is None