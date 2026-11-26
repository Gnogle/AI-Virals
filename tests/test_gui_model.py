from PySide6.QtCore import Qt

from clipfinder.gui.models.clips_model import ClipsTableModel, format_edit_time, parse_edit_time
from clipfinder.models import Clip, ClipTrendTerm


def make_clip() -> Clip:
    return Clip(
        id="clip-1", video_id="video-1", start_seconds=10, end_seconds=40,
        start_hms="00:00:10", end_hms="00:00:40", duration=30, score=90,
        title="Moment", hook="Hook", reason="Payoff", transcript_excerpt="Words",
    )


def test_timestamp_edit_round_trip() -> None:
    assert parse_edit_time("01:02:03.450") == 3723.45
    assert format_edit_time(3723.45) == "01:02:03.450"


def test_timestamp_edit_rejects_invalid_values() -> None:
    for invalid in ("1:02:03.450", "00:60:00.000", "00:00:00", "00:00:00.00", "00:00:60.000"):
        try:
            parse_edit_time(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected {invalid!r} to be rejected")


def test_model_accepts_valid_time_edit_and_emits_change(qtbot) -> None:
    model = ClipsTableModel([make_clip()])
    changed = qtbot.waitSignal(model.clipsChanged, timeout=1000)

    assert model.setData(model.index(0, 3), "00:00:12.250", Qt.ItemDataRole.EditRole)

    changed.wait()
    clip = model.clips[0]
    assert clip.start_seconds == 12.25
    assert clip.duration == 27.75
    assert clip.start_hms == "00:00:12.250"


def test_model_rejects_malformed_and_reversed_edits(qtbot) -> None:
    model = ClipsTableModel([make_clip()])

    assert not model.setData(model.index(0, 3), "bad time", Qt.ItemDataRole.EditRole)
    assert not model.setData(model.index(0, 4), "00:00:09.000", Qt.ItemDataRole.EditRole)
    assert model.clips[0].start_seconds == 10
    assert model.clips[0].end_seconds == 40


def test_model_sorts_by_score_without_losing_clip_values(qtbot) -> None:
    lower = make_clip().model_copy(update={"id": "lower", "score": 20})
    higher = make_clip().model_copy(update={"id": "higher", "score": 95})
    model = ClipsTableModel([lower, higher])

    model.sort(1, Qt.SortOrder.DescendingOrder)

    assert [clip.id for clip in model.clips] == ["lower", "higher"]
    assert [model.clip_at(row).id for row in range(model.rowCount())] == ["higher", "lower"]
    assert model.data(model.index(0, 0)) == 2


def test_model_rejects_edit_beyond_source_duration(qtbot) -> None:
    model = ClipsTableModel([make_clip()], video_duration=50)

    assert not model.setData(model.index(0, 4), "00:01:00.000", Qt.ItemDataRole.EditRole)
    assert model.clips[0].end_seconds == 40


def test_trend_columns_display_base_score_and_sort_without_changing_saved_order(qtbot) -> None:
    lower_base = make_clip().model_copy(update={
        "id": "lower-base", "score": 90, "base_score": 55, "trend_boost": 8,
        "trend_terms": [ClipTrendTerm(term="example", qualified=True, relevance=80, signal_value=70)],
    })
    higher_base = make_clip().model_copy(update={"id": "higher-base", "score": 70, "base_score": 65})
    model = ClipsTableModel([lower_base, higher_base])

    model.sort(9, Qt.SortOrder.DescendingOrder)

    assert model.data(model.index(0, 1)) == "70"
    assert model.data(model.index(0, 9)) == "65"
    assert model.data(model.index(1, 10)) == "+8.0"
    assert model.data(model.index(1, 11)) == "1"
    assert "Base score: 55.0" in model.data(model.index(1, 1), Qt.ItemDataRole.ToolTipRole)
    assert [clip.id for clip in model.clips] == ["lower-base", "higher-base"]
    assert model.clip_at(0).id == "higher-base"


def test_timestamp_edit_and_removal_target_visible_sorted_rows(qtbot) -> None:
    lower = make_clip().model_copy(update={"id": "lower", "score": 20})
    higher = make_clip().model_copy(update={"id": "higher", "score": 95})
    model = ClipsTableModel([lower, higher])
    model.sort(1, Qt.SortOrder.DescendingOrder)

    assert model.setData(model.index(0, 3), "00:00:12.000", Qt.ItemDataRole.EditRole)
    assert model.clips[1].start_seconds == 12

    model.remove_rows([0])

    assert [clip.id for clip in model.clips] == ["lower"]