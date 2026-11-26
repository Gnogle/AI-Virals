from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from types import SimpleNamespace

from clipfinder.gui.widgets.signal_timeline import SignalTimeline, downsample_track
from clipfinder.models import SignalTrack, SignalValue


def make_track(name: str, count: int, bucket: float = 1.0, value: float = 0.8) -> SignalTrack:
    return SignalTrack(
        name=name,
        source="test",
        native_resolution_sec=bucket,
        grid_sec=1,
        values=[
            SignalValue(
                start_seconds=index * bucket,
                end_seconds=(index + 1) * bucket,
                value=value,
                native_bucket_sec=bucket,
                native_start_seconds=index * bucket,
                native_end_seconds=(index + 1) * bucket,
            )
            for index in range(count)
        ],
    )


def test_timeline_starts_hidden_and_shows_tracks(qtbot) -> None:
    timeline = SignalTimeline()
    qtbot.addWidget(timeline)

    assert not timeline.isVisible()
    timeline.set_tracks([make_track("youtube_heatmap", 3, 10)], 30)

    assert timeline.isVisible()
    assert timeline.canvas.tracks[0].values[0].native_bucket_sec == 10


def test_downsampling_bounds_points_and_keeps_native_extent() -> None:
    track = downsample_track(make_track("youtube_heatmap", 10001, 5), max_points=2500)

    assert len(track.values) <= 2500
    assert track.values[0].start_seconds == 0
    assert track.values[0].end_seconds == 25
    assert track.values[0].native_bucket_sec == 5


def test_timeline_paints_dead_air_as_a_distinct_negative_region(qtbot) -> None:
    timeline = SignalTimeline()
    qtbot.addWidget(timeline)
    timeline.resize(800, 180)
    timeline.set_tracks([make_track("loudness", 1), make_track("dead_air", 1, value=0.2)], 1)
    qtbot.wait(10)
    image = timeline.canvas.grab().toImage()
    positive = image.pixelColor(400, 20)
    row_height = max(16, (timeline.canvas.height() - 4) / 2)
    dead_air_top = round(2 + row_height + 3)
    dead_air_bottom = round(2 + 2 * row_height - 5)
    negative = image.pixelColor(400, dead_air_top)

    assert positive != negative
    assert negative == QColor("#d96b5f")
    assert image.pixelColor(400, dead_air_bottom) != QColor("#d96b5f")


def test_timeline_click_maps_visible_position_to_media_time(qtbot) -> None:
    timeline = SignalTimeline()
    qtbot.addWidget(timeline)
    timeline.resize(800, 180)
    timeline.set_tracks([make_track("youtube_heatmap", 100)], 100)
    timeline.set_clip(40, 50)
    timeline.context_seconds.setValue(10)
    qtbot.wait(10)
    canvas = timeline.canvas
    midpoint = 132 + max(1, canvas.width() - 136) // 2
    with qtbot.waitSignal(timeline.seekRequested, timeout=1000) as emitted:
        qtbot.mouseClick(
            canvas, Qt.MouseButton.LeftButton,
            pos=canvas.rect().center().__class__(midpoint, canvas.rect().center().y()),
        )

    assert emitted.args[0] == 45


def test_unavailable_track_is_grey_and_exposes_its_reason(qtbot) -> None:
    track = SignalTrack(
        name="youtube_heatmap", source="youtube", native_resolution_sec=1, grid_sec=1,
        available=False, reason="No replay heatmap for this video.",
    )
    timeline = SignalTimeline()
    qtbot.addWidget(timeline)
    timeline.resize(800, 180)
    timeline.set_tracks([track], 100)
    timeline.show()
    qtbot.wait(10)
    timeline.canvas.mouseMoveEvent(SimpleNamespace(position=lambda: timeline.canvas.rect().center().__class__(140, 10)))

    assert "No replay heatmap" in timeline.canvas.toolTip()
    image = timeline.canvas.grab().toImage()
    assert image.pixelColor(400, 50) == timeline.palette().mid().color()