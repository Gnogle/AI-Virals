from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from clipfinder.visual.frames import (
    detect_scene_timestamps,
    extract_frames,
    merge_ranges,
    sample_timestamps,
)


def test_candidate_ranges_expand_clamp_and_merge() -> None:
    assert merge_ranges([(5, 12), (18, 25), (50, 55)], padding=5, duration=52) == [
        (0.0, 30), (45, 52),
    ]


def test_sampling_plan_widens_interval_and_respects_hard_cap() -> None:
    timestamps = sample_timestamps([(0, 3600)], interval_seconds=5, max_frames=60)

    assert len(timestamps) <= 60
    assert timestamps[0] == 0
    assert timestamps[-1] <= 3600


@pytest.mark.parametrize(
    ("interval", "max_frames", "message"),
    [(0, 10, "interval_seconds"), (1, 0, "max_frames")],
)
def test_sampling_plan_rejects_invalid_limits(interval: float, max_frames: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sample_timestamps([(0, 10)], interval, max_frames)


def test_frame_extraction_uses_timestamped_paths_and_downscales(tmp_path: Path) -> None:
    with patch("clipfinder.visual.frames.validate_video_file"), patch(
        "clipfinder.visual.frames.require_ffmpeg", return_value=Path("ffmpeg")
    ), patch(
        "clipfinder.visual.frames.subprocess.run"
    ) as run:
        frames = extract_frames(Path("source.mp4"), [1.25, 8.5], tmp_path / "frames", max_width=640)

    assert [timestamp for timestamp, _path in frames] == [1.25, 8.5]
    assert "0000001250" in frames[0][1].name
    arguments = run.call_args_list[0].args[0]
    assert arguments[arguments.index("-ss") + 1] == "1.250"
    assert arguments[arguments.index("-vf") + 1] == "scale='min(640,iw)':-2"


def test_ffmpeg_scene_detection_parses_exact_timestamps() -> None:
    result = SimpleNamespace(returncode=0, stderr="pts_time:12.500\\npts_time:40.25")
    with patch("clipfinder.visual.frames.validate_video_file"), patch(
        "clipfinder.visual.frames.require_ffmpeg", return_value=Path("ffmpeg")
    ), patch(
        "clipfinder.visual.frames.subprocess.run", return_value=result
    ):
        timestamps = detect_scene_timestamps(Path("source.mp4"))

    assert timestamps == [12.5, 40.25]