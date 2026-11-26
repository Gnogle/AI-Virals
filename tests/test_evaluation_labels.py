import json
import re

import pytest

from clipfinder.evaluation.labels import load_labels, parse_time, skeleton_for_sources, validate_label_durations


@pytest.mark.parametrize(
    ("value", "expected"),
    [(42, 42.0), ("42.5", 42.5), ("00:41:12", 2472.0), ("01:02:03.250", 3723.25)],
)
def test_parse_time_accepts_seconds_and_timestamp_formats(value, expected) -> None:
    assert parse_time(value, "time") == expected


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "must contain a 'videos' array"),
        ({"videos": [{}]}, "videos[1].source"),
        ({"videos": [{"source": "x", "good_moments": "bad"}]}, "videos[1].good_moments"),
        ({"videos": [{"source": "x", "good_moments": [{"start": "bad", "end": 10}]}]}, "good_moments[1].start"),
        ({"videos": [{"source": "x", "good_moments": [{"start": 10, "end": 10}]}]}, "end must be after start"),
        ({"videos": [{"source": "x", "good_moments": [{"start": -1, "end": 10}]}]}, "must be non-negative"),
    ],
)
def test_load_labels_reports_video_and_moment_validation_errors(tmp_path, payload, message) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        load_labels(labels_path)


def test_load_labels_normalizes_times_and_duration_validation(tmp_path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"videos": [{
        "id": "video-1",
        "source": "sample.mp4",
        "context": "optional context",
        "good_moments": [{"start": "00:41:12", "end": "00:41:58.500", "note": "payoff"}],
    }]}), encoding="utf-8")
    labels = load_labels(labels_path)

    assert labels[0]["good_moments"][0] == {
        "start_seconds": 2472.0, "end_seconds": 2518.5, "note": "payoff",
    }
    validate_label_durations(labels, [2518.5])
    with pytest.raises(ValueError, match=r"videos\[1\]\.good_moments\[1\]\.end exceeds source duration"):
        validate_label_durations(labels, [2518.4])


def test_evaluate_init_skeleton_has_no_predictions() -> None:
    assert skeleton_for_sources(["first.mp4", "https://example.test/video"]) == {
        "videos": [
            {"source": "first.mp4", "good_moments": []},
            {"source": "https://example.test/video", "good_moments": []},
        ],
    }


def test_load_labels_accepts_windows_powershell_utf16_redirection(tmp_path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps({"videos": [{"source": "https://youtu.be/example", "good_moments": []}]}),
        encoding="utf-16",
    )

    assert load_labels(labels_path)[0]["source"] == "https://youtu.be/example"