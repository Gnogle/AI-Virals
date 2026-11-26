from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from clipfinder.models import Clip, Segment, SignalPeak, SignalTrack, SignalValue, SourceMetadata, Transcript
from clipfinder.progress import AnalysisCancelled
from clipfinder.signals.cache import SIGNAL_CACHE_SCHEMA, SignalCache
from clipfinder.signals.fusion import (
    format_signal_hints,
    apply_fused_signal_scores,
    fuse_signal_tracks,
    order_signal_windows,
    score_signal_interval,
)
from clipfinder.signals.providers.chat import (
    ChatImportProvider,
    YouTubeChatReplayProvider,
    _aggregate_import,
    _aggregate_replay,
    _chat_tracks,
)
from clipfinder.signals.providers.heatmap import YouTubeHeatmapProvider
from clipfinder.signals.registry import SIGNAL_PROVIDER_REGISTRY
from clipfinder.signals.runner import run_signal_stage
from clipfinder.signals.tracks import correlate_tracks, detect_peaks, resample_track


def make_context(tmp_path: Path, **updates):
    values = {
        "metadata": SourceMetadata(video_id="video-1", title="Test", duration=12),
        "source": "https://youtu.be/video-1",
        "duration": 12.0,
        "settings": {"viewer": {"baseline_window_sec": 6, "reaction_tokens": ["lol", "pog"]}},
        "grid_sec": 1.0,
        "cache_dir": tmp_path,
        "downloader": None,
        "on_progress": None,
        "warnings": [],
    }
    values.update(updates)
    return SimpleNamespace(**values)


def test_signal_track_serializes_native_bucket_width_and_boundaries() -> None:
    track = SignalTrack(
        name="heatmap", source="youtube_heatmap", native_resolution_sec=5, grid_sec=1,
        values=[SignalValue(
            start_seconds=0, end_seconds=1, value=.6, native_bucket_sec=5,
            native_start_seconds=0, native_end_seconds=5,
        )],
    )

    sample = track.model_dump(mode="json")["values"][0]

    assert sample["native_bucket_sec"] == 5
    assert sample["native_end_seconds"] == 5


def test_resample_preserves_coarse_bucket_and_leaves_gaps_empty() -> None:
    track = SignalTrack(
        name="heatmap", source="test", native_resolution_sec=4, grid_sec=4,
        values=[
            SignalValue(start_seconds=0, end_seconds=4, value=.8, native_bucket_sec=4,
                        native_start_seconds=0, native_end_seconds=4),
            SignalValue(start_seconds=8, end_seconds=10, value=.4, native_bucket_sec=2,
                        native_start_seconds=8, native_end_seconds=10),
        ],
    )

    projected = resample_track(track, 10, 1)

    assert [item.start_seconds for item in projected.values] == [0, 1, 2, 3, 8, 9]
    assert all(item.value == .8 and item.native_bucket_sec == 4 for item in projected.values[:4])
    assert projected.native_resolution_sec == 4


def test_signal_fusion_excludes_negative_tracks_and_preserves_gaps() -> None:
    tracks = [
        SignalTrack(
            name="chat_rate", source="chat", native_resolution_sec=1, grid_sec=1,
            values=[
                SignalValue(start_seconds=0, end_seconds=1, value=.8, native_bucket_sec=1),
                SignalValue(start_seconds=2, end_seconds=3, value=.4, native_bucket_sec=1),
            ],
        ),
        SignalTrack(
            name="laughter", source="yamnet", native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=0, end_seconds=1, value=.2, native_bucket_sec=1)],
        ),
        SignalTrack(
            name="dead_air", source="audio", native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=0, end_seconds=1, value=1, native_bucket_sec=1)],
            role="negative",
        ),
        SignalTrack(
            name="missing", source="optional", native_resolution_sec=1, grid_sec=1,
            available=False,
        ),
    ]

    fused = fuse_signal_tracks(tracks, {"chat_rate": 3, "laughter": 1, "dead_air": 100})

    assert [item.start_seconds for item in fused] == [0, 2]
    assert fused[0].value == pytest.approx(.65)
    assert fused[0].evidence == {"chat_rate": .8, "laughter": .2}
    assert score_signal_interval(fused, 0, 1) == pytest.approx(.65)
    assert score_signal_interval(fused, 1, 2) is None


def test_signal_fusion_rejects_mismatched_grids() -> None:
    first = SignalTrack(
        name="a", source="test", native_resolution_sec=1, grid_sec=1,
        values=[SignalValue(start_seconds=0, end_seconds=1, value=.2, native_bucket_sec=1)],
    )
    second = SignalTrack(
        name="b", source="test", native_resolution_sec=2, grid_sec=2,
        values=[SignalValue(start_seconds=0, end_seconds=2, value=.4, native_bucket_sec=2)],
    )

    with pytest.raises(ValueError, match="same grid"):
        fuse_signal_tracks([first, second])


def test_signal_window_ordering_and_skip_protect_viewer_peak() -> None:
    from clipfinder.analysis.chunking import TranscriptWindow

    windows = [
        TranscriptWindow(index, index * 10, (index + 1) * 10, (), f"window-{index}")
        for index in range(4)
    ]
    track = SignalTrack(
        name="chat_rate", source="chat", native_resolution_sec=10, grid_sec=10,
        values=[
            SignalValue(start_seconds=0, end_seconds=10, value=.1, native_bucket_sec=10),
            SignalValue(start_seconds=10, end_seconds=20, value=.9, native_bucket_sec=10),
            SignalValue(start_seconds=20, end_seconds=30, value=.2, native_bucket_sec=10),
            SignalValue(start_seconds=30, end_seconds=40, value=.1, native_bucket_sec=10),
        ],
        peaks=[SignalPeak(
            start_seconds=30, end_seconds=40, value=.1, prominence=.1,
            native_start_seconds=30, native_end_seconds=40,
        )],
    )
    fused = fuse_signal_tracks([track])

    reordered = order_signal_windows(windows, fused, [track])
    skipped = order_signal_windows(windows, fused, [track], mode="skip", skip_fraction=.5)

    assert [window.index for window in reordered] == [1, 2, 0, 3]
    assert [window.index for window in skipped] == [1, 2, 3]
    assert "[00:00:10] fused=0.90; chat_rate=0.90" in format_signal_hints(fused, 0, 20, limit=1)


def test_signal_scoring_is_legacy_by_default_and_boosts_are_capped() -> None:
    clip = Clip(
        id="clip-1", video_id="video-1", start_seconds=0, end_seconds=10,
        start_hms="00:00:00", end_hms="00:00:10", duration=10, score=65,
        title="A moment", hook="A hook", reason="A payoff", transcript_excerpt="Words",
        base_score=60, trend_boost=5,
    )
    positive = SignalTrack(
        name="laughter", source="yamnet", native_resolution_sec=1, grid_sec=1,
        values=[SignalValue(start_seconds=0, end_seconds=10, value=1, native_bucket_sec=1)],
    )
    negative = SignalTrack(
        name="dead_air", source="audio", native_resolution_sec=1, grid_sec=1, role="negative",
        values=[SignalValue(start_seconds=0, end_seconds=10, value=1, native_bucket_sec=1)],
    )
    fused = fuse_signal_tracks([positive, negative])

    legacy = apply_fused_signal_scores([clip], fused, {"scoring": "legacy"})[0]
    boosted = apply_fused_signal_scores([clip], fused, {
        "scoring": "signal_boost", "signal_boost_weight": .15, "signal_boost_cap": 5,
        "min_transcript_score_for_signal_boost": 50, "trend_max_boost": 10,
        "min_transcript_score_for_boost": 50,
    }, max_total_boost=6)[0]

    assert legacy.score == 65
    assert legacy.start_seconds == boosted.start_seconds == 0
    assert legacy.end_seconds == boosted.end_seconds == 10
    assert legacy.signal_score == 100
    assert legacy.signal_boost == 0
    assert boosted.score == pytest.approx(66)
    assert boosted.signal_boost == pytest.approx(3)
    assert boosted.trend_boost == pytest.approx(3)
    assert boosted.boost_capped
    assert boosted.signal_evidence == {"laughter": 1}


def test_signal_cache_hit_invalidation_and_corrupt_recovery(tmp_path: Path) -> None:
    path = tmp_path / "signals.json"
    track = SignalTrack(name="heatmap", source="test", native_resolution_sec=1, grid_sec=1)
    cache = SignalCache(path, "video-1", "fp-a")
    signature = cache.signature("test", {"grid_sec": 1}, "video-1", "fp-a")
    cache.store("test", signature, [track])

    assert SignalCache(path, "video-1", "fp-a").load("test", signature) == [track]
    stale = SignalCache(path, "video-1", "fp-a")
    assert stale.load("test", cache.signature("test", {"grid_sec": 2}, "video-1", "fp-a")) is None
    assert "stale" in stale.warnings[0]["message"]
    changed_source = SignalCache(path, "video-1", "fp-b")
    assert changed_source.load("test", signature) is None
    assert changed_source.warnings

    path.write_text("{bad json", encoding="utf-8")
    corrupt = SignalCache(path, "video-1", "fp-a")
    assert corrupt.load("test", signature) is None
    assert "invalid" in corrupt.warnings[0]["message"]
    corrupt.store("test", signature, [track])
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == SIGNAL_CACHE_SCHEMA


def test_signal_cache_rejects_old_schema(tmp_path: Path) -> None:
    path = tmp_path / "signals.json"
    path.write_text(json.dumps({"schema_version": SIGNAL_CACHE_SCHEMA - 1}), encoding="utf-8")
    cache = SignalCache(path, "video-1", "fingerprint")

    assert cache.load("provider", "signature") is None
    assert "schema" in cache.warnings[0]["message"]


def test_signal_runner_uses_provider_cache_and_replays_safe_warnings(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    calls = []

    class Provider:
        name = "youtube_heatmap"
        requires = ()

        def compute(self, context, _cancel_event):
            calls.append(True)
            context.warnings.append({"stage": "signals", "level": "warning", "message": "Clamped 2 values."})
            return [SignalTrack(
                name="viewer_heatmap", source=self.name, native_resolution_sec=2, grid_sec=2,
                values=[SignalValue(start_seconds=0, end_seconds=2, value=.5, native_bucket_sec=2)],
            )]

    monkeypatch.setitem(SIGNAL_PROVIDER_REGISTRY, "youtube_heatmap", Provider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=4)
    settings = {
        "enabled": True, "grid_sec": 1,
        "viewer": {"enabled": True, "heatmap": True, "chat_replay": False, "chat_log_path": None},
    }
    cache_dir = tmp_path / "cache"

    first_tracks, first_warnings = run_signal_stage(metadata, str(source), settings, cache_dir, object())
    second_tracks, second_warnings = run_signal_stage(metadata, str(source), settings, cache_dir, object())

    assert len(calls) == 1
    assert first_tracks == second_tracks
    assert first_warnings == second_warnings
    assert "Clamped 2 values." in second_warnings[0]["message"]


def test_signal_runner_honors_cancellation_before_provider(tmp_path: Path, monkeypatch) -> None:
    class Provider:
        name = "youtube_heatmap"
        requires = ()

        def compute(self, _context, _cancel_event):
            pytest.fail("cancelled provider must not run")

    monkeypatch.setitem(SIGNAL_PROVIDER_REGISTRY, "youtube_heatmap", Provider)
    event = Event()
    event.set()

    with pytest.raises(AnalysisCancelled):
        run_signal_stage(
            SourceMetadata(video_id="video-1", title="Test", duration=4),
            "https://youtu.be/video-1",
            {"enabled": True, "viewer": {"enabled": True, "heatmap": True, "chat_replay": False}},
            tmp_path,
            object(),
            cancel_event=event,
        )


def test_audio_cache_invalidates_only_tracks_with_changed_settings(tmp_path: Path, monkeypatch) -> None:
    from clipfinder.signals.providers import audio as audio_providers

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    calls = []

    class FakeEnergyProvider:
        def compute(self, _context, _cancel_event):
            calls.append(True)
            value = len(calls) / 10
            return [
                SignalTrack(name="loudness", source="audio_energy", native_resolution_sec=1, grid_sec=1,
                            values=[SignalValue(start_seconds=0, end_seconds=1, value=value, native_bucket_sec=1)]),
                SignalTrack(name="dead_air", source="audio_energy", native_resolution_sec=1, grid_sec=1,
                            values=[SignalValue(start_seconds=0, end_seconds=1, value=value, native_bucket_sec=1)],
                            role="negative"),
            ]

    monkeypatch.setattr(audio_providers, "AudioEnergyProvider", FakeEnergyProvider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=1)
    settings = {
        "enabled": True, "grid_sec": 1,
        "viewer": {"enabled": False},
        "audio": {
            "enabled": True, "loudness": True, "silence": True, "speech_rate": False,
            "baseline_window_sec": 300, "dead_air_min_sec": 2, "dead_air_percentile": 15,
        },
    }

    first, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    cached, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    assert len(calls) == 1
    assert first == cached

    settings["audio"]["dead_air_percentile"] = 20
    changed_dead_air, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    assert len(calls) == 2
    assert next(track for track in changed_dead_air if track.name == "loudness").values[0].value == .1
    assert next(track for track in changed_dead_air if track.name == "dead_air").values[0].value == .2

    settings["audio"]["baseline_window_sec"] = 600
    changed_loudness, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    assert len(calls) == 3
    assert next(track for track in changed_loudness if track.name == "loudness").values[0].value == .3
    assert next(track for track in changed_loudness if track.name == "dead_air").values[0].value == .2


def test_audio_tracks_run_without_transcript_and_speech_skips_cleanly(tmp_path: Path, monkeypatch) -> None:
    from clipfinder.signals.providers import audio as audio_providers

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    calls = []

    class FakeEnergyProvider:
        def compute(self, _context, _cancel_event):
            calls.append("energy")
            return [SignalTrack(name=name, source="audio_energy", native_resolution_sec=1, grid_sec=1)
                    for name in ("loudness", "dead_air")]

    monkeypatch.setattr(audio_providers, "AudioEnergyProvider", FakeEnergyProvider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=4)
    settings = {
        "enabled": True, "grid_sec": 1, "viewer": {"enabled": False},
        "audio": {"enabled": True, "loudness": True, "silence": True, "speech_rate": True},
    }

    tracks, warnings = run_signal_stage(
        metadata, str(source), settings, tmp_path / "cache", None, audio_path=source, transcript=None,
    )

    assert calls == ["energy"]
    assert {track.name for track in tracks} == {"loudness", "dead_air", "speech_rate", "pause_density"}
    assert not next(track for track in tracks if track.name == "speech_rate").available
    assert any("No transcript" in warning["message"] for warning in warnings)


def test_speech_cache_invalidates_when_transcript_changes(tmp_path: Path, monkeypatch) -> None:
    from clipfinder.signals.providers import audio as audio_providers

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    calls = []

    class FakeSpeechProvider:
        def compute(self, context, _cancel_event):
            calls.append(context.transcript.segments[0].text)
            return [SignalTrack(
                name="speech_rate", source="speech_rate", native_resolution_sec=1, grid_sec=1,
                values=[SignalValue(start_seconds=0, end_seconds=1, value=len(calls) / 10, native_bucket_sec=1)],
            )]

    monkeypatch.setattr(audio_providers, "SpeechRateProvider", FakeSpeechProvider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=1)
    settings = {
        "enabled": True, "grid_sec": 1, "viewer": {"enabled": False},
        "audio": {"enabled": True, "loudness": False, "silence": False, "speech_rate": True},
    }
    cache_dir = tmp_path / "cache"
    first_transcript = Transcript(video_id="video-1", segments=[Segment(text="first", start=0, end=1)])
    second_transcript = Transcript(video_id="video-1", segments=[Segment(text="second", start=0, end=1)])

    first, _ = run_signal_stage(
        metadata, str(source), settings, cache_dir, None, audio_path=source, transcript=first_transcript,
    )
    run_signal_stage(metadata, str(source), settings, cache_dir, None, audio_path=source, transcript=first_transcript)
    second, _ = run_signal_stage(
        metadata, str(source), settings, cache_dir, None, audio_path=source, transcript=second_transcript,
    )

    assert calls == ["first", "second"]
    assert first[0].values[0].value == .1
    assert second[0].values[0].value == .2


def test_audio_failure_warns_but_speech_rate_still_runs(tmp_path: Path, monkeypatch) -> None:
    from clipfinder.signals.providers import audio as audio_providers

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")

    class FailingEnergyProvider:
        def compute(self, _context, _cancel_event):
            raise RuntimeError("synthetic ffmpeg failure")

    class SpeechProvider:
        def compute(self, _context, _cancel_event):
            return [SignalTrack(name="speech_rate", source="speech_rate", native_resolution_sec=1, grid_sec=1)]

    monkeypatch.setattr(audio_providers, "AudioEnergyProvider", FailingEnergyProvider)
    monkeypatch.setattr(audio_providers, "SpeechRateProvider", SpeechProvider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=1)
    settings = {
        "enabled": True, "grid_sec": 1, "viewer": {"enabled": False},
        "audio": {"enabled": True, "loudness": True, "silence": True, "speech_rate": True},
    }

    tracks, warnings = run_signal_stage(
        metadata, str(source), settings, tmp_path / "cache", None,
        audio_path=source, transcript=Transcript(video_id="video-1"),
    )

    assert [track.name for track in tracks] == ["speech_rate"]
    assert any("synthetic ffmpeg failure" in warning["message"] for warning in warnings)


def test_audio_disabled_does_not_import_audio_provider(tmp_path: Path, monkeypatch) -> None:
    import builtins

    class ViewerProvider:
        name = "youtube_heatmap"
        requires = ()

        def compute(self, _context, _cancel_event):
            return [SignalTrack(name="viewer_heatmap", source=self.name, native_resolution_sec=1, grid_sec=1)]

    monkeypatch.setitem(SIGNAL_PROVIDER_REGISTRY, "youtube_heatmap", ViewerProvider)
    original_import = builtins.__import__

    def reject_audio_provider(name, *args, **kwargs):
        if name == "clipfinder.signals.providers.audio":
            raise AssertionError("disabled audio substage must not import audio providers")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_audio_provider)

    tracks, _ = run_signal_stage(
        SourceMetadata(video_id="video-1", title="Test", duration=1),
        "https://youtu.be/video-1",
        {"enabled": True, "viewer": {"enabled": True, "heatmap": True, "chat_replay": False},
         "audio": {"enabled": False}},
        tmp_path, None,
    )

    assert [track.name for track in tracks] == ["viewer_heatmap"]


def test_sound_event_cache_invalidates_when_model_hash_changes(tmp_path: Path, monkeypatch) -> None:
    from clipfinder import paths
    from clipfinder.signals import runner
    from clipfinder.signals.providers import sound_events

    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / "yamnet.onnx"
    model_path.write_bytes(b"model one")
    (model_dir / "yamnet_class_map.csv").write_bytes(b"class map")
    monkeypatch.setattr(paths, "application_model_dir", lambda: model_dir)
    calls = []

    class FakeSoundEventsProvider:
        def compute(self, context, _cancel_event):
            calls.append(True)
            return [SignalTrack(
                name="laughter", source="yamnet_onnx", native_resolution_sec=.48, grid_sec=1,
                values=[SignalValue(start_seconds=0, end_seconds=1, value=len(calls) / 10, native_bucket_sec=.48)],
            )]

    monkeypatch.setattr(sound_events, "YamnetSoundEventsProvider", FakeSoundEventsProvider)
    metadata = SourceMetadata(video_id="video-1", title="Test", duration=1)
    settings = {
        "enabled": True, "grid_sec": 1, "viewer": {"enabled": False},
        "audio": {
            "enabled": True, "loudness": False, "silence": False, "speech_rate": False,
            "sound_events": {"enabled": True},
        },
    }

    first, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)
    model_path.write_bytes(b"model two")
    changed, _ = run_signal_stage(metadata, str(source), settings, tmp_path / "cache", None, audio_path=source)

    assert len(calls) == 2
    assert first[0].values[0].value == .1
    assert changed[0].values[0].value == .2


def test_sound_event_cancellation_is_not_swallowed(tmp_path: Path, monkeypatch) -> None:
    from clipfinder.signals.providers import sound_events

    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")

    class CancelledProvider:
        def compute(self, _context, _cancel_event):
            raise AnalysisCancelled("cancelled during YAMNet inference")

    monkeypatch.setattr(sound_events, "YamnetSoundEventsProvider", CancelledProvider)
    settings = {
        "enabled": True, "grid_sec": 1, "viewer": {"enabled": False},
        "audio": {
            "enabled": True, "loudness": False, "silence": False, "speech_rate": False,
            "sound_events": {"enabled": True},
        },
    }

    with pytest.raises(AnalysisCancelled, match="during YAMNet"):
        run_signal_stage(
            SourceMetadata(video_id="video-1", title="Test", duration=1),
            str(source), settings, tmp_path / "cache", None, audio_path=source,
        )


def test_heatmap_sorts_clamps_and_detects_peaks_against_local_baseline(tmp_path: Path) -> None:
    context = make_context(tmp_path, duration=12.0, metadata=SourceMetadata(
        video_id="video-1", title="Test", duration=12,
        heatmap=[
            {"start_time": 8, "end_time": 12, "value": .2},
            {"start_time": 7, "end_time": 8, "value": .2},
            {"start_time": 6, "end_time": 7, "value": 1.4},
            {"start_time": 4, "end_time": 6, "value": .2},
            {"start_time": 0, "end_time": 4, "value": .2},
        ],
    ))

    track = YouTubeHeatmapProvider().compute(context, None)[0]

    assert track.values[0].start_seconds == 0
    assert track.values[-1].native_end_seconds == 12
    assert all(0 <= item.value <= 1 for item in track.values)
    assert "Clamped 1" in context.warnings[0]["message"]
    assert len(track.peaks) == 1
    assert (track.peaks[0].native_start_seconds, track.peaks[0].native_end_seconds) == (6, 7)


def test_heatmap_absence_is_unavailable_not_an_exception(tmp_path: Path) -> None:
    track = YouTubeHeatmapProvider().compute(make_context(tmp_path), None)[0]

    assert track.available is False
    assert "No yt-dlp viewer heatmap" in track.reason


def test_rolling_baseline_avoids_smooth_early_video_bias() -> None:
    values = [1.0, .95, .9, .85, .8, .75, .7, .65]
    track = SignalTrack(
        name="viewer_heatmap", source="test", native_resolution_sec=1, grid_sec=1,
        values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=1)
                for i, value in enumerate(values)],
    )

    assert detect_peaks(track, 6, .12, 2) == []


def test_peak_baseline_does_not_cross_track_gaps() -> None:
    track = SignalTrack(
        name="heatmap", source="test", native_resolution_sec=1, grid_sec=1,
        values=[
            SignalValue(start_seconds=0, end_seconds=1, value=.1, native_bucket_sec=1),
            SignalValue(start_seconds=1, end_seconds=2, value=.1, native_bucket_sec=1),
            SignalValue(start_seconds=100, end_seconds=101, value=.9, native_bucket_sec=1),
            SignalValue(start_seconds=101, end_seconds=102, value=.8, native_bucket_sec=1),
            SignalValue(start_seconds=102, end_seconds=103, value=.1, native_bucket_sec=1),
        ],
    )

    assert detect_peaks(track, 10, .12, 2) == []


def test_coarse_native_heatmap_bucket_produces_one_peak_not_grid_duplicates() -> None:
    coarse = SignalTrack(
        name="viewer_heatmap", source="youtube_heatmap", native_resolution_sec=100, grid_sec=100,
        values=[
            SignalValue(start_seconds=0, end_seconds=100, value=.1, native_bucket_sec=100,
                        native_start_seconds=0, native_end_seconds=100),
            SignalValue(start_seconds=100, end_seconds=200, value=1, native_bucket_sec=100,
                        native_start_seconds=100, native_end_seconds=200),
            SignalValue(start_seconds=200, end_seconds=300, value=.1, native_bucket_sec=100,
                        native_start_seconds=200, native_end_seconds=300),
        ],
    )

    peaks = detect_peaks(resample_track(coarse, 300, 1), 600, .12, 30)

    assert len(peaks) == 1
    assert (peaks[0].native_start_seconds, peaks[0].native_end_seconds) == (100, 200)


def test_chat_replay_streams_jsonl_and_reports_negative_offsets(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "replay.live_chat.json"
    events = [
        {"replayChatItemAction": {"videoOffsetTimeMsec": "1000", "actions": [{
            "addChatItemAction": {"item": {"liveChatTextMessageRenderer": {
                "message": {"runs": [{"text": "lol hello"}]}, "authorName": {"simpleText": "PRIVATE USER"},
            }}}
        }]}},
        {"replayChatItemAction": {"videoOffsetTimeMsec": "-500", "actions": [{
            "addChatItemAction": {"item": {"liveChatTextMessageRenderer": {
                "message": {"runs": [{"text": "pre-stream"}]},
            }}}
        }]}},
        {"replayChatItemAction": {"videoOffsetTimeMsec": "5000", "actions": [{
            "addChatItemAction": {"item": {"liveChatTextMessageRenderer": {
                "message": {"runs": [{"text": "after end"}]},
            }}}
        }]}}
    ]
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: pytest.fail("whole-file read is forbidden"))

    aggregates, report = _aggregate_replay(path, 4, 1, {"reaction_tokens": ["lol"]}, None)

    assert aggregates["message_counts"] == [0, 1, 0, 0]
    assert aggregates["reaction_counts"] == [0, 1, 0, 0]
    assert "before the media start" in report
    assert "after the media end" in report


def test_correlate_tracks_reports_positive_lag_when_b_follows_a() -> None:
    values_a = [0, .25, 0, .75, 0, .5, 0, 0, 1, 0]
    values_b = [0, 0, 0, *values_a[:-3]]
    tracks = [
        SignalTrack(
            name=name, source=name, native_resolution_sec=1, grid_sec=1,
            values=[SignalValue(start_seconds=i, end_seconds=i + 1, value=value, native_bucket_sec=1)
                    for i, value in enumerate(values)],
        )
        for name, values in (("a", values_a), ("b", values_b))
    ]

    result = correlate_tracks(tracks[0], tracks[1], max_lag_sec=4)

    assert result.best_lag_sec == 3
    assert result.correlation_at_best == pytest.approx(1)


def test_replay_chat_provider_deletes_raw_file_by_default(tmp_path: Path) -> None:
    paths: list[Path] = []

    class Downloader:
        def download_live_chat(self, _source, output_dir):
            path = output_dir / "video.live_chat.json"
            event = {"replayChatItemAction": {
                "videoOffsetTimeMsec": "1000",
                "actions": [{"addChatItemAction": {"item": {
                    "liveChatTextMessageRenderer": {"message": {"runs": [{"text": "hello"}]}}
                }}}],
            }}
            path.write_text(json.dumps(event), encoding="utf-8")
            paths.append(path)
            return path

    context = make_context(
        tmp_path,
        metadata=SourceMetadata(video_id="video-1", title="Test", duration=12, subtitle_languages=["live_chat"]),
        downloader=Downloader(),
    )

    tracks = YouTubeChatReplayProvider().compute(context, None)

    assert [track.name for track in tracks] == ["chat_rate", "chat_reaction_share"]
    assert not paths[0].exists()
    assert all("PRIVATE USER" not in track.model_dump_json() for track in tracks)


@pytest.mark.parametrize(
    ("suffix", "content", "expected_messages", "expected_bad"),
    [
        (".csv", "timestamp,text\n00:00:01.250,lol\nbad,nope\n", 1, 1),
        (".json", '[{"timestamp":2,"text":"pog"},{"timestamp":"bad"}]', 1, 1),
    ],
)
def test_chat_import_accepts_csv_and_json_and_counts_bad_rows(
    tmp_path: Path, suffix: str, content: str, expected_messages: int, expected_bad: int,
) -> None:
    path = tmp_path / f"chat{suffix}"
    path.write_text(content, encoding="utf-8")

    buckets, bad_rows = _aggregate_import(path, 12, 1, {"reaction_tokens": ["lol", "pog"]}, None)

    assert sum(buckets["message_counts"]) == expected_messages
    assert bad_rows == expected_bad


def test_chat_import_warns_and_persists_aggregates_only(tmp_path: Path) -> None:
    path = tmp_path / "chat.csv"
    path.write_text("timestamp,text,username\n1,SECRET CHAT,PRIVATE USER\nbad,nope,PRIVATE USER\n", encoding="utf-8")
    context = make_context(tmp_path, settings={"viewer": {"chat_log_path": str(path), "reaction_tokens": []}})

    tracks = ChatImportProvider().compute(context, None)
    cache = SignalCache(tmp_path / "signals.json", "video-1", "fingerprint")
    cache.store("chat_import", "signature", tracks)
    cached_text = (tmp_path / "signals.json").read_text(encoding="utf-8")

    assert "Skipped 1 malformed" in context.warnings[0]["message"]
    assert "SECRET CHAT" not in cached_text
    assert "PRIVATE USER" not in cached_text


def test_chat_rate_and_reaction_normalization_boundaries() -> None:
    tracks = _chat_tracks(
        SimpleNamespace(duration=4, grid_sec=1),
        "test",
        {"message_counts": [1, 1, 4, 0], "reaction_counts": [0, 1, 2, 0]},
        {"baseline_window_sec": 1},
    )

    assert tracks[0].values[1].value == 0
    assert tracks[0].values[2].value == 1
    assert tracks[1].values[1].value == 1
    assert tracks[1].values[2].value == .5