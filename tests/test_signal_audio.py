from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace
from threading import Event

import numpy as np
import pytest

from clipfinder.models import Segment, Transcript, Word
from clipfinder.progress import AnalysisCancelled
from clipfinder.scoring import apply_score_boosts
from clipfinder.signals.providers import audio


class FakeProcess:
    def __init__(self, pcm: bytes = b"", returncode: int = 0) -> None:
        self.stdout = RecordingStream(pcm)
        self.stderr = io.BytesIO(b"decode error" if returncode else b"")
        self.returncode = None
        self.final_returncode = returncode
        self.terminate_called = False
        self.kill_called = False
        self.read_sizes: list[int] = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self.final_returncode
        return self.returncode

    def terminate(self):
        self.terminate_called = True
        self.returncode = -15
        self.stdout.close()

    def kill(self):
        self.kill_called = True
        self.returncode = -9


class RecordingStream(io.BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


def fake_decode(monkeypatch, pcm: bytes, returncode: int = 0):
    process = FakeProcess(pcm, returncode)
    monkeypatch.setattr(audio, "require_ffmpeg", lambda: Path("ffmpeg"))

    def launch(command, *_args, **_kwargs):
        process.command = command
        return process

    monkeypatch.setattr(audio.subprocess, "Popen", launch)
    return process


def pcm_tone(seconds: int, amplitude: float) -> bytes:
    samples = np.full(seconds * audio.SAMPLE_RATE, round(32767 * amplitude), dtype=np.int16)
    return samples.tobytes()


def test_rms_decode_and_progress_use_one_second_samples(monkeypatch, tmp_path: Path) -> None:
    process = fake_decode(monkeypatch, pcm_tone(3, .25))
    progress = []

    levels = audio.decode_rms_db(tmp_path / "tone.wav", 3, lambda *event: progress.append(event))

    assert len(levels) == 3
    assert levels[0] == pytest.approx(20 * math.log10(.25), abs=.01)
    assert progress[-1][1] == 100
    assert process.stdout.read_sizes
    assert process.command[process.command.index("-f") + 1] == "s16le"
    assert process.command[process.command.index("-ar") + 1] == "16000"
    assert process.command[process.command.index("-ac") + 1] == "1"


def test_decode_read_size_is_fixed_independent_of_duration(monkeypatch, tmp_path: Path) -> None:
    pcm = pcm_tone(11, .2)
    process = fake_decode(monkeypatch, pcm)

    levels = audio.decode_rms_db(tmp_path / "tone.wav", 11, chunk_seconds=2)

    assert len(levels) == 11
    assert max(process.stdout.read_sizes) == audio.SAMPLE_RATE * 2 * 2
    assert len(process.stdout.read_sizes) > 1


@pytest.mark.parametrize("chunk_seconds", [1, 3, 10])
def test_decode_results_are_identical_across_chunk_boundaries(monkeypatch, tmp_path: Path, chunk_seconds: int) -> None:
    pcm = pcm_tone(7, .13) + pcm_tone(4, .47)
    fake_decode(monkeypatch, pcm)

    levels = audio.decode_rms_db(tmp_path / "tone.wav", 11, chunk_seconds=chunk_seconds)

    assert len(levels) == 11
    assert levels[:7] == pytest.approx([20 * math.log10(.13)] * 7, abs=.01)
    assert levels[7:] == pytest.approx([20 * math.log10(.47)] * 4, abs=.01)


def test_energy_surge_detects_quiet_to_loud_burst_but_not_constant_tone() -> None:
    levels = [-50.0] * 30 + [-20.0] * 5 + [-50.0] * 30
    tracks = audio.build_energy_tracks(levels, 65, 1, 20, 2, 15)
    loudness, dead_air = tracks

    assert max(item.value for item in loudness.values[30:35]) > .8
    assert max(item.value for item in loudness.values[:20]) == 0
    assert max(item.value for item in loudness.values[-20:]) == 0
    constant = audio.build_energy_tracks([-15.0] * 60, 60, 1, 30, 2, 15)[0]
    assert max(item.value for item in constant.values) == 0
    assert dead_air.role == "negative"


def test_dead_air_uses_adaptive_percentile_and_ignores_short_gaps() -> None:
    levels = [-18.0] * 10 + [-65.0] * 1 + [-18.0] * 10 + [-65.0] * 5 + [-18.0] * 10
    _, dead_air = audio.build_energy_tracks(levels, len(levels), 1, 10, 2, 15)

    assert dead_air.role == "negative"
    assert [item.value for item in dead_air.values[10:11]] == [0]
    assert [item.value for item in dead_air.values[21:26]] == [1] * 5


def test_constant_level_does_not_become_dead_air() -> None:
    _, dead_air = audio.build_energy_tracks([-20.0] * 60, 60, 1, 20, 2, 15)

    assert all(item.value == 0 for item in dead_air.values)


def test_absolute_digital_silence_is_dead_air() -> None:
    _, dead_air = audio.build_energy_tracks([-120.0] * 10, 10, 1, 20, 2, 15)

    assert all(item.value == 1 for item in dead_air.values)


def test_one_hour_energy_tracks_keep_exact_grid_alignment() -> None:
    tracks = audio.build_energy_tracks([-25.0] * 3600, 3600, 1, 300, 2, 15)

    for track in tracks:
        assert len(track.values) == 3600
        assert track.values[0].start_seconds == 0
        assert track.values[-1].end_seconds == 3600
        assert track.values[-1].start_seconds == 3599


def test_speech_rate_uses_word_timestamps_and_pause_gaps() -> None:
    transcript = Transcript(video_id="test", segments=[Segment(
        text="one two three four", start=0, end=10,
        words=[
            Word(text="one", start=0, end=.3),
            Word(text="two", start=.4, end=.7),
            Word(text="three", start=3, end=3.4),
            Word(text="four", start=3.5, end=3.8),
        ],
    )])
    context = SimpleNamespace(
        transcript=transcript, duration=10, grid_sec=1,
        settings={"audio": {"baseline_window_sec": 4, "pause_gap_sec": .8}},
    )

    rate, pauses = audio.SpeechRateProvider().compute(context)

    assert rate.available and rate.confidence == .8
    assert pauses.available
    assert max(item.value for item in pauses.values) > 0


def test_speech_rate_detects_speech_after_a_zero_baseline() -> None:
    transcript = Transcript(video_id="test", segments=[Segment(
        text="speech", start=20, end=22,
        words=[Word(text="speech", start=20, end=21)],
    )])
    context = SimpleNamespace(
        transcript=transcript, duration=30, grid_sec=1,
        settings={"audio": {"baseline_window_sec": 10, "pause_gap_sec": .8}},
    )

    rate, _ = audio.SpeechRateProvider().compute(context)

    assert rate.values[20].value == 1


def test_speech_rate_segment_fallback_is_coarser_and_lower_confidence() -> None:
    transcript = Transcript(video_id="test", segments=[
        Segment(text="fallback transcript without words", start=0, end=10),
    ])
    context = SimpleNamespace(
        transcript=transcript, duration=10, grid_sec=1,
        settings={"audio": {"baseline_window_sec": 20}},
    )

    rate, pauses = audio.SpeechRateProvider().compute(context)

    assert rate.available and rate.confidence == .4
    assert rate.native_resolution_sec == audio.SPEECH_WINDOW_SEC
    assert not pauses.available


def test_speech_rate_without_transcript_is_unavailable_not_an_error() -> None:
    context = SimpleNamespace(transcript=None, duration=20, grid_sec=1, settings={"audio": {}})

    tracks = audio.SpeechRateProvider().compute(context)

    assert tracks[0].available is False
    assert "No transcript" in tracks[0].reason


def test_cancel_terminates_ffmpeg_process(monkeypatch, tmp_path: Path) -> None:
    process = fake_decode(monkeypatch, pcm_tone(1, .2))
    event = Event()
    event.set()

    with pytest.raises(AnalysisCancelled):
        audio.decode_rms_db(tmp_path / "tone.wav", 1, cancel_event=event)

    assert process.terminate_called
    assert process.returncode is not None


def test_ffmpeg_failure_is_reported_for_runner_to_warn_on(monkeypatch, tmp_path: Path) -> None:
    fake_decode(monkeypatch, b"", returncode=1)

    with pytest.raises(RuntimeError, match="ffmpeg audio decode failed"):
        audio.decode_rms_db(tmp_path / "corrupt.wav", 1)


def test_audio_energy_provider_seeks_range_and_restores_absolute_times(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(audio, "probe_duration", lambda _path: 100)

    def decode(_path, duration, _progress, _cancel, **kwargs):
        captured.update(duration=duration, **kwargs)
        return [-30.0, -20.0]

    monkeypatch.setattr(audio, "decode_rms_db", decode)
    context = SimpleNamespace(
        audio_path=tmp_path / "audio.mp3", duration=100, grid_sec=1,
        settings={"audio": {"baseline_window_sec": 10, "dead_air_min_sec": 2, "dead_air_percentile": 15}},
        range_start_seconds=20, range_end_seconds=22, on_progress=None,
    )

    loudness, dead_air = audio.AudioEnergyProvider().compute(context)

    assert captured == {"duration": 2, "seek_start_seconds": 20, "duration_limit_seconds": 2}
    assert loudness.values[0].start_seconds == 20
    assert loudness.values[-1].end_seconds == 22
    assert dead_air.values[0].native_start_seconds == 20


def test_negative_role_cannot_be_used_as_score_boost() -> None:
    with pytest.raises(ValueError, match="negative-role"):
        apply_score_boosts(60, [{
            "source": "dead_air", "raw_boost": 10, "cap": 10,
            "min_base_score": 0, "role": "negative",
        }])


def test_yamnet_missing_model_returns_unavailable_without_importing_onnx(monkeypatch, tmp_path: Path) -> None:
    import builtins

    from clipfinder.signals.providers import sound_events

    monkeypatch.setattr(sound_events, "application_model_dir", lambda: tmp_path)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "onnxruntime":
            pytest.fail("onnxruntime must remain lazy when the model is missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    context = SimpleNamespace(settings={"audio": {"sound_events": {}}}, grid_sec=1)

    tracks = sound_events.YamnetSoundEventsProvider().compute(context)

    assert [track.name for track in tracks] == ["laughter", "applause_cheer"]
    assert all(not track.available and "signals-fetch-model yamnet" in track.reason for track in tracks)


def test_yamnet_cpu_provider_batches_frames_and_normalizes_classes(monkeypatch, tmp_path: Path) -> None:
    import sys
    from types import ModuleType

    from clipfinder.signals.providers import sound_events

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "yamnet.onnx").write_bytes(b"model")
    (model_dir / "yamnet_class_map.csv").write_text(
        "index,mid,display_name\n0,/laugh,Laughter\n1,/baby,Baby laughter\n2,/belly,Belly laugh\n"
        "3,/applause,Applause\n4,/clap,Clapping\n5,/cheer,Cheering\n6,/crowd,Crowd\n",
        encoding="utf-8",
    )
    session_options = []

    class FakeSession:
        def __init__(self, path, providers):
            session_options.append((path, providers))

        def get_inputs(self):
            return [SimpleNamespace(name="waveform")]

        def run(self, _outputs, inputs):
            count = 1 + (len(inputs["waveform"]) - sound_events.YAMNET_PATCH_SAMPLES) // sound_events.YAMNET_HOP_SAMPLES
            scores = np.zeros((count, 521), dtype=np.float32)
            scores[:, 0] = .6
            scores[:, 3] = .3
            return [scores]

    monkeypatch.setattr(sound_events, "application_model_dir", lambda: model_dir)
    monkeypatch.setattr(
        sound_events, "_sha256_file",
        lambda path: sound_events.YAMNET_MODEL_SHA256 if path.name == "yamnet.onnx" else sound_events.YAMNET_CLASS_MAP_SHA256,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ModuleType("onnxruntime"))
    sys.modules["onnxruntime"].InferenceSession = FakeSession
    required = sound_events.YAMNET_PATCH_SAMPLES + (sound_events.YAMNET_BATCH_FRAMES - 1) * sound_events.YAMNET_HOP_SAMPLES
    monkeypatch.setattr(sound_events, "_iter_float_pcm", lambda *_args: iter([np.zeros(required, dtype=np.float32)]))
    context = SimpleNamespace(
        audio_path=tmp_path / "audio.wav", duration=20, grid_sec=1, on_progress=None, warnings=[],
        settings={"audio": {"sound_events": {"enabled": True}}},
        range_start_seconds=0, range_end_seconds=None,
    )

    laughter, applause = sound_events.YamnetSoundEventsProvider().compute(context)

    assert session_options[0][1] == ["CPUExecutionProvider"]
    assert len(laughter.values) == 32
    assert laughter.values[0].value == pytest.approx(1)
    assert applause.values[0].value == pytest.approx(.5)
    assert laughter.values[0].end_seconds == pytest.approx(.96)


def test_yamnet_fetch_verifies_both_pinned_assets_before_install(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    from clipfinder.signals.providers import sound_events

    model_bytes = b"verified model"
    class_map_bytes = b"index,mid,display_name\n0,/m/laugh,Laughter\n"
    assets = {
        sound_events.YAMNET_MODEL_URL: model_bytes,
        sound_events.YAMNET_CLASS_MAP_URL: class_map_bytes,
    }
    monkeypatch.setattr(sound_events, "YAMNET_MODEL_SHA256", hashlib.sha256(model_bytes).hexdigest())
    monkeypatch.setattr(sound_events, "YAMNET_CLASS_MAP_SHA256", hashlib.sha256(class_map_bytes).hexdigest())
    monkeypatch.setattr(sound_events, "urlopen", lambda url, timeout: io.BytesIO(assets[url]))

    result = sound_events.fetch_yamnet_model(yes=True, model_dir=tmp_path)

    assert result == tmp_path / "yamnet.onnx"
    assert result.read_bytes() == model_bytes
    assert (tmp_path / "yamnet_class_map.csv").read_bytes() == class_map_bytes


def test_yamnet_fetch_rejects_hash_mismatch_and_removes_download(monkeypatch, tmp_path: Path) -> None:
    from clipfinder.signals.providers import sound_events

    monkeypatch.setattr(sound_events, "urlopen", lambda _url, timeout: io.BytesIO(b"unverified"))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sound_events.fetch_yamnet_model(yes=True, model_dir=tmp_path)

    assert not (tmp_path / "yamnet.onnx").exists()
    assert not (tmp_path / "yamnet.onnx.download").exists()


def test_yamnet_fetch_cancellation_removes_partial_download(monkeypatch, tmp_path: Path) -> None:
    from threading import Event

    from clipfinder.progress import AnalysisCancelled
    from clipfinder.signals.providers import sound_events

    cancel_event = Event()

    class CancellingResponse(io.BytesIO):
        headers = {}

        def read(self, size=-1):
            block = super().read(size)
            cancel_event.set()
            return block

    monkeypatch.setattr(sound_events, "urlopen", lambda _url, timeout: CancellingResponse(b"partial"))

    with pytest.raises(AnalysisCancelled, match="cancelled"):
        sound_events.fetch_yamnet_model(yes=True, model_dir=tmp_path, cancel_event=cancel_event)

    assert not (tmp_path / "yamnet.onnx").exists()
    assert not (tmp_path / "yamnet.onnx.download").exists()


def test_yamnet_missing_runtime_is_reported_as_unavailable(monkeypatch, tmp_path: Path) -> None:
    import builtins
    from clipfinder.signals.providers import sound_events

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "yamnet.onnx").write_bytes(b"model")
    (model_dir / "yamnet_class_map.csv").write_bytes(b"map")
    monkeypatch.setattr(sound_events, "application_model_dir", lambda: model_dir)
    monkeypatch.setattr(sound_events, "_sha256_file", lambda path: (
        sound_events.YAMNET_MODEL_SHA256 if path.name == "yamnet.onnx" else sound_events.YAMNET_CLASS_MAP_SHA256
    ))
    original_import = builtins.__import__

    def without_onnxruntime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("optional runtime absent")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_onnxruntime)
    context = SimpleNamespace(settings={"audio": {"sound_events": {}}}, grid_sec=1, warnings=[])

    tracks = sound_events.YamnetSoundEventsProvider().compute(context)

    assert all(not track.available for track in tracks)
    assert "optional onnxruntime" in context.warnings[0]["message"]


def test_yamnet_threshold_normalization_and_smoothing() -> None:
    from clipfinder.signals.providers.sound_events import _normalise_scores

    assert _normalise_scores([0, .5, 1], .1, .5, 0) == [0, 1, 1]
    smoothed = _normalise_scores([0, 1, 0], 0, 1, .96)
    assert smoothed == pytest.approx([.5, 1 / 3, .5])


@pytest.mark.parametrize("corrupt_file", ["yamnet.onnx", "yamnet_class_map.csv"])
def test_yamnet_rejects_assets_with_wrong_hash_before_inference(monkeypatch, tmp_path: Path, corrupt_file: str) -> None:
    from clipfinder.signals.providers import sound_events

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "yamnet.onnx").write_bytes(b"bad model")
    (model_dir / "yamnet_class_map.csv").write_text("index,mid,display_name\n", encoding="utf-8")
    monkeypatch.setattr(sound_events, "application_model_dir", lambda: model_dir)

    def file_hash(path: Path) -> str:
        return "bad" if path.name == corrupt_file else sound_events.YAMNET_MODEL_SHA256

    monkeypatch.setattr(sound_events, "_sha256_file", file_hash)
    context = SimpleNamespace(settings={"audio": {"sound_events": {}}}, grid_sec=1)

    tracks = sound_events.YamnetSoundEventsProvider().compute(context)

    assert all(not track.available for track in tracks)
    expected = "model SHA-256" if corrupt_file == "yamnet.onnx" else "class-map SHA-256"
    assert expected in tracks[0].reason


def test_yamnet_pcm_decode_uses_fixed_reads_and_cancels_process(monkeypatch, tmp_path: Path) -> None:
    from clipfinder.signals.providers import sound_events

    pcm = np.full(6 * sound_events.YAMNET_SAMPLE_RATE, .25, dtype="<f4").tobytes()
    process = FakeProcess(pcm)
    monkeypatch.setattr(sound_events, "require_ffmpeg", lambda: Path("ffmpeg"))

    def launch(command, *_args, **_kwargs):
        process.command = command
        return process

    monkeypatch.setattr(sound_events.subprocess, "Popen", launch)

    blocks = list(sound_events._iter_float_pcm(tmp_path / "audio.wav", 0, 6, None))

    assert sum(len(block) for block in blocks) == 6 * sound_events.YAMNET_SAMPLE_RATE
    assert max(process.stdout.read_sizes) == sound_events.PCM_CHUNK_SECONDS * sound_events.YAMNET_SAMPLE_RATE * 4
    assert process.command[process.command.index("-ar") + 1] == "16000"

    cancelled_pcm = np.full(sound_events.YAMNET_SAMPLE_RATE, .25, dtype="<f4").tobytes()
    cancelled = FakeProcess(cancelled_pcm)
    monkeypatch.setattr(sound_events.subprocess, "Popen", lambda *_args, **_kwargs: cancelled)
    event = Event()
    event.set()
    with pytest.raises(AnalysisCancelled):
        list(sound_events._iter_float_pcm(tmp_path / "audio.wav", 0, 1, event))
    assert cancelled.kill_called