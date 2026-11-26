from pathlib import Path
import builtins
import json
from threading import Event
from typing import Any

import pytest

from clipfinder import pipeline
from clipfinder.models import Clip, Segment, Transcript
from clipfinder.progress import AnalysisCancelled


class FakeDownloader:
    def close(self) -> None:
        self.closed = True


def test_run_analysis_reuses_transcript_and_reports_pipeline_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "local media.mp4"
    source.touch()
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / "shared-cache"
    stages: list[str] = []
    monkeypatch.setattr(pipeline, "YtDlp", FakeDownloader)
    monkeypatch.setattr(pipeline, "probe_duration", lambda _source: 120)
    monkeypatch.setattr(pipeline, "extract_thumbnail", lambda *_args: None)
    monkeypatch.setattr(pipeline, "extract_audio", lambda _source, _destination: _destination)
    monkeypatch.setattr(pipeline, "_make_provider", lambda _settings: object())
    analysis_options: dict[str, Any] = {}
    analyzed_clips: list[Clip] = []

    def fake_analysis(*_args: Any, **kwargs: Any) -> list[Any]:
        analysis_options.update(kwargs)
        kwargs["candidate_diagnostics"].append({
            "candidate_id": "ranked-01", "stage": "snap", "status": "rejected",
            "candidate_start": 10, "candidate_end": 40, "reason": "test rejection",
        })
        kwargs["on_progress"]("analyze", 50, "map progress")
        kwargs["on_progress"]("merge", 100, "merged")
        kwargs["on_progress"]("rank", 100, "ranked")
        metadata = _args[1]
        first = Clip(
            id="same-snapped-range", video_id=metadata.video_id, start_seconds=1, end_seconds=5,
            start_hms="00:00:01", end_hms="00:00:05", duration=4, score=80,
            title="First proposal", hook="Hook", reason="Reason", transcript_excerpt="Words",
        )
        analyzed_clips.extend([first, first.model_copy(update={"title": "Duplicate proposal"})])
        return analyzed_clips

    monkeypatch.setattr(pipeline, "analyze_transcript", fake_analysis)
    progress = lambda stage, _percent, _message: stages.append(stage)
    transcript = Transcript(video_id="", segments=[Segment(text="cached transcript", start=0, end=10)])

    # Discover the stable local identity once, then preseed the normal cache location.
    import hashlib

    video_id = hashlib.sha256(f"{source.resolve()}\0{source.stat().st_size}".encode("utf-8")).hexdigest()[:16]
    video_dir = cache_dir / video_id
    video_dir.mkdir(parents=True)
    transcript.video_id = video_id
    (video_dir / "transcript.json").write_text(transcript.model_dump_json(), encoding="utf-8")

    original_import = builtins.__import__

    def reject_signal_import(name, *args, **kwargs):
        if name.startswith("clipfinder.signals"):
            raise AssertionError("signals-disabled analysis must not import signal modules")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_signal_import)

    result = pipeline.run_analysis(
        {
            "source": str(source),
            "output_dir": output_dir,
            "cache_dir": cache_dir,
            "llm_provider": "local",
            "llm_model": "test-model",
            "min_len": 20,
            "max_len": 30,
            "analysis_context": "Focus on practical advice.",
            "signals": {"enabled": False},
            "visual_analysis": {"enabled": False},
        },
        on_progress=progress,
    )

    assert result["transcript"].segments[0].text == "cached transcript"
    assert len(result["clips"]) == 1
    assert result["clips"][0].title == "First proposal"
    assert set(result) == {
        "metadata", "transcript", "clips", "clips_path", "candidates_path", "warnings",
    }
    assert result["clips_path"].exists()
    assert result["candidates_path"].exists()
    diagnostics = json.loads(result["candidates_path"].read_text(encoding="utf-8"))
    assert diagnostics["candidates"][0]["reason"] == "test rejection"
    assert stages[0] == "analyze"
    assert any(item["stage"] == "analyze" for item in result["warnings"])
    assert output_dir in result["clips_path"].parents
    assert analysis_options["visual_analyzer"] is None
    assert analysis_options["context"] == "Focus on practical advice."
    assert {"download", "audio", "transcribe", "analyze", "merge", "rank", "store"} <= set(stages)


def test_run_analysis_honors_preexisting_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    downloader = FakeDownloader()
    downloader.closed = False
    monkeypatch.setattr(pipeline, "YtDlp", lambda: downloader)
    cancel_event = Event()
    cancel_event.set()

    with pytest.raises(AnalysisCancelled):
        pipeline.run_analysis({"source": "https://example.test/video", "output_dir": tmp_path}, cancel_event=cancel_event)

    assert downloader.closed is True


def test_local_whisper_memory_is_released_before_llm_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from clipfinder.signals import runner as signal_runner

    source = tmp_path / "audio.wav"
    source.touch()
    order: list[str] = []

    class FakeTranscriber:
        def transcribe(self, *_args: Any, **_kwargs: Any) -> Transcript:
            return Transcript(video_id="", segments=[Segment(text="spoken words", start=0, end=10)])

    monkeypatch.setattr(pipeline, "YtDlp", FakeDownloader)
    monkeypatch.setattr(pipeline, "probe_duration", lambda _source: 30)
    monkeypatch.setattr(pipeline, "extract_audio", lambda _source, destination: destination)
    monkeypatch.setattr(pipeline, "_make_transcriber", lambda _settings: FakeTranscriber())
    monkeypatch.setattr(pipeline, "_release_cuda_cache", lambda: order.append("release"))
    monkeypatch.setattr(pipeline, "_make_provider", lambda _settings: order.append("provider") or object())
    monkeypatch.setattr(pipeline, "analyze_transcript", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(signal_runner, "run_signal_stage", lambda *_args, **_kwargs: order.append("signals") or ([], []))

    pipeline.run_analysis({
        "source": str(source),
        "output_dir": tmp_path / "output",
        "transcriber": "local",
        "llm_provider": "local",
        "llm_model": "test-model",
        "signals": {
            "enabled": True,
            "viewer": {"enabled": False},
            "audio": {"enabled": True, "loudness": True, "silence": True, "speech_rate": False},
        },
        "visual_analysis": {"enabled": False},
    })

    assert order == ["release", "signals", "provider"]


@pytest.mark.parametrize(
    ("settings", "environment", "expected_key"),
    [
        ({"llm_provider": "openai", "llm_model": "model"}, {"OPENAI_API_KEY": "cli-key"}, "cli-key"),
        (
            {"llm_provider": "openai", "llm_model": "model", "openai_api_key": "keyring-key"},
            {"OPENAI_API_KEY": "cli-key"},
            "keyring-key",
        ),
    ],
)
def test_provider_factory_preserves_cli_environment_and_gui_keyring_credentials(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], environment: dict[str, str], expected_key: str
) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAICompatibleProvider", fake_provider)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)

    pipeline._make_provider(settings)

    assert captured["api_key"] == expected_key


def test_local_provider_factory_uses_configured_long_timeout_without_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAICompatibleProvider", fake_provider)

    pipeline._make_provider({"llm_provider": "local", "llm_model": "local-model"})

    assert captured["timeout"] == 900
    assert captured["max_retries"] == 0
    assert captured["max_tokens"] == 32768
    assert "reasoning_effort" not in captured


def test_gpt_oss_local_provider_uses_configured_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAICompatibleProvider", fake_provider)

    pipeline._make_provider({
        "llm_provider": "local", "llm_model": "openai/gpt-oss-20b", "llm_reasoning_effort": "medium",
    })

    assert captured["reasoning_effort"] == "medium"


def test_local_provider_factory_honors_timeout_override(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAICompatibleProvider", fake_provider)

    pipeline._make_provider({
        "llm_provider": "local", "llm_model": "local-model", "llm_timeout_sec": 1200,
        "llm_max_output_tokens": 2048,
    })

    assert captured["timeout"] == 1200
    assert captured["max_tokens"] == 2048


def test_custom_transcriber_factory_uses_local_whisper_api_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_transcriber(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "OpenAITranscriber", fake_transcriber)
    monkeypatch.setenv("CUSTOM_WHISPER_API_KEY", "test-key")

    pipeline._make_transcriber({"transcriber": "custom"})

    assert captured == {
        "model": "large-v3-turbo",
        "api_key": "test-key",
        "base_url": "http://127.0.0.1:8000/v1",
        "unload_after_transcription": True,
    }


def test_google_transcriber_factory_reuses_google_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_transcriber(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "GoogleAIStudioTranscriber", fake_transcriber)
    monkeypatch.setenv("GEMINI_API_KEY", "google-test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    pipeline._make_transcriber({"transcriber": "google", "transcription_model": "whisper-1"})

    assert captured == {
        "model": "gemini-3.5-transcribe",
        "api_keys": ["google-test-key"],
        "timeout_sec": 300,
    }


def test_google_transcriber_factory_passes_multiple_saved_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_transcriber(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "GoogleAIStudioTranscriber", fake_transcriber)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    pipeline._make_transcriber({
        "transcriber": "google",
        "google_api_key": "first-key",
        "google_api_key_2": "second-key",
        "transcription_model": "gemini-3.5-transcribe",
        "google_transcription_timeout_sec": 420,
    })

    assert captured == {
        "model": "gemini-3.5-transcribe",
        "api_keys": ["first-key", "second-key"],
        "timeout_sec": 420,
    }


def test_visual_provider_factory_uses_selected_lm_studio_model_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class FakeVisionProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("clipfinder.visual.providers.OpenAIVisionProvider", FakeVisionProvider, raising=False)
    provider = pipeline._make_visual_provider(
        {"provider": "local", "model": "qwen/qwen3.5-9b", "base_url": "http://10.0.0.2:1234/v1"},
        {"llm_base_url": "http://localhost:1234/v1"},
    )

    assert isinstance(provider, FakeVisionProvider)
    assert captured == {
        "model": "qwen/qwen3.5-9b",
        "base_url": "http://10.0.0.2:1234/v1",
        "api_key": None,
    }


def test_google_provider_factory_uses_google_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "GoogleAIStudioProvider", fake_provider)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")

    pipeline._make_provider({"llm_provider": "google", "llm_model": "gemini-2.5-flash"})

    assert captured == {
        "model": "gemini-2.5-flash",
        "api_key": "google-test-key",
        "api_keys": ["google-test-key"],
        "timeout": 900,
    }


def test_google_provider_factory_passes_all_saved_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "GoogleAIStudioProvider", fake_provider)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    pipeline._make_provider({
        "llm_provider": "google",
        "llm_model": "gemini-3.5-flash-lite",
        "google_api_key": "first-key",
        "google_api_keys": ["first-key", "second-key"],
    })

    assert captured == {
        "model": "gemini-3.5-flash-lite",
        "api_key": "first-key",
        "api_keys": ["first-key", "second-key"],
        "timeout": 900,
    }


def test_google_visual_provider_factory_uses_gemini_environment_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeVisionProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("clipfinder.visual.providers.GoogleAIStudioVisionProvider", FakeVisionProvider)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")

    provider = pipeline._make_visual_provider(
        {"provider": "google", "model": "gemini-2.5-flash"}, {},
    )

    assert isinstance(provider, FakeVisionProvider)
    assert captured == {
        "model": "gemini-2.5-flash",
        "api_key": "gemini-test-key",
        "api_keys": ["gemini-test-key"],
    }


def test_google_visual_provider_factory_passes_all_configured_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeVisionProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("clipfinder.visual.providers.GoogleAIStudioVisionProvider", FakeVisionProvider)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    pipeline._make_visual_provider(
        {"provider": "google", "model": "gemini-2.5-flash"},
        {"google_api_key": "first-key", "google_api_keys": ["first-key", "second-key"]},
    )

    assert captured == {
        "model": "gemini-2.5-flash",
        "api_key": "first-key",
        "api_keys": ["first-key", "second-key"],
    }