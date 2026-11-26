from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from clipfinder.models import Segment
from clipfinder.transcribe.base import deduplicate_segments
from clipfinder.transcribe.openai_api import (
    MAX_TRANSCRIPTION_UPLOAD_BYTES,
    OpenAITranscriber,
    chunk_offset,
)
from clipfinder.transcribe.local_whisper import FasterWhisperTranscriber
from clipfinder.transcribe.google_ai_studio import GoogleAIStudioTranscriber, _run_with_hard_timeout


def _blocking_worker(_result_pipe) -> None:
    from threading import Event

    Event().wait(30)


def _large_payload_worker(result_pipe) -> None:
    result_pipe.send(("ok", "x" * (2 * 1024 * 1024)))
    result_pipe.close()


def test_chunk_offset_adds_chunk_start() -> None:
    assert chunk_offset(12.5, 600) == 612.5


def test_api_transcriber_configures_openai_compatible_server(monkeypatch) -> None:
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai))

    OpenAITranscriber(base_url="http://127.0.0.1:8000/v1", api_key="local-key")

    assert captured == {"api_key": "local-key", "base_url": "http://127.0.0.1:8000/v1"}


def test_api_transcriber_rejects_chunk_over_shared_upload_limit(tmp_path: Path) -> None:
    chunk = tmp_path / "oversized.mp3"
    chunk.write_bytes(b"x" * (1024 * 1024 + 1))
    client = Mock()
    transcriber = OpenAITranscriber(client=client, max_upload_bytes=1024 * 1024)

    with pytest.raises(ValueError, match="exceeding the 1 MiB upload limit"):
        transcriber._transcribe_chunk(chunk, None)

    client.audio.transcriptions.create.assert_not_called()


def test_openai_and_custom_api_share_default_upload_limit() -> None:
    hosted = OpenAITranscriber(client=Mock())
    custom = OpenAITranscriber(client=Mock(), base_url="http://127.0.0.1:8000/v1")

    assert MAX_TRANSCRIPTION_UPLOAD_BYTES == 25 * 1024 * 1024
    assert hosted.max_upload_bytes == custom.max_upload_bytes == MAX_TRANSCRIPTION_UPLOAD_BYTES


def test_deduplicate_segments_removes_repeated_overlap_text() -> None:
    segments = [
        {"text": " repeated words ", "start": 599, "end": 602, "words": []},
        {"text": "repeated words", "start": 599.2, "end": 602.1, "words": []},
        {"text": "New sentence", "start": 603, "end": 605, "words": []},
    ]

    result = deduplicate_segments(segments)

    assert [segment["text"] for segment in result] == [" repeated words ", "New sentence"]


def test_deduplicate_segments_keeps_close_but_non_overlapping_repetition() -> None:
    segments = [
        {"text": "yes", "start": 10.0, "end": 10.2, "words": []},
        {"text": "yes", "start": 10.5, "end": 10.7, "words": []},
    ]

    result = deduplicate_segments(segments)

    assert len(result) == 2


def test_api_transcriber_offsets_and_deduplicates_chunks(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    client = Mock()
    transcriber = OpenAITranscriber(client=client)
    transcriber._transcribe_chunk = Mock(side_effect=[
        SimpleNamespace(language="en", segments=[{"text": "hello", "start": 0, "end": 1, "words": []}]),
        SimpleNamespace(language="en", segments=[{"text": "hello", "start": 0, "end": 1, "words": []}]),
    ])
    chunks = [(tmp_path / "chunk1.mp3", 0), (tmp_path / "chunk2.mp3", 0.2)]

    with patch("clipfinder.transcribe.openai_api.split_audio", return_value=chunks):
        transcript = transcriber.transcribe(audio, "video", "auto")

    assert len(transcript.segments) == 1
    assert transcript.segments[0] == Segment(text="hello", start=0, end=1, words=[])
    assert transcript.language == "en"


def test_custom_api_transcriber_unloads_after_all_chunks(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    transcriber = OpenAITranscriber(
        client=Mock(),
        base_url="http://127.0.0.1:8000/v1/",
        api_key="local-secret",
        unload_after_transcription=True,
    )
    transcriber._transcribe_chunk = Mock(side_effect=[
        SimpleNamespace(language="en", segments=[]),
        SimpleNamespace(language="en", segments=[]),
    ])
    chunks = [(tmp_path / "chunk1.mp3", 0), (tmp_path / "chunk2.mp3", 60)]
    unload_response = Mock()
    unload_response.__enter__ = Mock(return_value=unload_response)
    unload_response.__exit__ = Mock(return_value=False)

    with (
        patch("clipfinder.transcribe.openai_api.split_audio", return_value=chunks),
        patch("clipfinder.transcribe.openai_api.urlopen", return_value=unload_response) as unload,
    ):
        transcript = transcriber.transcribe(audio, "video")

    assert transcript.video_id == "video"
    assert transcriber._transcribe_chunk.call_count == 2
    request = unload.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:8000/v1/models/unload"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer local-secret"
    assert unload.call_args.kwargs == {"timeout": 10}


def test_custom_api_unload_failure_does_not_discard_transcript(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    transcriber = OpenAITranscriber(
        client=Mock(),
        base_url="http://127.0.0.1:8000/v1",
        unload_after_transcription=True,
    )
    transcriber._transcribe_chunk = Mock(
        return_value=SimpleNamespace(language="en", segments=[]),
    )

    with (
        patch("clipfinder.transcribe.openai_api.split_audio", return_value=[(audio, 0)]),
        patch("clipfinder.transcribe.openai_api.urlopen", side_effect=OSError("server offline")),
    ):
        transcript = transcriber.transcribe(audio, "video")

    assert transcript.video_id == "video"
    assert "keeping completed transcript" in caplog.text


def test_api_transcriber_uses_distinct_chunk_cache_for_chunk_settings(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    cache_dirs: list[Path] = []

    def record_chunks(_audio, chunk_dir, **_kwargs):
        cache_dirs.append(chunk_dir)
        return [(tmp_path / "chunk.mp3", 0)]

    with patch("clipfinder.transcribe.openai_api.split_audio", side_effect=record_chunks):
        for chunk_seconds in (600, 300):
            transcriber = OpenAITranscriber(client=Mock(), chunk_seconds=chunk_seconds)
            transcriber._transcribe_chunk = Mock(return_value=SimpleNamespace(language="en", segments=[]))
            transcriber.transcribe(audio, "video")

    assert cache_dirs[0] != cache_dirs[1]


def test_google_transcriber_requests_word_timestamps_and_restores_offsets(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    upload = SimpleNamespace(uri="files/chunk", mime_type="audio/mpeg", name="files/chunk")
    annotation = SimpleNamespace(
        type="word_info", text="hello", start_offset="1.25s", end_offset="1.75s"
    )
    response = SimpleNamespace(steps=[SimpleNamespace(content=[SimpleNamespace(annotations=[annotation])])])
    client = Mock()
    client.files.upload.return_value = upload
    client.interactions.create.return_value = response
    transcriber = GoogleAIStudioTranscriber(client=client)
    chunks = [(tmp_path / "chunk1.mp3", 0), (tmp_path / "chunk2.mp3", 50)]

    with patch("clipfinder.transcribe.google_ai_studio.split_audio", return_value=chunks):
        transcript = transcriber.transcribe(audio, "video", "en-US")

    assert [segment.start for segment in transcript.segments] == [1.25, 51.25]
    assert [segment.words[0].end for segment in transcript.segments] == [1.75, 51.75]
    assert transcript.language == "en-US"
    assert client.interactions.create.call_args.kwargs == {
        "model": "gemini-3.5-transcribe",
        "input": [{"type": "audio", "uri": "files/chunk", "mime_type": "audio/mpeg"}],
        "generation_config": {
            "transcription_config": {
                "mode": {"type": "verbatim", "timestamp_granularities": ["word"]},
                "language_codes": ["en-US"],
            }
        },
        "timeout": 300,
    }
    assert client.files.upload.call_args.kwargs["config"]["http_options"]["timeout"] == 300_000
    assert client.files.delete.call_count == 2


def test_google_transcriber_rotates_key_after_quota_error(tmp_path: Path) -> None:
    transcriber = GoogleAIStudioTranscriber(client=Mock(), retries=2)
    first = Mock()
    second = Mock()
    first.files.upload.return_value = SimpleNamespace(uri="files/first", mime_type="audio/mpeg", name="first")
    second.files.upload.return_value = SimpleNamespace(uri="files/second", mime_type="audio/mpeg", name="second")
    first.interactions.create.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED: peak input tokens per minute")
    expected = object()
    second.interactions.create.return_value = expected
    transcriber.clients = [first, second]

    result = transcriber._transcribe_chunk(tmp_path / "chunk.mp3", None, None)

    assert result is expected
    assert first.interactions.create.call_count == 1
    assert second.interactions.create.call_count == 1
    assert first.files.delete.call_args.kwargs == {"name": "first"}
    assert transcriber._active_client_index == 1


def test_google_transcriber_rotates_key_after_request_timeout(tmp_path: Path) -> None:
    transcriber = GoogleAIStudioTranscriber(client=Mock(), retries=0)
    first = Mock()
    second = Mock()
    first.files.upload.return_value = SimpleNamespace(uri="files/first", mime_type="audio/mpeg")
    first.interactions.create.side_effect = TimeoutError("request timed out")
    second.interactions.create.return_value = object()
    second.files.upload.return_value = SimpleNamespace(uri="files/second", mime_type="audio/mpeg")
    transcriber.clients = [first, second]
    progress: list[tuple[str, int, str]] = []

    result = transcriber._transcribe_chunk(
        tmp_path / "chunk.mp3", None, None,
        on_progress=lambda *item: progress.append(item), chunk_number=1, chunk_count=32,
    )

    assert result is second.interactions.create.return_value
    assert first.interactions.create.call_args.kwargs["timeout"] == 300
    assert first.interactions.create.call_count == 1
    assert second.files.upload.call_count == 1
    assert transcriber._active_client_index == 1
    assert any("timeout" in item[2].lower() and "switching to key 2" in item[2] for item in progress)
    assert any("timeout during Gemini transcription request" in item[2] for item in progress)


def test_google_transcriber_rotates_after_isolated_worker_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from google import genai

    first = Mock()
    second = Mock()
    first.files.upload.return_value = SimpleNamespace(uri="files/first", mime_type="audio/mpeg")
    second.files.upload.return_value = SimpleNamespace(uri="files/second", mime_type="audio/mpeg")
    client_factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(genai, "Client", client_factory)
    transcriber = GoogleAIStudioTranscriber(api_keys=["key-one", "key-two"], retries=0, timeout_sec=1)
    worker = Mock(side_effect=[TimeoutError("hard worker deadline"), {"steps": []}])
    monkeypatch.setattr("clipfinder.transcribe.google_ai_studio._run_with_hard_timeout", worker)

    result = transcriber._transcribe_chunk(tmp_path / "chunk.mp3", None, None)

    assert result == {"steps": []}
    assert worker.call_args_list[0].args[1][0] == "key-one"
    assert worker.call_args_list[1].args[1][0] == "key-two"
    assert transcriber._active_client_index == 1


def test_google_transcriber_configures_sdk_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(genai, "Client", factory)

    GoogleAIStudioTranscriber(api_keys=["key-one", "key-two"], timeout_sec=120)

    assert factory.call_count == 2
    assert all(call.kwargs["http_options"].timeout == 120_000 for call in factory.call_args_list)


def test_hard_timeout_terminates_blocked_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    receive_pipe = Mock()
    receive_pipe.poll.return_value = False
    worker_pipe = Mock()
    process = Mock()
    process.pid = 123
    process.exitcode = None
    process.is_alive.return_value = True

    def terminate() -> None:
        process.is_alive.return_value = False

    process.terminate.side_effect = terminate
    context = Mock()
    context.Pipe.return_value = (receive_pipe, worker_pipe)
    context.Process.return_value = process
    monkeypatch.setattr("clipfinder.transcribe.google_ai_studio.multiprocessing.get_context", lambda _kind: context)

    with pytest.raises(TimeoutError, match="local request worker was terminated"):
        _run_with_hard_timeout(Mock(), (), timeout_sec=1)

    process.start.assert_called_once()
    receive_pipe.poll.assert_called_once_with(1)
    process.terminate.assert_called_once()
    receive_pipe.close.assert_called_once()
    worker_pipe.close.assert_called()


def test_hard_timeout_kills_real_spawned_worker() -> None:
    with pytest.raises(TimeoutError, match="local request worker was terminated"):
        _run_with_hard_timeout(_blocking_worker, (), timeout_sec=1)


def test_hard_timeout_receives_large_worker_result_before_join() -> None:
    result = _run_with_hard_timeout(_large_payload_worker, (), timeout_sec=5)

    assert len(result) == 2 * 1024 * 1024


def test_google_transcriber_reports_rotation_and_redacts_key(tmp_path: Path) -> None:
    first_key = "secret-key-one"
    transcriber = GoogleAIStudioTranscriber(api_keys=[first_key, "secret-key-two"], client=Mock(), retries=1)
    first = Mock()
    second = Mock()
    first.files.upload.return_value = SimpleNamespace(uri="files/first", mime_type="audio/mpeg", name="first")
    second.files.upload.return_value = SimpleNamespace(uri="files/second", mime_type="audio/mpeg", name="second")
    first.files.upload.side_effect = RuntimeError(f"429 RESOURCE_EXHAUSTED key={first_key}")
    second.interactions.create.return_value = object()
    transcriber.clients = [first, second]
    progress: list[tuple[str, int, str]] = []

    transcriber._transcribe_chunk(
        tmp_path / "chunk.mp3", None, None, on_progress=lambda *item: progress.append(item),
        chunk_number=1, chunk_count=32,
    )

    messages = [message for stage, _percent, message in progress if stage == "transcribe"]
    assert any("Uploading audio for transcription chunk 1 of 32 with key 1 of 2" in message for message in messages)
    assert any("quota error during audio upload" in message and "switching to key 2" in message for message in messages)
    assert not first.interactions.create.called
    assert any("Submitting Gemini transcription request" in message and "key 2 of 2" in message for message in messages)
    assert all(first_key not in message for message in messages)


def test_google_transcriber_reports_non_quota_failure_details(tmp_path: Path) -> None:
    client = Mock()
    client.files.upload.side_effect = RuntimeError("invalid audio payload")
    transcriber = GoogleAIStudioTranscriber(client=client, retries=0)
    progress: list[tuple[str, int, str]] = []

    with pytest.raises(RuntimeError, match="invalid audio payload"):
        transcriber._transcribe_chunk(
            tmp_path / "chunk.mp3", None, None,
            on_progress=lambda *item: progress.append(item), chunk_number=3, chunk_count=32,
        )

    assert any("Google transcription failed during audio upload on chunk 3 of 32" in item[2] for item in progress)
    assert any("RuntimeError: invalid audio payload" in item[2] for item in progress)


def test_google_transcriber_resumes_from_cached_completed_chunk(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    chunks = [(tmp_path / "chunk1.mp3", 0), (tmp_path / "chunk2.mp3", 50)]
    annotation = SimpleNamespace(
        type="word_info", text="hello", start_offset="1.25s", end_offset="1.75s"
    )
    response = SimpleNamespace(steps=[SimpleNamespace(content=[SimpleNamespace(annotations=[annotation])])])
    client = Mock()
    client.files.upload.return_value = SimpleNamespace(uri="files/chunk", mime_type="audio/mpeg", name="upload")
    client.interactions.create.side_effect = [response, RuntimeError("non-retryable error"), response]
    transcriber = GoogleAIStudioTranscriber(client=client, retries=0)

    with patch("clipfinder.transcribe.google_ai_studio.split_audio", return_value=chunks):
        with pytest.raises(RuntimeError, match="non-retryable"):
            transcriber.transcribe(audio, "resume-video", "en-US")
        transcript = transcriber.transcribe(audio, "resume-video", "en-US")

    assert client.interactions.create.call_count == 3
    assert [segment.start for segment in transcript.segments] == [1.25, 51.25]


def test_google_transcriber_discards_reversed_word_time_from_cached_chunk(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    audio.touch()
    chunk_path = tmp_path / "chunk.mp3"
    cached_segments = [{
        "text": "Some transcript text",
        "start": 3400.0,
        "end": 3420.0,
        "words": [{"text": "E", "start": 3414.9, "end": 3405.3}],
    }]
    transcriber = GoogleAIStudioTranscriber(client=Mock())

    with (
        patch("clipfinder.transcribe.google_ai_studio.split_audio", return_value=[(chunk_path, 0)]),
        patch("clipfinder.transcribe.google_ai_studio._load_chunk_cache", return_value=cached_segments),
        patch("clipfinder.transcribe.google_ai_studio._save_chunk_cache") as save_cache,
    ):
        transcript = transcriber.transcribe(audio, "cached-invalid-video")

    assert len(transcript.segments) == 1
    assert transcript.segments[0].text == "Some transcript text"
    assert transcript.segments[0].words == []
    assert save_cache.called


def test_local_transcriber_converts_word_timestamps_without_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model = Mock()
    fake_model.transcribe.return_value = (
        iter([SimpleNamespace(
            text=" hello",
            start=0.1,
            end=1.0,
            words=[SimpleNamespace(word=" hello", start=0.1, end=0.5)],
        )]),
        SimpleNamespace(language="en"),
    )
    fake_module = SimpleNamespace(WhisperModel=Mock(return_value=fake_model))
    audio = tmp_path / "audio.mp3"
    audio.touch()
    progress_updates = []
    monkeypatch.setattr(sys, "stderr", None)

    with patch.dict(sys.modules, {"faster_whisper": fake_module}):
        transcriber = FasterWhisperTranscriber(model_size="small", device="cpu")
        transcript = transcriber.transcribe(
            audio, "video", "auto", on_progress=lambda *update: progress_updates.append(update), duration=2
        )

    assert transcript.language == "en"
    assert transcript.segments[0].words[0].start == 0.1
    assert fake_model.transcribe.call_args.kwargs["vad_filter"] is True
    assert progress_updates == [("transcribe", 50, "Transcribed through 1s")]