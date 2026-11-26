import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipfinder.visual.analysis import analyze_frames
from clipfinder.visual.models import FrameInput, VisualObservation
from clipfinder.visual.providers import AnthropicVisionProvider, GoogleAIStudioVisionProvider, OpenAIVisionProvider


class FakeVisionProvider:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[list[FrameInput], str]] = []

    def complete_frames(self, frames: list[FrameInput], prompt: str) -> str:
        self.calls.append((frames, prompt))
        return next(self.responses)


def response(*timestamps: float) -> str:
    return json.dumps({
        "frames": [
            {
                "timestamp": timestamp,
                "description": "Two people laughing",
                "people_count": 2,
                "emotion_energy": "high",
                "on_screen_text": "NO WAY",
                "notable_action": "They react together",
                "visual_interest": 88,
            }
            for timestamp in timestamps
        ]
    })


def test_visual_analysis_batches_and_caches_each_frame(tmp_path: Path) -> None:
    frames = [FrameInput(timestamp=value, path=f"frame-{value}.jpg") for value in (1, 2, 3)]
    cache_path = tmp_path / "visual.json"
    provider = FakeVisionProvider([response(1, 2), response(3)])

    observations = analyze_frames("video", frames, "vision-model", provider, cache_path, frames_per_request=2)

    assert [item.timestamp for item in observations] == [1, 2, 3]
    assert len(provider.calls) == 2
    assert len(json.loads(cache_path.read_text(encoding="utf-8"))["frames"]) == 3

    cached_provider = FakeVisionProvider([])
    cached = analyze_frames("video", frames, "vision-model", cached_provider, cache_path)

    assert cached == observations
    assert cached_provider.calls == []


def test_visual_analysis_repairs_malformed_json_once(tmp_path: Path) -> None:
    provider = FakeVisionProvider(["not json", response(5)])

    result = analyze_frames(
        "video", [FrameInput(timestamp=5, path="frame.jpg")], "model", provider, tmp_path / "visual.json"
    )

    assert result[0].timestamp == 5
    assert len(provider.calls) == 2
    assert "Repair" in provider.calls[1][1]


def test_visual_analysis_accepts_top_level_frame_list_without_repair(tmp_path: Path) -> None:
    observations = json.loads(response(5))["frames"]
    provider = FakeVisionProvider([json.dumps(observations)])

    result = analyze_frames(
        "video", [FrameInput(timestamp=5, path="frame.jpg")], "model", provider, tmp_path / "visual.json"
    )

    assert [item.timestamp for item in result] == [5]
    assert len(provider.calls) == 1


def test_visual_analysis_flattens_individually_wrapped_frame_objects(tmp_path: Path) -> None:
    observations = json.loads(response(1, 2, 3, 4, 5, 6))["frames"]
    nested_response = json.dumps({"frames": [{"frames": [item]} for item in observations]})
    frames = [FrameInput(timestamp=value, path=f"frame-{value}.jpg") for value in range(1, 7)]
    provider = FakeVisionProvider([nested_response])

    result = analyze_frames(
        "video", frames, "model", provider, tmp_path / "visual.json", frames_per_request=6
    )

    assert [item.timestamp for item in result] == [1, 2, 3, 4, 5, 6]
    assert len(provider.calls) == 1


def test_visual_analysis_rejects_invalid_result_fields() -> None:
    with pytest.raises(ValueError):
        VisualObservation.model_validate({
            "timestamp": 1,
            "description": "bad score",
            "emotion_energy": "very-high",
            "visual_interest": 120,
        })


def test_visual_analysis_retries_missing_frame_individually(tmp_path: Path) -> None:
    provider = FakeVisionProvider([response(9), response(8)])

    result = analyze_frames(
        "video", [FrameInput(timestamp=8, path="frame.jpg")], "model", provider, tmp_path / "visual.json"
    )

    assert [item.timestamp for item in result] == [8]
    assert len(provider.calls) == 2
    assert "exactly one frame" in provider.calls[1][1]


def test_visual_analysis_keeps_valid_frames_when_retry_still_omits_one(tmp_path: Path) -> None:
    provider = FakeVisionProvider([response(1), response(9)])
    frames = [FrameInput(timestamp=1, path="first.jpg"), FrameInput(timestamp=2, path="second.jpg")]

    result = analyze_frames("video", frames, "model", provider, tmp_path / "visual.json", frames_per_request=2)

    assert [item.timestamp for item in result] == [1]
    assert len(provider.calls) == 2
    cached_frames = json.loads((tmp_path / "visual.json").read_text(encoding="utf-8"))["frames"]
    assert len(cached_frames) == 1


def test_visual_analysis_tolerates_timestamp_rounding(tmp_path: Path) -> None:
    provider = FakeVisionProvider([response(8.02)])

    result = analyze_frames(
        "video", [FrameInput(timestamp=8, path="frame.jpg")], "model", provider, tmp_path / "visual.json"
    )

    assert len(result) == 1
    assert result[0].timestamp == pytest.approx(8.02)


def test_visual_cache_isolated_by_provider_endpoint(tmp_path: Path) -> None:
    first_provider = FakeVisionProvider([response(1)])
    first_provider.base_url = "http://localhost:1234/v1"
    second_provider = FakeVisionProvider([response(1)])
    second_provider.base_url = "http://10.0.0.2:1234/v1"
    cache_path = tmp_path / "visual.json"
    frame = [FrameInput(timestamp=1, path="frame.jpg")]

    analyze_frames("video", frame, "vision-model", first_provider, cache_path)
    analyze_frames("video", frame, "vision-model", second_provider, cache_path)

    assert len(first_provider.calls) == 1
    assert len(second_provider.calls) == 1


def test_openai_vision_provider_sends_timestamp_and_base64_image(tmp_path: Path) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"jpeg data")
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"frames":[]}'))]
    )
    provider = OpenAIVisionProvider(
        "vision-model", base_url="http://localhost:1234/v1", client=client
    )

    assert provider.complete_frames([FrameInput(timestamp=12.5, path=str(image))], "Analyze") == '{"frames":[]}'
    assert client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "text"}
    content = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert any("12.500s" in part.get("text", "") for part in content)
    assert any(part.get("type") == "image_url" for part in content)


def test_anthropic_vision_provider_uses_image_content_block(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png data")
    client = Mock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"frames":[]}')]
    )
    provider = AnthropicVisionProvider("claude-vision", client=client)

    assert provider.complete_frames([FrameInput(timestamp=2, path=str(image))], "Analyze") == '{"frames":[]}'
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert any(part.get("type") == "image" and part["source"]["media_type"] == "image/png" for part in content)


def test_google_ai_studio_vision_provider_sends_timestamp_and_inline_image(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png data")
    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"frames":[]}'}]}}]
    }
    provider = GoogleAIStudioVisionProvider("gemini-2.5-flash", "test-key", client=client)

    assert provider.complete_frames([FrameInput(timestamp=12.5, path=str(image))], "Analyze") == '{"frames":[]}'
    args, kwargs = client.post.call_args
    assert args[0].endswith("/models/gemini-2.5-flash:generateContent")
    parts = kwargs["json"]["contents"][0]["parts"]
    assert any(part.get("text") == "Frame timestamp: 12.500s" for part in parts)
    assert any(part.get("inlineData", {}).get("mimeType") == "image/png" for part in parts)


@pytest.mark.parametrize("failure_status", [401, 403, 429])
def test_google_ai_studio_vision_provider_rotates_keys(
    tmp_path: Path, failure_status: int
) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"png data")
    failed = Mock(status_code=failure_status)
    failed.json.return_value = {"error": {"message": "first key rejected"}}
    success = Mock(status_code=200)
    success.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"frames":[]}'}]}}]
    }
    client = Mock()
    client.post.side_effect = [failed, success]
    provider = GoogleAIStudioVisionProvider(
        "gemini-2.5-flash",
        api_keys=["first-key", "second-key"],
        client=client,
    )

    assert provider.complete_frames([FrameInput(timestamp=1, path=str(image))], "Analyze") == '{"frames":[]}'
    assert [call.kwargs["params"]["key"] for call in client.post.call_args_list] == [
        "first-key",
        "second-key",
    ]


def test_google_ai_studio_vision_provider_retries_with_fallback_model(tmp_path: Path) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"jpeg data")
    client = Mock()
    missing = Mock(status_code=404)
    missing.json.return_value = {"error": {"message": "model not available"}}
    success = Mock(status_code=200)
    success.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"frames":[]}'}]}}]
    }
    client.post.side_effect = [missing, success]
    provider = GoogleAIStudioVisionProvider("unavailable-vision-model", "test-key", client=client)

    assert provider.complete_frames([FrameInput(timestamp=2, path=str(image))], "Analyze") == '{"frames":[]}'
    assert provider.model_used == "gemini-3.1-flash-lite"
    assert "/models/gemini-3.1-flash-lite:generateContent" in client.post.call_args_list[1].args[0]