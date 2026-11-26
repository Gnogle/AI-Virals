import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipfinder.config import DEFAULTS, load_config, load_config_with_sources
from clipfinder.llm.anthropic_provider import AnthropicProvider
from clipfinder.llm.base import ContextLengthError, complete_with_backoff
from clipfinder.llm.google_ai_studio import GoogleAIStudioProvider
from clipfinder.llm.openai_compatible import OpenAICompatibleProvider


class StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def test_load_config_merges_yaml_and_preserves_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("transcriber: api\ntop_n: 5\n", encoding="utf-8")

    config = load_config(config_path)

    assert config["transcriber"] == "api"
    assert config["top_n"] == 5
    assert config["output_dir"] == DEFAULTS["output_dir"]


def test_load_config_with_sources_tracks_preset_and_yaml_precedence(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("preset: low_vram\nwindow_min: 7\ntrends:\n  max_terms: 12\n", encoding="utf-8")

    config, sources = load_config_with_sources(config_path)

    assert config["window_min"] == 7
    assert sources["window_min"] == "config file"
    assert sources["overlap_sec"] == "preset"
    assert sources["llm_provider"] == "default"
    assert sources["preset"] == "config file"


def test_load_config_merges_partial_trend_settings_with_disabled_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("trends:\n  provider: youtube\n  geo: CA\n", encoding="utf-8")

    config = load_config(config_path)

    assert config["trends"] == {
        **DEFAULTS["trends"],
        "provider": "youtube",
        "geo": "CA",
    }
    assert config["trends"]["enabled"] is False


def test_provider_defaults_include_optional_provider_caps() -> None:
    assert DEFAULTS["trends"]["provider"] == "wikipedia"
    assert DEFAULTS["trends"]["google_auto_anchor"] is True
    assert DEFAULTS["trends"]["google_anchor_term"] == "YouTube"
    assert DEFAULTS["trends"]["youtube_max_units_per_run"] == 40
    assert DEFAULTS["trends"]["youtube_max_units_per_day"] == 80
    assert DEFAULTS["trends"]["youtube_max_search_calls_per_day"] == 100


def test_load_config_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- first\n- second\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(config_path)


def test_load_config_uses_defaults_when_file_missing(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.yaml")

    assert config == DEFAULTS
    assert config["llm_timeout_sec"] == 1800
    assert config["llm_max_output_tokens"] == 32768
    assert config["visual_analysis"]["enabled"] is False
    assert config["visual_analysis"]["max_frames"] == 600


def test_anthropic_provider_builds_message_request() -> None:
    client = Mock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"clips":[]}')]
    )
    provider = AnthropicProvider("claude-test", api_key="test-only", client=client)

    assert provider.complete("system rules", "rank these") == '{"clips":[]}'
    assert client.messages.create.call_args.kwargs == {
        "model": "claude-test",
        "max_tokens": 4096,
        "system": "system rules",
        "messages": [{"role": "user", "content": "rank these"}],
    }


def test_anthropic_provider_rejects_empty_text() -> None:
    client = Mock()
    client.messages.create.return_value = SimpleNamespace(content=[])
    provider = AnthropicProvider("claude-test", client=client)

    with pytest.raises(ValueError, match="empty response"):
        provider.complete("system", "user")


def test_google_ai_studio_provider_builds_gemini_request() -> None:
    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"clips":[]}'}]}}]
    }
    provider = GoogleAIStudioProvider("models/gemini-3.8-flash", "test-key", client=client)

    assert provider.complete("system rules", "rank these") == '{"clips":[]}'
    args, kwargs = client.post.call_args
    assert args[0].endswith("/models/gemini-3.8-flash:generateContent")
    assert kwargs["params"] == {"key": "test-key"}
    assert kwargs["json"] == {
        "contents": [{"role": "user", "parts": [{"text": "rank these"}]}],
        "generationConfig": {"responseMimeType": "application/json"},
        "systemInstruction": {"parts": [{"text": "system rules"}]},
    }


def test_google_ai_studio_provider_rotates_key_on_quota_response() -> None:
    client = Mock()
    rate_limited = Mock(status_code=429)
    rate_limited.json.return_value = {
        "error": {"message": "free tier requests exhausted"},
    }
    success = Mock(status_code=200)
    success.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"clips":[]}'}]}}],
    }
    client.post.side_effect = [rate_limited, success]
    provider = GoogleAIStudioProvider(
        "gemini-3.5-flash-lite",
        api_keys=["first-key", "second-key"],
        client=client,
    )

    assert provider.complete("system", "user") == '{"clips":[]}'
    assert [call.kwargs["params"]["key"] for call in client.post.call_args_list] == [
        "first-key", "second-key",
    ]


def test_google_ai_studio_provider_explains_model_not_found() -> None:
    client = Mock()
    response = Mock()
    response.status_code = 404
    response.json.return_value = {"error": {"message": "models/gemini-old is not found"}}
    client.post.return_value = response
    provider = GoogleAIStudioProvider("models/gemini-old", "test-key", client=client)

    with pytest.raises(RuntimeError, match="not found or is unavailable") as error:
        provider.complete("system", "user")

    assert "gemini-3.5-flash-lite" in str(error.value)
    assert client.post.call_count == 2
    assert "/models/gemini-old:generateContent" in client.post.call_args_list[0].args[0]
    assert "/models/gemini-3.5-flash-lite:generateContent" in client.post.call_args_list[1].args[0]
    assert provider.model_used == "gemini-3.5-flash-lite"


def test_google_ai_studio_retries_404_with_efficient_fallback_model() -> None:
    client = Mock()
    missing = Mock(status_code=404)
    missing.json.return_value = {"error": {"message": "model unavailable"}}
    success = Mock(status_code=200)
    success.json.return_value = {"candidates": [{"content": {"parts": [{"text": '{"ok":true}'}]}}]}
    client.post.side_effect = [missing, success]
    provider = GoogleAIStudioProvider("unavailable-model", "test-key", client=client)

    assert provider.complete("system", "user") == '{"ok":true}'
    assert provider.model_used == "gemini-3.5-flash-lite"
    assert "/models/gemini-3.5-flash-lite:generateContent" in client.post.call_args_list[1].args[0]


def test_google_ai_studio_provider_rejects_missing_candidate() -> None:
    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.json.return_value = {"promptFeedback": {"blockReason": "SAFETY"}}
    provider = GoogleAIStudioProvider("gemini-test", "test-key", client=client)

    with pytest.raises(ValueError, match="SAFETY"):
        provider.complete("system", "user")


def test_openai_compatible_provider_rejects_empty_text() -> None:
    client = Mock()
    client.chat.completions.create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=None, reasoning="internal reasoning only"), finish_reason="stop"
        )])
    ]
    provider = OpenAICompatibleProvider("model", client=client)

    with pytest.raises(ValueError, match="no user-facing content"):
        provider.complete("system", "user")

    assert client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_openai_compatible_provider_identifies_context_overflow() -> None:
    client = Mock()
    client.chat.completions.create.side_effect = RuntimeError(
        "Error 400: context_length_exceeded, maximum context length is 8192 tokens"
    )
    provider = OpenAICompatibleProvider("model", client=client)

    with pytest.raises(ContextLengthError, match="context_length_exceeded"):
        provider.complete("system", "user")


def test_complete_with_backoff_retries_rate_limits_and_server_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.complete.side_effect = [StatusError(429), StatusError(503), "complete"]
    sleep = Mock()
    monkeypatch.setattr("clipfinder.llm.base.time.sleep", sleep)

    result = complete_with_backoff(provider, "system", "user", retries=3)

    assert result == "complete"
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
    assert provider.complete.call_count == 3


def test_complete_with_backoff_does_not_retry_non_retryable_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.complete.side_effect = ValueError("invalid request")
    sleep = Mock()
    monkeypatch.setattr("clipfinder.llm.base.time.sleep", sleep)

    with pytest.raises(ValueError, match="invalid request"):
        complete_with_backoff(provider, "system", "user")

    provider.complete.assert_called_once()
    sleep.assert_not_called()


def test_complete_with_backoff_does_not_retry_context_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.complete.side_effect = ContextLengthError("maximum context length exceeded")
    sleep = Mock()
    monkeypatch.setattr("clipfinder.llm.base.time.sleep", sleep)

    with pytest.raises(ContextLengthError):
        complete_with_backoff(provider, "system", "user")

    provider.complete.assert_called_once()
    sleep.assert_not_called()