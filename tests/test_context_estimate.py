from __future__ import annotations

from clipfinder.config import DEFAULTS, load_config
from clipfinder.context_estimate import context_overflow_message, estimate_context


def test_context_estimate_has_documented_default_and_low_vram_fixtures(tmp_path) -> None:
    default = estimate_context(DEFAULTS)
    low_vram_settings = load_config(tmp_path / "missing.yaml", preset_override="low_vram")
    low_vram = estimate_context(low_vram_settings)

    assert default["recommended_context_tokens"] == 13312
    assert low_vram["recommended_context_tokens"] == 8192
    assert low_vram_settings["window_min"] == 5
    assert low_vram_settings["overlap_sec"] == 45


def test_context_estimate_warns_when_server_limit_is_too_small() -> None:
    settings = {
        **DEFAULTS,
        "local_llm": {"server_context_tokens": 4096},
    }

    result = estimate_context(settings)

    assert result["warning"] is not None
    assert "exceeds configured local server context (4,096)" in result["warning"]


def test_signal_prompt_hints_are_counted_only_when_enabled() -> None:
    baseline = estimate_context(DEFAULTS)
    with_hints = estimate_context({
        **DEFAULTS,
        "signals": {"enabled": True, "analysis": {"prompt_hints": True}},
    })

    assert with_hints["stages"]["map"]["input_tokens"] == baseline["stages"]["map"]["input_tokens"] + 160


def test_context_overflow_message_names_stage_and_both_limits() -> None:
    settings = {**DEFAULTS, "local_llm": {"server_context_tokens": 4096}}

    message = context_overflow_message(RuntimeError("maximum context length exceeded"), "transcript window 2", settings)

    assert "transcript window 2" in message
    assert "13,312 tokens" in message
    assert "4,096" in message


def test_low_vram_preset_values_are_overridden_by_yaml(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("preset: low_vram\nwindow_min: 7\ntrends:\n  max_terms: 12\n", encoding="utf-8")

    config = load_config(config_path)

    assert config["window_min"] == 7
    assert config["overlap_sec"] == 45
    assert config["trends"]["max_terms"] == 12
    assert config["trends"]["extraction_batch_size"] == 3