import json

from clipfinder.evaluation.report import redact_config, summarize_repeats, write_reports


def test_report_redacts_credentials_and_summarizes_repeat_spread(tmp_path) -> None:
    config = redact_config({
        "llm_model": "local-model", "openai_api_key": "secret", "llm_max_output_tokens": 4096,
        "auth_token": "private", "trends": {"enabled": True},
    })
    report = {
        "created_at": "2026-10-04T00:00:00Z",
        "iou_threshold": 0.3,
        "labeled_video_count": 1,
        "labeled_moment_count": 2,
        "variants": {"trends_off": {"config": config, "aggregate": {"3": {"micro": {"hit_rate": 0.5}}}}},
        "trend_impact": {},
        "paired_differences": [],
        "notes": [],
    }

    spread = summarize_repeats([0.25, 0.75, None])
    json_path, markdown_path = write_reports(report, tmp_path)

    assert spread == {
        "sample_size": 2, "mean": 0.5, "min": 0.25, "max": 0.75, "standard_deviation": 0.25,
    }
    assert json.loads(json_path.read_text(encoding="utf-8"))["variants"]["trends_off"]["config"]["openai_api_key"] == "[redacted]"
    assert config["llm_max_output_tokens"] == 4096
    assert config["auth_token"] == "[redacted]"
    assert "secret" not in markdown_path.read_text(encoding="utf-8")
    assert "evaluation_report.json" in str(json_path)