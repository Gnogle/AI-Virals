import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipfinder.analysis.chunking import chunk_transcript
from clipfinder.llm.base import complete_with_backoff, parse_candidate_ranking, parse_candidate_response
from clipfinder.llm.openai_compatible import OpenAICompatibleProvider
from clipfinder.models import Segment, Transcript


def test_chunking_creates_timestamped_windows_with_overlap() -> None:
    transcript = Transcript(
        video_id="long",
        segments=[
            Segment(text="Opening", start=0, end=10),
            Segment(text="Middle", start=550, end=560),
            Segment(text="Overlap", start=650, end=660),
            Segment(text="Ending", start=1100, end=1110),
        ],
    )

    windows = chunk_transcript(transcript, window_seconds=600, overlap_seconds=100)

    assert len(windows) == 3
    assert "[00:09:10] Middle" in windows[0].text
    assert "[00:10:50] Overlap" in windows[1].text
    assert windows[0].segments[-1].text == windows[1].segments[0].text


def test_chunking_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap_seconds"):
        chunk_transcript(Transcript(video_id="x"), window_seconds=10, overlap_seconds=10)


def test_json_repair_returns_validated_candidates() -> None:
    provider = Mock()
    provider.complete.return_value = '{"clips":[{"start_seconds":2,"end_seconds":30,"score":88,"title":"Reveal","hook":"Wait for it","reason":"Surprise","transcript_excerpt":"It worked"}]}'

    response = parse_candidate_response(provider, "not json", "system")

    assert response.clips[0].title == "Reveal"
    assert provider.complete.call_count == 1
    repair_system = provider.complete.call_args.args[0]
    assert repair_system != "system"
    assert len(repair_system) < 200


def test_json_repair_accepts_valid_response_with_trailing_commentary() -> None:
    provider = Mock()
    provider.complete.return_value = (
        '{"clips":[{"start_seconds":2,"end_seconds":30,"score":88,"title":"Reveal",'
        '"hook":"Wait for it","reason":"Surprise","transcript_excerpt":"It worked"}]}\nDone.'
    )

    response = parse_candidate_response(provider, "not json", "system")

    assert response.clips[0].title == "Reveal"
    assert provider.complete.call_count == 1


@pytest.mark.parametrize("shape", ["list", "candidates", "moments", "single"])
def test_candidate_response_accepts_common_clip_shapes(shape: str) -> None:
    candidate = {
        "start_seconds": 2, "end_seconds": 30, "score": 88,
        "title": "Reveal", "hook": "Wait for it", "reason": "Surprise",
        "transcript_excerpt": "It worked",
    }
    payload = {
        "list": [candidate],
        "candidates": {"candidates": [candidate]},
        "moments": {"moments": [candidate]},
        "single": candidate,
    }[shape]
    provider = Mock()

    response = parse_candidate_response(provider, json.dumps(payload), "system")

    assert [clip.title for clip in response.clips] == ["Reveal"]
    provider.complete.assert_not_called()


def test_candidate_response_escapes_unknown_backslashes_inside_json_strings() -> None:
    provider = Mock()
    raw = r'{"clips":[{"start_seconds":2,"end_seconds":30,"score":88,"title":"Reveal",' \
        r'"hook":"Path C:\clips","reason":"Surprise","transcript_excerpt":"line\nnext"}]}'

    response = parse_candidate_response(provider, raw, "system")

    assert response.clips[0].hook == r"Path C:\clips"
    assert response.clips[0].transcript_excerpt == "line\nnext"
    provider.complete.assert_not_called()


def test_candidate_ranking_repairs_compact_response_and_filters_invalid_indexes() -> None:
    provider = Mock()
    provider.complete.return_value = (
        '{"ranked_candidates":[{"candidate_index":2,"score":91},'
        '{"candidate_index":2,"score":88},{"candidate_index":4,"score":80},1]}'
    )

    ranking = parse_candidate_ranking(provider, '{"ranked_candidates":[', "rank", 3)

    assert [(item.candidate_index, item.score) for item in ranking.ranked_candidates] == [
        (2, 91), (1, None),
    ]
    assert provider.complete.call_count == 1
    assert '"ranked_candidates":[{"candidate_index":1,"score":0}]' in provider.complete.call_args.args[1]


def test_json_repair_retries_with_the_previous_parse_error() -> None:
    provider = Mock()
    provider.complete.side_effect = [
        "still not json",
        '{"clips":[{"start_seconds":2,"end_seconds":30,"score":88,"title":"Reveal",'
        '"hook":"Wait for it","reason":"Surprise","transcript_excerpt":"It worked"}]}',
    ]

    response = parse_candidate_response(provider, "not json", "system")

    assert response.clips[0].title == "Reveal"
    assert provider.complete.call_count == 2
    second_repair_prompt = provider.complete.call_args_list[1].args[1]
    assert "Expecting value" in second_repair_prompt
    assert "still not json" in second_repair_prompt


def test_candidate_validation_rejects_malformed_repair() -> None:
    provider = Mock()
    provider.complete.return_value = "still not json"

    with pytest.raises(ValueError, match="after repair"):
        parse_candidate_response(provider, "bad", "system")


def test_candidate_validation_fills_empty_title_and_keeps_valid_items() -> None:
    provider = Mock()
    raw = (
        '{"clips":['
        '{"start_seconds":2,"end_seconds":30,"score":88,"title":"",'
        '"hook":"Wait for it","reason":"Surprise","transcript_excerpt":"It worked"},'
        '{"start_seconds":32,"end_seconds":50,"score":80,"title":"Reveal",'
        '"hook":"Look","reason":"Payoff","transcript_excerpt":"There it is"}]}'
    )

    response = parse_candidate_response(provider, raw, "system")

    assert [clip.title for clip in response.clips] == ["Wait for it", "Reveal"]
    provider.complete.assert_not_called()


def test_openai_compatible_provider_formats_chat_call() -> None:
    client = Mock()
    client.chat.completions.create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='{"clips":'), finish_reason=None)]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='[]}'), finish_reason="stop")]),
    ]
    provider = OpenAICompatibleProvider(model="local-model", base_url="http://localhost:1234/v1", client=client)

    result = provider.complete("system", "user")

    assert result == '{"clips":[]}'
    assert client.chat.completions.create.call_args.kwargs["model"] == "local-model"
    assert client.chat.completions.create.call_args.kwargs["response_format"] == {"type": "text"}
    assert client.chat.completions.create.call_args.kwargs["max_tokens"] == 4096
    assert client.chat.completions.create.call_args.kwargs["stream"] is True


def test_openai_compatible_provider_applies_configured_output_limit() -> None:
    client = Mock()
    client.chat.completions.create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='{"clips":[]}'), finish_reason="stop")])
    ]
    provider = OpenAICompatibleProvider(model="local-model", client=client, max_tokens=512)

    provider.complete("system", "user")

    assert client.chat.completions.create.call_args.kwargs["max_tokens"] == 512


def test_openai_compatible_provider_sets_reasoning_effort_in_system_message() -> None:
    client = Mock()
    client.chat.completions.create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='{"clips":[]}'), finish_reason="stop")])
    ]
    provider = OpenAICompatibleProvider(
        model="openai/gpt-oss-20b", client=client, reasoning_effort="low"
    )

    provider.complete("Select clips", "Transcript")

    request = client.chat.completions.create.call_args.kwargs
    assert request["messages"][0]["content"] == "Reasoning: low.\n\nSelect clips"
    assert "reasoning_effort" not in request


def test_openai_compatible_provider_reports_token_limit_empty_completion() -> None:
    choice = SimpleNamespace(
        delta=SimpleNamespace(content=None, reasoning="reasoning only"), finish_reason="length"
    )
    client = Mock()
    client.chat.completions.create.return_value = [SimpleNamespace(choices=[choice])]
    provider = OpenAICompatibleProvider(model="local-model", client=client, max_tokens=256)

    with pytest.raises(ValueError, match=r"output token limit \(256\)"):
        provider.complete("system", "user")


def test_openai_compatible_provider_rejects_partial_output_at_token_limit() -> None:
    choice = SimpleNamespace(
        delta=SimpleNamespace(content='{"clips":['), finish_reason="length"
    )
    client = Mock()
    client.chat.completions.create.return_value = [SimpleNamespace(choices=[choice])]
    provider = OpenAICompatibleProvider(model="local-model", client=client, max_tokens=256)

    with pytest.raises(ValueError, match="response was truncated"):
        provider.complete("system", "user")


def test_complete_with_backoff_does_not_retry_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.complete.side_effect = TimeoutError("request timed out")
    sleep = Mock()
    monkeypatch.setattr("clipfinder.llm.base.time.sleep", sleep)

    with pytest.raises(TimeoutError, match="request timed out"):
        complete_with_backoff(provider, "system", "user")

    provider.complete.assert_called_once()
    sleep.assert_not_called()