"""OpenAI-compatible and hosted OpenAI chat-completion providers."""

from __future__ import annotations

from typing import Any

from clipfinder.llm.base import ContextLengthError


class OpenAICompatibleProvider:
    """Call local OpenAI-compatible endpoints or the hosted OpenAI API."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if reasoning_effort not in {None, "low", "medium", "high"}:
            raise ValueError("reasoning_effort must be low, medium, high, or None")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("OpenAI-compatible providers require the openai package: pip install openai") from exc
            client = OpenAI(
                base_url=base_url,
                api_key=api_key or "local-not-required",
                timeout=timeout,
                max_retries=max_retries,
            )
        self.client = client
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.response_format = {"type": "text"} if base_url else {"type": "json_object"}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a chat completion and return its text content."""
        if self.reasoning_effort is not None:
            system_prompt = f"Reasoning: {self.reasoning_effort}.\n\n{system_prompt}"
        request_options = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
            "stream": True,
            "response_format": self.response_format,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            stream = self.client.chat.completions.create(**request_options)
        except Exception as error:
            if _is_context_length_error(error):
                raise ContextLengthError(str(error)) from error
            raise
        content_parts: list[str] = []
        finish_reason = None
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                text = getattr(choice.delta, "content", None)
                if isinstance(text, str):
                    content_parts.append(text)
        except Exception as error:
            if _is_context_length_error(error):
                raise ContextLengthError(str(error)) from error
            raise
        content = "".join(content_parts)
        if finish_reason == "length":
            raise ValueError(
                f"LLM response was truncated at the output token limit ({self.max_tokens}); "
                "increase the local output token limit or reduce the transcript window"
            )
        if not content:
            raise ValueError(
                "LLM returned no user-facing content; the model may have produced reasoning without a final response"
            )
        return content


def _is_context_length_error(error: Exception) -> bool:
    """Recognize common OpenAI-compatible server context-overflow messages."""
    message = str(error).casefold()
    return any(marker in message for marker in (
        "context_length_exceeded", "context length", "context window", "maximum context",
        "prompt is too long", "too many tokens", "exceeds the available context", "input token count",
    ))