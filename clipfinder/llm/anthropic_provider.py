"""Anthropic Claude chat-completion provider."""

from __future__ import annotations

from typing import Any


class AnthropicProvider:
    """Call Anthropic Messages API without storing credentials in configuration."""

    def __init__(self, model: str, api_key: str | None = None, client: Any | None = None):
        if client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise RuntimeError("Anthropic support requires the anthropic package: pip install anthropic") from exc
            client = Anthropic(api_key=api_key)
        self.client = client
        self.model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a Claude response and return the first text block."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = next((block.text for block in response.content if getattr(block, "type", None) == "text"), None)
        if not text:
            raise ValueError("Anthropic returned an empty response")
        return text