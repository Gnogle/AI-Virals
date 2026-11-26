"""Lazy image-capable adapters for local, OpenAI, and Anthropic vision models."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Protocol

from clipfinder.llm.google_ai_studio import GoogleAIStudioClient
from clipfinder.visual.models import FrameInput

GOOGLE_VISION_FALLBACK_MODEL = "gemini-3.1-flash-lite"


class VisionProvider(Protocol):
    """Contract for providers that analyze a timestamped image batch."""

    def complete_frames(self, frames: list[FrameInput], prompt: str) -> str:
        """Return a JSON response for the supplied frames."""


def _image_data(path: str) -> tuple[str, str]:
    """Read one image and return its MIME type and base64 data."""
    image_path = Path(path)
    media_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    return media_type, base64.b64encode(image_path.read_bytes()).decode("ascii")


class OpenAIVisionProvider:
    """OpenAI or OpenAI-compatible local chat-completions vision provider."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RuntimeError("Vision support requires the openai package") from error
            client = OpenAI(base_url=base_url, api_key=api_key or "local-not-required")
        self.client = client
        self.model = model
        self.base_url = base_url
        self.response_format = {"type": "text"} if base_url else {"type": "json_object"}

    def complete_frames(self, frames: list[FrameInput], prompt: str) -> str:
        """Send labelled JPEG/PNG frames using OpenAI image_url content blocks."""
        content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
        for frame in frames:
            media_type, encoded = _image_data(frame.path)
            content.extend([
                {"type": "text", "text": f"Frame timestamp: {frame.timestamp:.3f}s"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                },
            ])
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format=self.response_format,
            messages=[{"role": "user", "content": content}],
        )
        result = response.choices[0].message.content
        if not result:
            raise ValueError("Vision provider returned an empty response")
        return result


class GoogleAIStudioVisionProvider:
    """Analyze timestamped images using a Google AI Studio Gemini model."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        client: Any | None = None,
    ) -> None:
        self.client = GoogleAIStudioClient(
            model,
            api_key,
            api_keys=api_keys,
            timeout=300,
            client=client,
            fallback_model=GOOGLE_VISION_FALLBACK_MODEL,
        )

    @property
    def model_used(self) -> str:
        """Return the configured model or its active fallback."""
        return self.client.model

    def complete_frames(self, frames: list[FrameInput], prompt: str) -> str:
        """Send frame images as Gemini inlineData parts and return generated JSON text."""
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for frame in frames:
            media_type, encoded = _image_data(frame.path)
            parts.extend([
                {"text": f"Frame timestamp: {frame.timestamp:.3f}s"},
                {"inlineData": {"mimeType": media_type, "data": encoded}},
            ])
        return self.client.generate_content([{"role": "user", "parts": parts}])


class AnthropicVisionProvider:
    """Anthropic Messages vision provider using base64 image source blocks."""

    def __init__(self, model: str, api_key: str | None = None, client: Any | None = None) -> None:
        if client is None:
            try:
                from anthropic import Anthropic
            except ImportError as error:
                raise RuntimeError("Anthropic vision support requires the anthropic package") from error
            client = Anthropic(api_key=api_key)
        self.client = client
        self.model = model

    def complete_frames(self, frames: list[FrameInput], prompt: str) -> str:
        """Send timestamp-labelled frames through Anthropic image content blocks."""
        content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
        for frame in frames:
            media_type, encoded = _image_data(frame.path)
            content.extend([
                {"type": "text", "text": f"Frame timestamp: {frame.timestamp:.3f}s"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": encoded},
                },
            ])
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[{"role": "user", "content": content}],
        )
        result = next(
            (block.text for block in response.content if getattr(block, "type", None) == "text"), None
        )
        if not result:
            raise ValueError("Vision provider returned an empty response")
        return result