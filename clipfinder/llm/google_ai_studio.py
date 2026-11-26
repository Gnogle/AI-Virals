"""Google AI Studio Gemini generateContent transport and text LLM adapter."""

from __future__ import annotations

import logging
from typing import Any

import httpx

FALLBACK_MODEL = "gemini-3.5-flash-lite"
LOGGER = logging.getLogger(__name__)


class GoogleAIStudioError(RuntimeError):
    """Google AI Studio request error with a retry-visible HTTP status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GoogleAIStudioClient:
    """Small REST client shared by Gemini text and vision adapters."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        timeout: float = 900,
        client: Any | None = None,
        fallback_model: str = FALLBACK_MODEL,
    ) -> None:
        self.api_keys = list(dict.fromkeys(
            key.strip() for key in [*(api_keys or []), api_key or ""] if key and key.strip()
        ))
        if not self.api_keys:
            raise ValueError("Set GOOGLE_API_KEY for Google AI Studio")
        self.model = model.strip().removeprefix("models/")
        if not self.model:
            raise ValueError("Set a Gemini model ID, for example gemini-3.8-flash")
        self.fallback_model = fallback_model.strip().removeprefix("models/")
        self._active_key_index = 0
        self.client = client or httpx.Client(timeout=timeout)

    def generate_content(
        self,
        contents: list[dict[str, Any]],
        system_instruction: str | None = None,
    ) -> str:
        """Send Gemini contents and return concatenated candidate text."""
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"responseMimeType": "application/json"},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        response = self._post(payload)
        if response.status_code == 404 and self.model != self.fallback_model:
            previous_model = self.model
            self.model = self.fallback_model
            import logging

            logging.getLogger(__name__).warning(
                "Gemini model %s returned 404; retrying with efficient fallback %s",
                previous_model,
                self.model,
            )
            response = self._post(payload)
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except (ValueError, AttributeError):
                detail = response.text
            if response.status_code == 404:
                detail = f"Model '{self.model}' was not found or is unavailable to this API key. Google response: {detail}"
            raise GoogleAIStudioError(
                f"Google AI Studio request failed ({response.status_code}): {detail}",
                response.status_code,
            )
        result = response.json()
        candidates = result.get("candidates") or []
        if not candidates:
            reason = result.get("promptFeedback", {}).get("blockReason", "no candidate returned")
            raise ValueError(f"Google AI Studio returned no candidate: {reason}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(part["text"]) for part in parts if isinstance(part, dict) and "text" in part)
        if not text.strip():
            raise ValueError("Google AI Studio returned an empty response")
        return text

    def _post(self, payload: dict[str, Any]) -> Any:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        last_response = None
        first_key_index = self._active_key_index
        for offset in range(len(self.api_keys)):
            key_index = (first_key_index + offset) % len(self.api_keys)
            response = self.client.post(url, params={"key": self.api_keys[key_index]}, json=payload)
            if response.status_code not in {401, 403, 429}:
                self._active_key_index = key_index
                return response
            last_response = response
            if len(self.api_keys) > 1:
                next_key = (key_index + 1) % len(self.api_keys)
                LOGGER.warning(
                    "Google AI Studio returned HTTP %d for key %d of %d; trying key %d",
                    response.status_code, key_index + 1, len(self.api_keys), next_key + 1,
                )
        self._active_key_index = (first_key_index + 1) % len(self.api_keys)
        return last_response


class GoogleAIStudioProvider:
    """Generate text completions using a Google AI Studio Gemini model."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        timeout: float = 900,
        client: Any | None = None,
        fallback_model: str = FALLBACK_MODEL,
    ) -> None:
        self.client = GoogleAIStudioClient(
            model,
            api_key,
            api_keys=api_keys,
            timeout=timeout,
            client=client,
            fallback_model=fallback_model,
        )

    @property
    def model_used(self) -> str:
        """Return the configured model or its active fallback."""
        return self.client.model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return one JSON-oriented completion for the supplied prompts."""
        return self.client.generate_content(
            [{"role": "user", "parts": [{"text": user_prompt}]}],
            system_instruction=system_prompt,
        )

    def close(self) -> None:
        """Close the HTTP client owned by this provider."""
        self.client.client.close()