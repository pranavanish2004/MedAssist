"""Gemini API client for grounded answer generation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from config import Settings
from generation.prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """Raised when the Gemini call fails (missing key, quota, network, blocked output)."""


@dataclass
class GenerationResult:
    text: str
    model: str
    latency_ms: float
    mode: str  # "gemini" | "extractive"
    prompt_chars: int
    output_chars: int


class GeminiGenerator:
    """Small wrapper around ``google-genai`` with clear failure modes."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None

    @property
    def available(self) -> bool:
        return self.settings.has_gemini_key

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.available:
            raise GenerationError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your key."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise GenerationError("google-genai is not installed (pip install -r requirements.txt)") from exc

        try:
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.settings.request_timeout_seconds * 1000)
                ),
            )
        except Exception as exc:
            raise GenerationError(f"Could not initialise the Gemini client: {exc}") from exc
        return self._client

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        model: str | None = None,
    ) -> GenerationResult:
        """Send a grounded prompt to Gemini and return the raw text response."""
        from google.genai import types

        client = self._get_client()
        model_name = model or self.settings.gemini_model
        started = time.perf_counter()

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.settings.generation_temperature,
                    max_output_tokens=self.settings.generation_max_output_tokens,
                ),
            )
        except Exception as exc:
            message = str(exc)
            logger.error("Gemini generation failed: %s", message)
            if "API key" in message or "API_KEY" in message or "401" in message or "403" in message:
                raise GenerationError(
                    "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
                ) from exc
            if "429" in message or "quota" in message.lower() or "RESOURCE_EXHAUSTED" in message:
                raise GenerationError(
                    "Gemini rate limit or quota exceeded. Wait a moment and try again, or check your "
                    "API plan."
                ) from exc
            raise GenerationError(f"Gemini request failed: {message}") from exc

        elapsed = (time.perf_counter() - started) * 1000

        try:
            text = (response.text or "").strip()
        except Exception:  # response blocked or empty candidates
            text = ""

        if not text:
            reason = ""
            try:
                feedback = response.prompt_feedback
                reason = getattr(feedback, "block_reason", "") or ""
            except Exception:  # pragma: no cover - defensive
                reason = ""
            raise GenerationError(
                "Gemini returned an empty response"
                + (f" (blocked: {reason})" if reason else "")
                + ". Try rephrasing the question."
            )

        logger.info("Gemini answered with %s in %s chars / %.0f ms", model_name, len(text), elapsed)
        return GenerationResult(
            text=text,
            model=model_name,
            latency_ms=elapsed,
            mode="gemini",
            prompt_chars=len(user_prompt) + len(system_prompt),
            output_chars=len(text),
        )
