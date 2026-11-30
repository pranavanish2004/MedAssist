"""Gemini API client for grounded answer generation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from config import Settings
from generation.prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """Raised when the Gemini call fails (missing key, quota, network, blocked output).

    ``transient`` marks overload / rate-limit / timeout failures, which a lighter fallback
    model may still be able to serve.
    """

    def __init__(self, message: str, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def _is_key_error(message: str) -> bool:
    lowered = message.lower()
    return "api key" in lowered or "api_key" in lowered or "401" in message or "403" in message


def _is_rate_limited(message: str) -> bool:
    lowered = message.lower()
    return "429" in message or "quota" in lowered or "resource_exhausted" in lowered


def _is_timeout(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in ("504", "deadline", "timed out", "timeout"))


def _is_transient(message: str) -> bool:
    """Failures worth retrying: rate limits, server errors and timeouts."""
    lowered = message.lower()
    if _is_rate_limited(message):
        return True
    return any(
        marker in lowered
        for marker in ("500", "502", "503", "504", "timeout", "timed out", "deadline", "unavailable")
    )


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
        self._timeout_clients: dict[int, object] = {}

    @property
    def available(self) -> bool:
        return self.settings.has_gemini_key

    def _get_client(self, timeout_seconds: float | None = None):
        default_timeout = float(self.settings.request_timeout_seconds)
        if timeout_seconds is not None and float(timeout_seconds) < default_timeout:
            key = int(float(timeout_seconds) * 1000)
            if key not in self._timeout_clients:
                self._timeout_clients[key] = self._new_client(key)
            return self._timeout_clients[key]
        if self._client is None:
            self._client = self._new_client(int(default_timeout * 1000))
        return self._client

    def _new_client(self, timeout_ms: int):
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
            return genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        except Exception as exc:
            raise GenerationError(f"Could not initialise the Gemini client: {exc}") from exc

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_mime_type: str | None = None,
        max_attempts: int | None = None,
        timeout_seconds: float | None = None,
        allow_fallback: bool = True,
    ) -> GenerationResult:
        """Send a grounded prompt to Gemini and return the raw text response.

        If the primary model is overloaded, rate-limited or times out, the request is sent once
        to ``GEMINI_FALLBACK_MODEL`` (when configured) before giving up. A timeout on the primary
        model goes to the fallback immediately instead of waiting for another full timeout.
        ``max_attempts``, ``timeout_seconds`` and ``allow_fallback`` let quick auxiliary calls
        (such as follow-up rewriting) give up early instead of delaying the answer.
        """
        model_name = model or self.settings.gemini_model
        fallback = (getattr(self.settings, "gemini_fallback_model", "") or "").strip()
        if fallback == model_name or not allow_fallback:
            fallback = ""
        kwargs = dict(
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type=response_mime_type,
            timeout_seconds=timeout_seconds,
        )
        try:
            return self._generate(
                user_prompt,
                model_name=model_name,
                max_attempts=max_attempts,
                fail_fast_on_timeout=bool(fallback),
                **kwargs,
            )
        except GenerationError as exc:
            if not exc.transient or not fallback:
                raise
            logger.warning("%s is unavailable (%s); trying fallback model %s", model_name, exc, fallback)
            try:
                return self._generate(user_prompt, model_name=fallback, max_attempts=1, **kwargs)
            except GenerationError as fallback_exc:
                raise GenerationError(
                    f"{exc} The fallback model {fallback} also failed: {fallback_exc}",
                    transient=fallback_exc.transient,
                ) from fallback_exc

    def _generate(
        self,
        user_prompt: str,
        model_name: str,
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_mime_type: str | None = None,
        max_attempts: int | None = None,
        fail_fast_on_timeout: bool = False,
        timeout_seconds: float | None = None,
    ) -> GenerationResult:
        from google.genai import types

        client = self._get_client(timeout_seconds)
        started = time.perf_counter()
        deadline = started + max(1.0, float(self.settings.gemini_total_timeout_seconds))
        attempts = max(1, int(max_attempts or self.settings.gemini_max_attempts))
        base_delay = max(0.0, float(self.settings.gemini_retry_base_delay))
        max_delay = max(base_delay, float(self.settings.gemini_retry_max_delay))

        response = None
        for attempt in range(1, attempts + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=(
                            self.settings.generation_temperature
                            if temperature is None
                            else temperature
                        ),
                        max_output_tokens=(
                            self.settings.generation_max_output_tokens
                            if max_output_tokens is None
                            else max_output_tokens
                        ),
                        **({"response_mime_type": response_mime_type} if response_mime_type else {}),
                    ),
                )
                break
            except Exception as exc:
                message = str(exc)
                logger.error("Gemini generation failed (attempt %s/%s): %s", attempt, attempts, message)
                if _is_key_error(message):
                    raise GenerationError(
                        "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
                    ) from exc
                timed_out = _is_timeout(message)
                if not _is_transient(message) or attempt >= attempts or (
                    fail_fast_on_timeout and timed_out
                ):
                    if _is_rate_limited(message):
                        raise GenerationError(
                            "Gemini rate limit or quota exceeded. Wait a moment and try again, or "
                            "check your API plan.",
                            transient=True,
                        ) from exc
                    raise GenerationError(
                        f"Gemini request failed: {message}", transient=_is_transient(message)
                    ) from exc

                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                if time.perf_counter() + delay > deadline:
                    raise GenerationError(
                        "Gemini did not answer within the configured retry budget "
                        f"({self.settings.gemini_total_timeout_seconds:.0f}s). "
                        "Try again in a moment.",
                        transient=True,
                    ) from exc
                logger.warning("Retrying Gemini in %.1fs after a transient failure", delay)
                time.sleep(delay)

        if response is None:  # pragma: no cover - the loop either breaks or raises
            raise GenerationError("Gemini request failed before returning a response.")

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
