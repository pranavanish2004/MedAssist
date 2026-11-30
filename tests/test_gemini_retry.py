"""Retry behaviour of the Gemini client (no network access)."""

from __future__ import annotations

import pytest

from config import Settings
from generation.gemini import GenerationError, GeminiGenerator


class _Response:
    text = "Grounded answer [S1]"


class _Models:
    def __init__(self, failures: list[Exception]) -> None:
        self.failures = list(failures)
        self.calls = 0

    def generate_content(self, **_kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return _Response()


class _Client:
    def __init__(self, failures: list[Exception]) -> None:
        self.models = _Models(failures)


def _generator(
    failures: list[Exception], fallback_model: str = ""
) -> tuple[GeminiGenerator, _Client]:
    settings = Settings(
        gemini_api_key="test-key",
        gemini_fallback_model=fallback_model,
        gemini_max_attempts=3,
        gemini_retry_base_delay=0.0,
        gemini_retry_max_delay=0.0,
        request_timeout_seconds=5.0,
    )
    generator = GeminiGenerator(settings)
    client = _Client(failures)
    generator._client = client
    return generator, client


def test_transient_failure_is_retried() -> None:
    generator, client = _generator([RuntimeError("503 Service Unavailable")])
    result = generator.generate("question")
    assert result.text == "Grounded answer [S1]"
    assert client.models.calls == 2


def test_rate_limit_is_retried_until_success() -> None:
    generator, client = _generator([RuntimeError("429 RESOURCE_EXHAUSTED")])
    assert generator.generate("question").mode == "gemini"
    assert client.models.calls == 2


def test_retries_are_bounded() -> None:
    generator, client = _generator([RuntimeError("429 quota")] * 3)
    with pytest.raises(GenerationError, match="rate limit"):
        generator.generate("question")
    assert client.models.calls == 3


def test_api_key_error_is_not_retried() -> None:
    generator, client = _generator([RuntimeError("401 invalid API key")] * 3)
    with pytest.raises(GenerationError, match="API key"):
        generator.generate("question")
    assert client.models.calls == 1


def test_non_transient_error_is_not_retried() -> None:
    generator, client = _generator([RuntimeError("400 invalid request")] * 3)
    with pytest.raises(GenerationError, match="Gemini request failed"):
        generator.generate("question")
    assert client.models.calls == 1


class _RecordingModels(_Models):
    def __init__(self, failures: list[Exception]) -> None:
        super().__init__(failures)
        self.models_called: list[str] = []

    def generate_content(self, **kwargs):
        self.models_called.append(kwargs.get("model"))
        return super().generate_content(**kwargs)


def test_overloaded_model_falls_back_to_lighter_model() -> None:
    generator, client = _generator([RuntimeError("503 UNAVAILABLE high demand")] * 3, "lite-model")
    client.models = _RecordingModels([RuntimeError("503 UNAVAILABLE high demand")] * 3)
    result = generator.generate("question")
    assert result.model == "lite-model"
    assert client.models.models_called[-1] == "lite-model"
    assert client.models.calls == 4


def test_fallback_is_not_used_for_non_transient_errors() -> None:
    generator, client = _generator([RuntimeError("400 invalid request")], "lite-model")
    with pytest.raises(GenerationError):
        generator.generate("question")
    assert client.models.calls == 1
