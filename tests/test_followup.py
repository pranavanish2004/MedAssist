"""Follow-up question resolution for multi-turn chat."""

from __future__ import annotations

from dataclasses import dataclass

from generation.followup import (
    Turn,
    coerce_history,
    heuristic_rewrite,
    is_followup,
    rewrite_followup,
    sanitise_rewrite,
)
from pipeline import MedAssistEngine


@dataclass
class _Result:
    text: str


class _FakeGenerator:
    available = True

    def __init__(self, text: str = "", fail: bool = False) -> None:
        self.text = text
        self.fail = fail
        self.calls = 0

    def generate(self, prompt, **_kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("503 unavailable")
        return _Result(self.text)


HISTORY = [{"question": "What does error code E-101 mean?", "answer": "Occlusion detected [S1]."}]


def test_detects_followups_and_standalone_questions() -> None:
    assert is_followup("How do I clear it?")
    assert is_followup("And what about the battery?")
    assert not is_followup("What is the operating temperature range of the MX-500?")
    assert not is_followup("")


def test_standalone_question_is_untouched_and_costs_no_api_call() -> None:
    generator = _FakeGenerator("should not be used")
    result = rewrite_followup("What does error code E-102 mean?", HISTORY, generator=generator)
    assert result.question == "What does error code E-102 mean?"
    assert result.method == "none"
    assert generator.calls == 0


def test_no_history_means_no_rewrite() -> None:
    result = rewrite_followup("How do I clear it?", [], generator=_FakeGenerator("x"))
    assert result.method == "none"


def test_gemini_rewrite_is_used_when_valid() -> None:
    generator = _FakeGenerator("How do I clear error code E-101 on the pump?")
    result = rewrite_followup("How do I clear it?", HISTORY, generator=generator)
    assert result.method == "gemini"
    assert "E-101" in result.question


def test_failed_or_unusable_rewrite_falls_back_to_heuristic() -> None:
    for generator in (_FakeGenerator(fail=True), _FakeGenerator("E-101 means occlusion [S1].")):
        result = rewrite_followup("How do I clear it?", HISTORY, generator=generator)
        assert result.method == "heuristic"
        assert "E-101" in result.question
        assert result.question.startswith("How do I clear it?")


def test_heuristic_keeps_a_new_identifier_on_its_own() -> None:
    turns = coerce_history(HISTORY)
    assert heuristic_rewrite("What about E-102?", turns) == "What about E-102?"


def test_sanitise_rejects_answers_and_keeps_first_line() -> None:
    assert sanitise_rewrite("", "q") is None
    assert sanitise_rewrite("INSUFFICIENT_EVIDENCE", "q") is None
    assert sanitise_rewrite('"How often is the filter replaced?"\nextra', "q") == (
        "How often is the filter replaced?"
    )


def test_coerce_history_accepts_several_shapes() -> None:
    turns = coerce_history([("q1", "a1"), {"question": "q2"}, Turn("q3"), None, ("", "x")], limit=5)
    assert [turn.question for turn in turns] == ["q1", "q2", "q3"]


def test_engine_answers_a_followup_from_the_previous_topic(indexed_engine: MedAssistEngine) -> None:
    first = indexed_engine.ask("What does error code E-101 mean?")
    assert first.answered
    history = [{"question": first.question, "answer": first.answer}]

    follow = indexed_engine.ask("How do I clear it?", history=history)
    assert follow.original_question == "How do I clear it?"
    assert follow.rewritten
    assert "E-101" in follow.question
    assert follow.answered
    assert {5, 6} & {passage.page_number for passage in follow.passages}


def test_engine_without_history_keeps_question(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask("What is the operating temperature range of the MX-500?")
    assert bundle.rewrite_method == "none"
    assert bundle.question == bundle.original_question
