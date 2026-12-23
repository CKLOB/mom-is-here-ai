from collections.abc import Iterator
from typing import Any

from app.chat.service import _LENGTH
from app.errors import ProblemError
from evals.chat_length import QUESTIONS, Answer, measure, report


def test_measures_through_the_chat_path() -> None:
    systems: list[str] = []

    def stream(system: str, messages: list[Any]) -> Iterator[str]:
        systems.append(system)
        yield "먼저 물에 담가. 그다음 "
        yield "살살 비벼."

    answers = measure(QUESTIONS, stream, "gentle", 5)

    assert len(answers) == len(QUESTIONS) == len(systems)
    assert all(_LENGTH in s for s in systems)
    assert {(a.sentences, a.letters, a.error) for a in answers} == {(2, 13, "")}


def test_report_counts_foreign_letters_and_failures() -> None:
    def broken(system: str, messages: list[Any]) -> Iterator[str]:
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)
        yield ""

    mixed = Answer("일반", "q", "나는 AI야. 물 3kg에 とても meal")
    assert mixed.foreign == ["とても", "meal"]
    text = report([mixed, *measure(QUESTIONS[:1], broken, "gentle", 5)])
    assert "섞인 답 1개 / 1개" in text and "못 잰 답: 1개 / 2개" in text
    assert measure(QUESTIONS, broken, "gentle", -1) == []
