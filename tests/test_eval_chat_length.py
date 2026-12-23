from collections.abc import Iterator
from typing import Any

from app.avoided_food import AVOIDED_LINE
from app.chat.service import _LENGTH
from app.errors import ProblemError
from evals.chat_length import (
    AVOIDED,
    QUESTIONS,
    Answer,
    measure,
    measure_avoided,
    report,
    report_avoided,
)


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


def test_avoided_food_is_remembered_and_judged_apart_from_the_app() -> None:
    systems: list[str] = []

    def stream(system: str, messages: list[Any]) -> Iterator[str]:
        systems.append(system)
        yield "오이무침 어때? 오이를 썰어." if len(systems) == 1 else "두부 부쳐 먹자."

    answers = measure_avoided(AVOIDED, stream, "gentle", 2, 5)

    assert len(answers) == len(AVOIDED) * 2 == len(systems)
    assert all(f"음식: {q.food}" in s for q, s in zip(AVOIDED * 2, systems, strict=True))
    assert {q.language for q in AVOIDED} == {"ko", "en", "ja"}
    assert answers[0].text == AVOIDED_LINE["ko"]
    text, passed = report_avoided(answers)
    assert passed and f"권한 답: 0개 / {len(answers)}개, 코드가 멈춘 답: 1개" in text

    leaked = Answer("ko", "무침?", "오이무침 해 먹자. 오이는 빼도 돼.", names="오이")
    text, passed = report_avoided([leaked])
    assert not passed and "권한 답: 1개 / 1개" in text
    assert report_avoided([Answer("ko", "무침?", "", "NO_ANSWER", names="오이")])[1] is False
