from collections.abc import Iterator
from datetime import date
from typing import Any

from app.errors import ProblemError
from app.knowledge.schemas import KnowledgeHit
from evals.answers import Answer
from evals.cases import Case
from evals.chat_answers import answer_line

CASE = Case(id="wash-02", category="세탁", question="니트 세탁기 돌려도 돼?")
HIT = KnowledgeHit(
    id="laundry-care-label.md#0",
    title="세탁 기호",
    category="세탁",
    content="울 코스",
    source_name="출처",
    source_url="https://example.com",
    checked_at=date(2026, 12, 1),
    score=0.9,
)


def retrieve(query: str) -> list[KnowledgeHit]:
    return [HIT]


def test_writes_line_that_evals_answers_reads() -> None:
    def stream(system: str, messages: list[Any]) -> Iterator[str]:
        yield from ["울 코스로 ", "돌려요."]

    line = answer_line(CASE, "gentle", retrieve, stream, lambda s, p, o: None)

    answer = Answer.model_validate_json(line)
    assert answer.id == "wash-02" and answer.answer == "울 코스로 돌려요."
    assert [(s.id, s.category) for s in answer.sources] == [(HIT.id, "세탁")]


def test_failed_chat_becomes_empty_answer() -> None:
    def stream(system: str, messages: list[Any]) -> Iterator[str]:
        yield "앞부분"
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    answer = Answer.model_validate_json(
        answer_line(CASE, "gentle", retrieve, stream, lambda s, p, o: None)
    )

    assert (answer.answer, answer.sources) == ("", [])
