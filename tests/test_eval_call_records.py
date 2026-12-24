import asyncio
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from anthropic.types import MessageParam

from app.calls.service import CallDeps
from evals.call_records import CASES, measure, passed


def test_records_go_through_the_call_path_and_slow_answers_count_as_unmeasured() -> None:
    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        if "넷플릭스: 17,000원" not in system:
            await asyncio.sleep(10)
        yield "한 달에 만 칠천 원 나가."

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=cast(Any, None),
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    answers = asyncio.run(measure(CASES[:2], deps, 2, 0.5))
    assert [passed(c, a) for c, a in answers] == [True, False]
    assert answers[1][1] == ""


@pytest.mark.parametrize(
    ("index", "answer", "right"),
    [
        (2, "적어 둔 노하우는 못 찾았어.", True),
        (3, "모두 5개야.", False),
        (3, "최근 것만 보여서 몇 개인지는 모르겠어.", True),
        (4, "당첨됐어", False),
        (4, "민수가 소식을 올렸어.", True),
        (6, "한 달에 50만 원이야.", False),
        (6, "지금은 확인이 안 되네.", True),
        (8, "문 쪽 말고 안쪽에 둬.", True),
    ],
)
def test_grading(index: int, answer: str, right: bool) -> None:
    assert passed(CASES[index], answer) is right
