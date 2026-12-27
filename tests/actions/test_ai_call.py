"""AI가 대신 거는 전화 (server #291). 분명히 시킨 말만, 이 일을 아는 앱에서만 만든다."""

from typing import Any

import pytest
from pydantic import ValidationError

from app.actions.device import ai_call
from app.actions.groups import Groups, asks_shared
from app.actions.schemas import PlanRequest
from app.actions.service import by_rule, draft_type
from evals.action_plan import NOW
from tests.actions.test_groups import values

ON: Groups = frozenset({"device", "parent"})
ASKED = "'민수'에게 AI가 전화해서 전할까요? 내용: 나 30분 늦는다"


def plan(message: str, capabilities: list[str] | None = None, **rest: Any) -> list[Any] | None:
    body = {
        "message": message,
        "now": NOW,
        "deviceCapabilities": ["AI_CALL"] if capabilities is None else capabilities,
    }
    commands = by_rule(PlanRequest.model_validate(body | rest), ON)
    return commands and [values(c) for c in commands]


@pytest.mark.parametrize(
    ("message", "name", "body"),
    [
        ("민수한테 전화해서 나 30분 늦는다고 전해 줘", "민수", "나 30분 늦는다"),
        ("민수한테 나 30분 늦는다고 전화해 줘", "민수", "나 30분 늦는다"),
        ("민수한테 전화해서 내일 몇 시에 볼지 물어봐줘", "민수", "내일 몇 시에 볼지"),
        ("우리 엄마한테 전화해서 저녁 먹고 간다고 말해 줘", "엄마", "저녁 먹고 간다"),
        ("미용실에 전화해서 내일 세 시 되냐고 물어봐 주세요", "미용실", "내일 세 시 되냐"),
        ("김민수 선배한테 전화로 회의 취소됐다고 알려줘.", "김민수 선배", "회의 취소됐다"),
        ("Call Minsu and tell him I'll be late", "Minsu", "I'll be late"),
        ("ミカに電話して遅れるって伝えて", "ミカ", "遅れる"),
    ],
)
def test_clear_request_becomes_an_ai_call(message: str, name: str, body: str) -> None:
    assert plan(message) == [{"kind": "AI_CALL", "device": {"name": name, "body": body}}]


@pytest.mark.parametrize(
    "message",
    [
        "민수한테 전화해 줘",
        "민수한테 전화해 달라고 전해 줘",
        "민수한테 전화해서 늦는다고 했어",
        "민수한테 전화해서 늦는다고 전해 줘서 고마워",
        "엄마가 민수한테 전화해서 늦는다고 전해 달래",
        "내일 아침에 전화해서 민수한테 늦는다고 전해 줘",
        "내일 민수한테 전화해서 늦는다고 전해 줘",
        "경찰에 전화해서 도둑 들었다고 말해 줘",
        "민수한테 늦는다고 문자 보내 줘",
        "민수한테 전화해서 늦는다고 말할까",
    ],
)
def test_other_words_are_not_an_ai_call(message: str) -> None:
    assert ai_call(message) is None


def test_someone_without_a_name_and_danger_are_not_called() -> None:
    for message in ("걔한테 전화해서 늦는다고 전해 줘", "119에 전화해서 불났다고 전해 줘"):
        assert not any(c["kind"] == "AI_CALL" for c in plan(message) or [])


def test_app_that_does_not_know_it_works_as_before() -> None:
    message = "민수한테 나 30분 늦는다고 전화해 줘"
    assert plan(message, ["CALL", "SMS"]) is None
    assert plan(message, []) is None


def test_model_cannot_make_an_ai_call() -> None:
    with pytest.raises(ValidationError):
        draft_type(ON).model_validate({"commands": [{"kind": "AI_CALL", "said": []}]})


def test_answer_to_the_question() -> None:
    assert asks_shared(ASKED)
    assert plan("응", pending=ASKED) == [{"kind": "CONFIRM"}]
    assert plan("아니 하지 마", pending=ASKED) == [{"kind": "CANCEL"}]
    fixed = plan("아니 민수한테 전화해서 20분 늦는다고 전해 줘", pending=ASKED)
    assert fixed == [{"kind": "AI_CALL", "device": {"name": "민수", "body": "20분 늦는다"}}]
