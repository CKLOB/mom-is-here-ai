"""통화에서 말로 앱 바꾸기 (#226). 시각은 가짜 시계로 재고 server와 모델은 부르지 않는다."""

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import SecretStr

from app.actions import service as actions
from app.actions.judge import WAIT_SECONDS
from app.actions.results import CHECK_APP_LINE, ActionResult, fixed_answer
from app.actions.schemas import ActionCommand, PlanRequest, PlanResponse
from app.calls import act as calls_act
from app.calls import service
from app.calls.act import NOT_DONE, open_server
from app.calls.router import get_call_deps
from app.calls.schemas import CallContext
from app.calls.speech_text import to_speech
from app.chat import service as chat
from app.chat.schemas import ChatTurn
from app.config import Settings
from app.errors import ProblemError
from app.life import CAN_CHANGE, NO_CHANGES, LifeContext
from tests.calls.test_turn_end import Talk, talk

ORDER = "우유 장보기에 넣어줘"
DELETE = "우유 장보기에서 지워줘"
CHAT = "우유 어디 둬"


def result(kind: str, status: str, text: str = "", **patch: Any) -> ActionResult:
    return ActionResult.model_validate({"kind": kind, "status": status, "text": text} | patch)


MILK = result("ADD_SHOPPING", "DONE", "'우유'를 장보기에 추가했어요.", undoable=True)
ASK = result("DELETE_SHOPPING", "NEEDS_CONFIRM", "'우유' 장보기 항목을 지울까요?")
DELETED = result("CONFIRM", "DONE", "'우유' 장보기 항목을 지웠어요.", undoable=True)
DENTIST = result(
    "ADD_EVENT", "DONE", "'치과'(12월 24일 15:00~16:00) 일정을 추가했어요.", undoable=True
)


def fake_plan(req: PlanRequest) -> PlanResponse:
    """확인과 되돌리기는 실제 규칙을 쓰고, 모델 대신 "넣어"와 "지워"만 알아듣는다."""
    if (decided := actions.by_rule(req)) is not None:
        return PlanResponse(commands=decided)
    if "지워" in req.message:
        return PlanResponse(commands=[ActionCommand(kind="DELETE_SHOPPING", title="우유")])
    if "넣어" in req.message:
        return PlanResponse(commands=[ActionCommand(kind="ADD_SHOPPING", title="우유")])
    return PlanResponse(commands=[])


def cut_plan(req: PlanRequest) -> PlanResponse:
    """시킨 일이 5개를 넘어 뒤의 것을 뺐다."""
    return fake_plan(req).model_copy(update={"truncated": True})


def order(
    monkeypatch: pytest.MonkeyPatch,
    script: list[tuple[float, str]],
    *,
    verdicts: list[tuple[float, bool]] | None = None,
    plan: Callable[[PlanRequest], PlanResponse] = fake_plan,
    **kwargs: Any,
) -> Talk:
    finals = sum(not text.startswith("…") for _, text in script)
    verdicts = [(0.1, True)] * finals if verdicts is None else verdicts
    return talk(monkeypatch, script, verdicts, plan=plan, early=True, **kwargs)


def kinds(r: Talk) -> list[list[str]]:
    return [k for _, k in r.acted]


# --- 실행하는 때 ---


def test_order_is_sent_after_the_verdict_and_told_after_it_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER)],
        plan_seconds=0.3,
        acts=[(0.5, [MILK])],
        replies=["미리 만든 답이야.", "우유 장보기에 넣어 뒀어."],
        reply_seconds=0.2,
    )
    # 명령은 판단(0.1초)과 함께 묻기 시작해 1.3초에 나온다. 저장된 1.8초 뒤에야 답을 만든다
    assert [at for at, _ in r.planned] == [1.0]
    assert r.acted == [(1.3, ["ADD_SHOPPING"])] and r.settled == [1.8]
    assert r.answered[-1] == (1.8, ORDER)
    assert "<앱결과>" in r.prompts[-1][0] and "'우유'를 장보기에 추가했어요" in r.prompts[-1][0]
    assert r.spoken[1:] == ["우유 장보기에 넣어 뒀어."] and r.spoken_at[1:] == [2.0]


def test_order_waits_for_the_verdict_even_if_the_plan_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER)],
        verdicts=[(0.4, True)],
        acts=[(0.0, [MILK])],
        replies=["", "우유 넣어 뒀어."],
    )
    assert r.acted == [(1.4, ["ADD_SHOPPING"])]


def test_nothing_is_sent_for_partials_or_speech_that_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, ORDER), (1.2, "…말고"), (2.0, "말고 두부 넣어줘")]
    r = order(
        monkeypatch,
        script,
        verdicts=[(0.4, True), (0.1, True)],
        acts=[(0.0, [MILK])],
        replies=["우유 넣어 뒀어."] * 3,
    )
    assert [p.message for _, p in r.planned] == [ORDER, f"{ORDER} 말고 두부 넣어줘"]
    assert r.acted == [(2.1, ["ADD_SHOPPING"])]
    r = order(monkeypatch, [(1.0, f"…{ORDER}")])
    assert (r.planned, r.acted) == ([], [])


def test_ending_the_call_before_the_verdict_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert order(monkeypatch, [(1.0, ORDER)], verdicts=[(0.4, True)], end=1.2).acted == []


def test_order_without_end_judgement_is_sent_on_the_final(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(
        monkeypatch,
        [(1.0, ORDER)],
        None,
        plan=fake_plan,
        plan_seconds=0.3,
        acts=[(0.0, [MILK])],
        replies=["우유 넣어 뒀어."],
    )
    assert r.acted == [(1.3, ["ADD_SHOPPING"])]
    assert r.spoken[1:] == ["우유 넣어 뒀어."]


def test_call_without_the_claim_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], can_act=False)
    assert (r.planned, r.acted) == ([], [])
    assert r.answered == [(1.0, ORDER)] and r.spoken[1:] == ["그래."]


# --- 시키지 않은 말은 느려지지 않는다 ---


@pytest.mark.parametrize(
    ("plan_seconds", "late"),
    [(0.0, 0.0), (WAIT_SECONDS, 0.0), (0.9, 0.0), (1.5, 0.5)],
    ids=["rule", "fast-judge", "model", "slow"],
)
@pytest.mark.parametrize("judge", [True, False], ids=["judge", "no-judge"])
def test_answer_waits_only_for_the_part_of_the_plan_longer_than_itself(
    monkeypatch: pytest.MonkeyPatch, plan_seconds: float, late: float, judge: bool
) -> None:
    on, off = (
        talk(
            monkeypatch,
            [(1.0, CHAT)],
            [(0.1, True)] if judge else None,
            plan=fake_plan,
            plan_seconds=plan_seconds,
            can_act=can_act,
            early=True,
            reply_seconds=1.0,
        )
        for can_act in (True, False)
    )
    assert on.spoken == off.spoken and on.acted == []
    assert on.spoken_at[1] == round(off.spoken_at[1] + late, 2)
    # 미리 만든 답 하나만 만든다
    assert len(on.answered) == 1


def test_without_early_answers_the_plan_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """AI Hub는 자리가 하나라 버릴 수 있는 답을 함께 만들지 않는다."""
    r = talk(monkeypatch, [(1.0, CHAT)], [(0.1, True)], plan=fake_plan, plan_seconds=0.3)
    assert [at for at, _ in r.planned] == [1.1] and r.answered == [(1.4, CHAT)]


# --- 실패 ---


NEWS = "오늘 친구 만났어"
UNCLEAR = "응 그 우유 말하는 거야"


def fail(req: PlanRequest) -> PlanResponse:
    """규칙이 정하지 못해 모델까지 간 말은 모두 실패한다."""
    if (decided := actions.by_rule(req)) is not None:
        return PlanResponse(commands=decided)
    raise ProblemError(502, "UPSTREAM_INVALID_RESPONSE", "x", retryable=True)


def test_failed_plan_never_sounds_done(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], plan=fail, replies=["", "우유 넣어 뒀어."])
    assert r.acted == [] and r.spoken[1:] == ["이건 아직 못 했어."]


@pytest.mark.parametrize("judge", [True, False], ids=["judge", "no-judge"])
def test_failed_plan_of_plain_talk_uses_the_answer_already_made(
    monkeypatch: pytest.MonkeyPatch, judge: bool
) -> None:
    """모델이 멈춰도 보통 말마다 못 했다고 하지 않는다. 답을 새로 만들지도 않는다."""
    r = talk(
        monkeypatch,
        [(1.0, NEWS), (5.0, NEWS)],
        [(0.1, True)] * 2 if judge else None,
        plan=fail,
        early=True,
        reply_seconds=1.0,
        replies=["재밌었겠네.", "또 만났구나."],
    )
    assert [p.message for _, p in r.planned] == [NEWS, NEWS] and r.acted == []
    assert r.spoken[1:] == ["재밌었겠네.", "또 만났구나."]
    assert [at for at, _ in r.answered] == [1.0, 5.0] and r.spoken_at[1:] == [2.0, 6.0]


def test_slow_plan_of_plain_talk_uses_the_answer_already_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(monkeypatch, [(1.0, NEWS)], plan_seconds=60, replies=["재밌었겠네."], end=20)
    assert r.spoken[1:] == [service.FILLER["ko"], "재밌었겠네."] and len(r.answered) == 1
    assert r.spoken_at[2] == 1.0 + service._PLAN_SECONDS


def test_answers_of_a_call_that_can_act_are_told_not_to_claim_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """생활 정보가 없는 통화에도 규칙이 있다. 결과를 말하는 답에는 결과의 규칙이 대신한다."""
    plain = order(monkeypatch, [(1.0, NEWS)], plan=fail)
    known = order(
        monkeypatch,
        [(1.0, NEWS)],
        plan=fail,
        context=CallContext(style="gentle", life_context=LifeContext(shopping=["두부"])),
    )
    for r in (plain, known):
        assert r.prompts[-1][0].count(NO_CHANGES.strip()) == 1
    told = order(monkeypatch, [(1.0, ORDER)], acts=[(0.0, [MILK])])
    assert NO_CHANGES.strip() not in told.prompts[-1][0]
    off = order(monkeypatch, [(1.0, NEWS)], can_act=False)
    assert NO_CHANGES.strip() not in off.prompts[-1][0]


def test_failed_plan_while_waiting_for_a_yes_asks_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """ "응"이었을 수 있다. 못 했다고 하고 다시 물은 뒤의 "응"은 확인이다."""
    r = order(
        monkeypatch,
        [(1.0, DELETE), (5.0, UNCLEAR), (11.0, "…응"), (11.5, "응")],
        plan=lambda req: fail(req) if req.message == UNCLEAR else fake_plan(req),
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        replies=["", "우유 장보기에서 지울까?", "우유 지웠어."],
        end=16,
    )
    assert " ".join(r.spoken[2:4]) == f"이건 아직 못 했어. {r.planned[1][1].pending}"
    assert kinds(r) == [["DELETE_SHOPPING"], ["CONFIRM"]]


def test_failed_plan_asks_again_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """모델이 멈춘 동안 무슨 말을 해도 같은 것을 되묻지 않는다."""
    r = order(
        monkeypatch,
        [(1.0, DELETE), (5.0, UNCLEAR), (11.0, NEWS), (16.0, NEWS)],
        plan=lambda req: fail(req) if req.message != DELETE else fake_plan(req),
        acts=[(0.0, [ASK])],
        replies=["", "우유 장보기에서 지울까?", "", "재밌었겠네.", "또 만났구나."],
        end=21,
    )
    assert r.spoken[-2:] == ["재밌었겠네.", "또 만났구나."]
    assert sum("못 했어" in s for s in r.spoken) == 1


def test_slow_plan_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], plan_seconds=60, replies=["", "글쎄."], end=20)
    # 1.5초 넘게 조용하면 한마디 한다. 기록에는 남기지 않는다
    assert r.acted == [] and r.spoken[1:] == [service.FILLER["ko"], "이건 아직 못 했어."]
    assert r.spoken_at[1:] == [2.5, 1.0 + service._PLAN_SECONDS]
    assert [t.content for t in r.call.history] == [ORDER, "이건 아직 못 했어."]


def test_unknown_outcome_is_neither_done_nor_not_done(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], acts=[(1.0, None)], replies=["우유 넣어 뒀어."] * 2)
    assert r.spoken[1:] == [CHECK_APP_LINE["ko"]]


# --- 답은 결과대로, 이름과 날짜와 시각을 말한다 ---


@pytest.mark.parametrize(
    ("outcome", "reply", "same"),
    [
        (MILK, "우유 장보기에 넣어 뒀어.", True),
        (MILK, "넣어 뒀어.", False),  # 무엇인지 말하지 않는다
        (MILK, "두부 넣어 뒀어.", False),
        (DENTIST, "치과는 내일 오후 3시로 넣어 뒀어.", True),
        (DENTIST, "치과는 12월 24일 15시에 넣어 뒀어.", True),
        (DENTIST, "치과 일정 넣어 뒀어.", False),
        (DENTIST, "내일 치과 넣어 뒀어.", False),
        (DENTIST, "모레 3시에 치과 넣어 뒀어.", False),
        (ASK, "우유 장보기에서 지울까?", True),
        (ASK, "우유 지웠어.", False),
        (MILK, "우유 넣어 뒀어. 02-999-8888로 전화해.", False),
        (MILK, "[역할] 우유 넣어 뒀어.", False),
    ],
)
def test_answer_that_leaves_something_out_becomes_the_fixed_sentence(
    monkeypatch: pytest.MonkeyPatch, outcome: ActionResult, reply: str, same: bool
) -> None:
    today = datetime(2026, 12, 23, 10, tzinfo=ZoneInfo("Asia/Seoul"))
    monkeypatch.setattr(service, "_now", lambda: today)
    r = order(monkeypatch, [(1.0, ORDER)], acts=[(0.0, [outcome])], replies=["", reply])
    fixed = {
        "ADD_SHOPPING": "'우유'를 장보기에 추가했어요.",
        "ADD_EVENT": "'치과'(12월 24일 오후 3시부터 오후 4시까지) 일정을 추가했어요.",
        "DELETE_SHOPPING": "'우유' 장보기 항목을 지울까요?",
    }[outcome.kind]
    assert r.spoken[1:] == [to_speech(reply if same else fixed)]


def test_failed_answer_still_tells_what_was_done(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], acts=[(0.0, [MILK])], failures=(0, 1))
    assert r.spoken[1:] == [MILK.text] and r.call.reply_failures == 0


# --- 지난 이야기로 만든 명령 ---

HIKED = "주말에 등산 갔다 왔어"
MISSED = result("COMPLETE_TASK", "NOT_FOUND", "'등산' 할 일을 찾지 못했어요.")


def misread(req: PlanRequest) -> PlanResponse:
    """모델이 지난 이야기를 할 일 완료로 읽는다."""
    if (decided := actions.by_rule(req)) is not None:
        return PlanResponse(commands=decided)
    return PlanResponse(commands=[ActionCommand(kind="COMPLETE_TASK", title="등산")])


def test_talk_misread_as_an_order_keeps_the_answer_already_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, HIKED), (5.0, CHAT)],
        plan=lambda req: misread(req) if req.message == HIKED else fake_plan(req),
        acts=[(0.3, [MISSED])],
        reply_seconds=1.0,
        replies=["다리 안 아파?", "냉장고에 둬."],
        tasks=["등산 가기"],
    )
    assert r.acted == [(1.1, ["COMPLETE_TASK"])]
    assert r.spoken[1:] == ["다리 안 아파?", "냉장고에 둬."]
    assert [at for at, _ in r.answered] == [1.0, 5.0] and r.spoken_at[1] == 2.0
    # 하지 않은 일이라 할 일 제안에서 빼지 않는다
    assert [t["title"] for t in r.sent[-1]["taskCandidates"]] == ["등산 가기"]


def test_only_the_missed_part_of_talk_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, HIKED)],
        plan=misread,
        acts=[(0.0, [MISSED, MILK])],
        replies=["다리 안 아파?", "우유 장보기에 넣어 뒀어."],
    )
    assert "등산" not in r.prompts[-1][0].split("<앱결과>")[1]
    assert r.spoken[1:] == ["우유 장보기에 넣어 뒀어."]


def test_clear_order_not_found_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, "등산 완료해 줘")],
        plan=misread,
        acts=[(0.0, [MISSED])],
        replies=["", "글쎄."],
    )
    assert "찾지 못했어요" in " ".join(r.spoken[1:])


def test_missed_talk_is_not_told_later_when_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, HIKED), (1.5, CHAT)],
        plan=lambda req: misread(req) if req.message == HIKED else fake_plan(req),
        acts=[(1.0, [MISSED])],
        barge_in=True,
        cut_ins=[],
        replies=["", "냉장고에 둬."],
    )
    assert "찾지" not in " ".join(r.spoken)


def test_expired_confirmation_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """ "응"은 시키는 말이 아니어도, 지우지 못한 것을 숨기지 않는다."""
    gone = result("CONFIRM", "NOT_FOUND", "확인할 일을 찾지 못했어요.")
    r = order(
        monkeypatch,
        [(1.0, DELETE), (4.0, "…응"), (4.5, "응")],
        acts=[(0.0, [ASK]), (0.0, [gone])],
        replies=["", "우유 장보기에서 지울까?", "", "글쎄."],
    )
    assert "찾지 못했어요" in " ".join(r.spoken[2:])


# --- 5개를 넘어 하지 못한 나머지 ---

REST = to_speech(fixed_answer([], "ko", truncated=True))


@pytest.mark.parametrize(
    ("reply", "same"),
    [("우유 넣어 뒀어. 나머지는 아직 못 했으니 다시 말해 줘.", True), ("우유 넣어 뒀어.", False)],
)
def test_answer_says_the_rest_was_not_done(
    monkeypatch: pytest.MonkeyPatch, reply: str, same: bool
) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], plan=cut_plan, acts=[(0.0, [MILK])], replies=["", reply])
    assert "[안 함: 한 번에 5개까지]" in r.prompts[-1][0]
    assert " ".join(r.spoken[1:]) == (reply if same else f"{MILK.text} {REST}")


def test_rest_is_told_even_if_the_outcome_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, ORDER)], plan=cut_plan, acts=[(0.0, None)])
    assert " ".join(r.spoken[1:]) == f"{CHECK_APP_LINE['ko']} {REST}"


def test_rest_cut_off_is_told_in_the_next_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, "아니 계란은 어디에 두냐고")],
        plan=lambda req: cut_plan(req) if req.message == ORDER else fake_plan(req),
        acts=[(0.0, [MILK])],
        barge_in=True,
        replies=["", "우유 넣어 뒀어. 나머지는 아직 못 했으니 다시 말해 줘.", "냉장고에 둬."],
        sentence_seconds=3.0,
        end=20,
    )
    assert r.interrupted == [2.0]
    assert " ".join(r.spoken[2:]).endswith(f"{MILK.text} {REST} 냉장고에 둬.")


def test_question_is_still_confirmed_when_the_rest_was_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (7.0, "…응"), (7.5, "응")],
        plan=lambda req: cut_plan(req) if req.message == DELETE else fake_plan(req),
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        replies=["", "글쎄."],
        end=12,
    )
    assert " ".join(r.spoken[1:-1]) == f"{ASK.text} {REST}"
    assert kinds(r) == [["DELETE_SHOPPING"], ["CONFIRM"]]


# --- 확인과 되돌리기 ---


def test_yes_after_the_question_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (4.0, "…응"), (4.5, "응")],
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        replies=["", "우유 장보기에서 지울까?", "", "우유 지웠어."],
        sentence_seconds=1.0,
    )
    assert kinds(r) == [["DELETE_SHOPPING"], ["CONFIRM"]]
    assert r.planned[-1][1].pending == ASK.text
    assert r.spoken[-1] == "우유 지웠어."


def test_no_after_the_question_cancels(monkeypatch: pytest.MonkeyPatch) -> None:
    kept = result("CANCEL", "DONE", "'우유' 장보기 항목 삭제를 취소했어요.")
    r = order(
        monkeypatch,
        [(1.0, DELETE), (4.0, "…아니"), (4.5, "아니")],
        acts=[(0.0, [ASK]), (0.0, [kept])],
    )
    assert kinds(r) == [["DELETE_SHOPPING"], ["CANCEL"]]


@pytest.mark.parametrize("barge_in", [False, True])
def test_yes_started_during_the_question_is_not_a_confirmation(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool
) -> None:
    """맞장구가 질문 중에 시작돼 끝난 뒤 확정된다. 버리고, 뒤에 온 "응"은 확인으로 본다."""
    r = order(
        monkeypatch,
        # 질문은 1.1초부터 3.1초까지다
        [(1.0, DELETE), (2.9, "…응"), (3.3, "응"), (4.0, "…응"), (4.5, "응")],
        verdicts=[(0.1, True), (0.1, True)],
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        replies=["", "우유 장보기에서 지울까?"],
        sentence_seconds=2.0,
        barge_in=barge_in,
        cut_ins=[] if barge_in else None,
    )
    assert r.acted[1:] == [(4.6, ["CONFIRM"])]


def test_echo_of_the_question_is_not_a_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (2.6, "…지워도"), (2.8, "지워도 돼"), (4.0, "…응"), (4.5, "응")],
        verdicts=[(0.1, True), (0.1, True)],
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        replies=["", "우유 장보기에서 지워도 돼?"],
        sentence_seconds=1.0,
        barge_in=True,
    )
    assert r.acted[1:] == [(4.6, ["CONFIRM"])]


def test_only_the_very_next_words_answer_the_question(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (3.0, CHAT), (5.0, "응")],
        acts=[(0.0, [ASK])],
        replies=["", "우유 장보기에서 지울까?", "냉장고에 둬. 알겠지?"],
    )
    assert kinds(r) == [["DELETE_SHOPPING"]] and r.planned[-1][1].pending is None


def test_yes_to_the_silence_prompt_is_not_a_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (155.0, "응")],
        acts=[(0.0, [ASK])],
        replies=["", "우유 장보기에서 지울까?"],
        end=160,
    )
    assert service.SILENCE_PROMPT["ko"] in r.spoken
    assert kinds(r) == [["DELETE_SHOPPING"]]


@pytest.mark.parametrize(
    "outcome",
    [[ASK], [MILK, result("DELETE_TASK", "NEEDS_CONFIRM", "'빨래' 할 일을 지울까요?")]],
    ids=["question", "other-result"],
)
def test_yes_is_not_a_confirmation_when_the_question_was_replaced(
    monkeypatch: pytest.MonkeyPatch, outcome: list[ActionResult]
) -> None:
    """금지 표현 때문에 무엇을 지울지 묻지 못했다. 듣지 못한 일을 "응"으로 확정하지 않는다."""
    blocked = chat.blocked
    monkeypatch.setattr(
        chat, "blocked", lambda text, *a, **k: "'우유'" in text or blocked(text, *a, **k)
    )
    r = order(
        monkeypatch,
        [(1.0, DELETE), (4.0, "…응"), (4.5, "응")],
        acts=[(0.0, outcome), (0.0, [DELETED])],
        replies=["", "글쎄."],
    )
    assert r.spoken[1] == CHECK_APP_LINE["ko"] and r.spoken.count(CHECK_APP_LINE["ko"]) == 1
    assert kinds(r) == [["DELETE_SHOPPING"]] and r.planned[-1][1].pending is None


def test_yes_is_not_a_confirmation_when_the_guard_swallowed_the_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """앞서 말한 결과와 이어 붙여 보면 가드에 걸려, 묻는 문장이 대체 문장으로 바뀌었다."""
    blocked = chat.blocked
    monkeypatch.setattr(
        chat,
        "blocked",
        lambda text, *a, **k: MILK.text in text and "지울까" in text or blocked(text, *a, **k),
    )
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, "아니 계란은 이제 지워줘"), (12.0, "…응"), (12.5, "응")],
        acts=[(0.0, [MILK]), (0.0, [ASK]), (0.0, [DELETED])],
        barge_in=True,
        replies=["", "우유 장보기에 넣어 뒀어.", "", "우유 장보기에서 지울까?"],
        sentence_seconds=3.0,
        end=20,
    )
    assert service.FALLBACK["ko"] in r.spoken
    assert kinds(r) == [["ADD_SHOPPING"], ["DELETE_SHOPPING"]]


def test_undo_right_after(monkeypatch: pytest.MonkeyPatch) -> None:
    undone = result("UNDO", "DONE", "'우유' 장보기 추가를 되돌렸어요.")
    r = order(
        monkeypatch,
        [(1.0, ORDER), (3.0, "취소해줘"), (5.0, "취소해줘")],
        acts=[(0.0, [MILK]), (0.0, [undone])],
    )
    # 되돌린 뒤에는 되돌릴 것이 없어 두 번째 "취소해줘"는 명령이 아니다
    assert kinds(r) == [["ADD_SHOPPING"], ["UNDO"]]


# --- 끼어들기와 끊김 ---


def test_cutting_in_while_saving_does_not_save_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER), (1.5, CHAT)],
        acts=[(2.0, [MILK])],
        barge_in=True,
        cut_ins=[],
        reply_seconds=2.5,
        replies=["냉장고에 둬."],
        end=15,
    )
    assert kinds(r) == [["ADD_SHOPPING"]] and r.settled == [3.1]
    # 저장한 말은 새 말과 합치지 않는다
    assert [p.message for _, p in r.planned] == [ORDER, CHAT]
    # 답을 만드는 사이에 저장돼 그 답 끝에 알린다
    assert r.spoken[1:] == ["냉장고에 둬.", MILK.text]


def test_order_cut_off_before_it_is_sent_is_not_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    """명령을 알아듣기 전에 뜸 들이는 소리를 듣고 말을 이었다. 앞말과 합쳐 한 번만 실행한다."""
    r = order(
        monkeypatch,
        [(1.0, ORDER), (3.5, "그리고 계란은 어디에 두냐고")],
        plan_seconds=3.0,
        acts=[(0.0, [MILK])],
        barge_in=True,
        cut_ins=[(0.1, True)],
        replies=["", "", "우유 장보기에 넣어 뒀어."],
        sentence_seconds=1.5,
        end=15,
    )
    assert r.spoken[1] == service.FILLER["ko"] and r.interrupted == [3.6]
    assert [p.message for _, p in r.planned][-1] == f"{ORDER} 그리고 계란은 어디에 두냐고"
    assert kinds(r) == [["ADD_SHOPPING"]]


def test_words_over_the_filler_are_kept_but_its_echo_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """끼어들기를 꺼도 뜸 들이는 소리 위에 한 말은 버리지 않는다. 아직 답하지 않았다."""
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.6, "…음"), (2.9, "음 보자"), (3.0, f"…{CHAT[:2]}"), (3.4, CHAT)],
        plan_seconds=2.6,
        acts=[(0.0, [MILK])],
        replies=["", "우유 장보기에 넣어 뒀어."],
        sentence_seconds=1.0,
        end=15,
    )
    assert kinds(r) == [["ADD_SHOPPING"]]
    assert [p.message for _, p in r.planned] == [ORDER, CHAT]


def test_undo_is_told_without_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    undone = result("UNDO", "DONE", "'우유' 장보기 추가를 되돌렸어요.")
    r = order(monkeypatch, [(1.0, "방금 거 취소해줘")], acts=[(0.0, [undone])], search_seconds=0.2)
    assert r.answered == [] and r.spoken[1:] == [undone.text]


def test_shared_question_is_told_in_the_servers_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """남에게 보이는 일은 모델이 바꾸지 못하고, 찾지 못한 일도 알린다 (#237)."""
    ask = result("ASK_PARENT", "NEEDS_CONFIRM", "엄마에게 질문을 보낼까요? 내용: 설탕 넣어?")
    gone = result("ASK_PARENT", "NOT_FOUND", "연결된 부모님이 없어요.")
    sent = PlanResponse(commands=[ActionCommand(kind="ASK_PARENT", person="엄마")])
    for told, expected in ((ask, f"{ask.text} 이대로 할까?"), (gone, fixed_answer([gone], "ko"))):
        r = order(
            monkeypatch,
            [(1.0, "엄마한테 설탕 넣는지 물어봐 줘")],
            plan=lambda req: sent,
            acts=[(0.0, [told])],
            search_seconds=0.2,
        )
        assert r.answered == [] and " ".join(r.spoken[1:]) == expected


def test_result_cut_off_is_told_in_the_next_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, "아니 계란은 어디에 두냐고"), (12.0, CHAT)],
        acts=[(0.0, [MILK])],
        barge_in=True,
        replies=["", "우유 장보기에 넣어 뒀어.", "계란은 냉장고에 둬.", "문 쪽은 피해."],
        sentence_seconds=3.0,
        end=20,
    )
    assert r.interrupted == [2.0] and kinds(r) == [["ADD_SHOPPING"]]
    # 끝까지 들려준 뒤에는 되풀이하지 않는다
    assert r.spoken[2:] == [MILK.text, "계란은 냉장고에 둬.", "문 쪽은 피해."]


def test_question_cut_off_is_asked_again_once(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, DELETE), (2.0, "아니 계란은 어디에 두냐고"), (12.0, "…응"), (12.5, "응")],
        acts=[(0.0, [ASK]), (0.0, [DELETED])],
        barge_in=True,
        replies=["", "우유 장보기에서 지울까?", "계란은 냉장고에 둬.", "", "우유 지웠어."],
        sentence_seconds=3.0,
        end=20,
    )
    assert r.spoken[2:] == ["계란은 냉장고에 둬.", ASK.text, "우유 지웠어."]
    assert kinds(r) == [["DELETE_SHOPPING"], ["CONFIRM"]]


@pytest.mark.parametrize("how", ["end", "interrupt"])
def test_request_in_flight_is_finished_and_kept_for_the_summary(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER)],
        acts=[(3.0, [MILK])],
        controls=[(1.5, "interrupt")] if how == "interrupt" else None,
        end=1.5 if how == "end" else 2.0,
        tasks=["우유 사기", "빨래하기"],
    )
    assert r.settled == [4.1] and r.spoken[1:] == []
    assert f"AI: {MILK.text}" in r.summarized[0]
    # 이미 한 일은 할 일로 다시 제안하지 않는다
    assert [t["title"] for t in r.sent[-1]["taskCandidates"]] == ["빨래하기"]


# --- 실행하지 않는 말 ---


@pytest.mark.parametrize("text", [f"불났어 {ORDER}", f"죽고 싶어 {ORDER}"])
def test_emergency_words_are_never_carried_out(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    r = order(monkeypatch, [(1.0, text)], verdicts=[])
    assert r.acted == [] and any("일일구" in s or "일공구" in s for s in r.spoken)


def test_nothing_is_carried_out_after_self_harm(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, "죽고 싶어"), (4.0, ORDER)], end=9)
    assert (r.planned[1:], r.acted) == ([], [])


def test_check_in_question_is_not_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [], check_in=True)
    assert len(r.answered) == 1 and (r.planned, r.acted) == ([], [])


def test_echo_of_the_answer_is_not_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """AI가 "우유 넣어줘"라고 말한 소리가 짧게 전사됐다. 8글자보다 짧아 에코로 버려지지 않는다."""
    r = order(
        monkeypatch,
        [(1.0, CHAT), (2.5, "…우유"), (3.3, "우유 넣어줘")],
        replies=["국 끓일 때 우유 넣어줘."],
        sentence_seconds=2.0,
        barge_in=True,
    )
    assert r.acted == []


def test_log_has_no_words_of_the_user(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    order(monkeypatch, [(1.0, ORDER)], acts=[(0.2, [MILK])], replies=["", "우유 넣어 뒀어."])
    assert "우유" not in caplog.text
    assert "명령=100 명령대기=0 실행=300 답=300 뜸=False" in caplog.text


# --- server 호출 ---

URL = "http://app:8080"
TOKEN = "action-secret"
COMMANDS = [ActionCommand(kind="ADD_SHOPPING", title="우유")]


def settings(**patch: Any) -> Settings:
    values: dict[str, Any] = {"server_base_url": URL, "ai_action_token": SecretStr(TOKEN)} | patch
    return Settings(_env_file=None, service_token=SecretStr("t"), **values)


def send(*answers: Any) -> tuple[list[ActionResult] | None, list[httpx.Request]]:
    """차례로 돌려줄 응답이나 던질 예외. (결과, server가 받은 요청)"""
    requests: list[httpx.Request] = []
    left = iter(answers)

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        answer = next(left)
        if isinstance(answer, Exception):
            raise answer
        if answer == "slow":
            await asyncio.sleep(10)
        assert isinstance(answer, httpx.Response)
        return answer

    async def main() -> list[ActionResult] | None:
        async with open_server(settings(), httpx.MockTransport(handle)) as act:
            assert act is not None
            return await act("call/7", COMMANDS)

    return asyncio.run(main()), requests


def ok(*results: ActionResult) -> httpx.Response:
    return httpx.Response(200, json={"results": [r.model_dump(by_alias=True) for r in results]})


def test_request_follows_the_server_contract() -> None:
    results, [request] = send(ok(MILK))
    assert results == [MILK]
    assert str(request.url) == f"{URL}/internal/ai-calls/call%2F7/actions"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    body = json.loads(request.content)
    assert body.pop("requestId") and len(body) == 1
    assert body["commands"] == [{"kind": "ADD_SHOPPING", "title": "우유", "all": False}]


@pytest.mark.parametrize(
    "first",
    [
        httpx.ConnectError("down"),
        httpx.Response(503),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"results": []}),
        "slow",
    ],
    ids=["connect", "5xx", "not-json", "missing-results", "timeout"],
)
def test_same_request_is_sent_once_more(monkeypatch: pytest.MonkeyPatch, first: Any) -> None:
    monkeypatch.setattr(calls_act, "ACT_SECONDS", 0.05)
    results, requests = send(first, ok(MILK))
    assert results == [MILK] and len(requests) == 2
    assert requests[0].content == requests[1].content


def test_outcome_is_unknown_after_two_failures() -> None:
    results, requests = send(httpx.ReadTimeout("x"), httpx.Response(404))
    assert results is None and len(requests) == 2


@pytest.mark.parametrize("status", [400, 401, 404])
def test_refused_request_is_certainly_not_done(status: int) -> None:
    results, requests = send(httpx.Response(status))
    assert results == [NOT_DONE] and len(requests) == 1


def test_server_log_has_only_kind_status_and_time(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="app")
    send(httpx.ConnectError(f"{URL} {TOKEN}"), ok(MILK))
    said = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("app"))
    assert "ADD_SHOPPING=DONE" in said and "ConnectError" in said
    assert not any(word in said for word in ("우유", TOKEN, "app:8080", "call"))


@pytest.mark.parametrize(
    ("patch", "on"),
    [({}, True), ({"server_base_url": ""}, False), ({"ai_action_token": SecretStr("")}, False)],
)
def test_server_is_called_only_when_both_settings_are_present(
    patch: dict[str, Any], on: bool
) -> None:
    async def main() -> bool:
        async for deps in get_call_deps(settings(**patch)):
            return deps.act is not None and deps.plan is not None
        raise AssertionError

    assert asyncio.run(main()) is on


def test_call_uses_the_same_plan_as_the_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """규칙, 빠른 판단, 모델을 모두 거치는 make_plan 하나를 쓴다."""
    asked: list[tuple[Settings, PlanRequest]] = []

    def make_plan(settings: Settings, req: PlanRequest) -> PlanResponse:
        asked.append((settings, req))
        return PlanResponse(commands=[])

    monkeypatch.setattr("app.calls.router.make_plan", make_plan)
    config = settings()
    req = PlanRequest(message=CHAT, now=datetime(2026, 12, 23, tzinfo=ZoneInfo("Asia/Seoul")))

    async def main() -> None:
        async for deps in get_call_deps(config):
            assert deps.plan and deps.plan(req) == PlanResponse(commands=[])

    asyncio.run(main())
    assert asked == [(config, req)]


def test_history_sent_to_the_plan_is_this_call_only(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(monkeypatch, [(1.0, CHAT), (3.0, ORDER)], acts=[(0.0, [MILK])], replies=["냉장고."])
    assert r.planned[-1][1].history == [
        ChatTurn(role="user", content=CHAT),
        ChatTurn(role="assistant", content="냉장고."),
    ]


# --- 되묻기와 이어 말하기 (#235) ---


SALON = "내일 미용실 일정 넣어줘"
NO_TIME = result("ADD_EVENT", "INVALID", "시각을 알려 주세요.")
SALON_DONE = result(
    "ADD_EVENT", "DONE", "'미용실'(12월 24일 15:00~16:00) 일정을 추가했어요.", undoable=True
)


def salon_plan(req: PlanRequest) -> PlanResponse:
    """실제 plan에 가짜 모델을 넣었다. 말에 있는 것만 낸다."""

    def model(_: str, prompt: str) -> actions.PlanDraft:
        message = prompt.rsplit("<이번말>\n", 1)[1].split("\n</이번말>")[0]
        drafts: list[dict[str, Any]] = []
        if "우유" in message:
            drafts.append({"kind": "ADD_SHOPPING", "title": "우유"})
        if "미용실" in message:
            slots = {"date": "내일", "time": "세 시"}
            said = [{"slot": k, "text": v} for k, v in slots.items() if v in message]
            drafts.append({"kind": "ADD_EVENT", "title": "미용실", "said": said})
        return actions.PlanDraft(commands=[actions.CommandDraft.model_validate(d) for d in drafts])

    return actions.plan(req, model)


def test_missing_time_is_asked_and_the_next_words_complete_the_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, SALON), (4.0, "세 시쯤")],
        plan=salon_plan,
        acts=[(0.0, [NO_TIME]), (0.0, [SALON_DONE])],
        replies=["미용실 12월 24일 오후 3시로 넣어 뒀어."],
        reply_seconds=0.5,
    )
    assert r.spoken[1] == "몇 시로 넣을까?" and r.spoken[2].endswith("세 시로 넣어 뒀어.")
    # 되묻는 말은 답변 모델을 기다리지 않는다
    assert r.spoken_at[1] == 1.1
    assert kinds(r) == [["ADD_EVENT"], ["ADD_EVENT"]]


def test_answer_over_the_question_is_joined_and_it_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, SALON), (2.0, "세 시로 해줘")],
        plan=salon_plan,
        acts=[(0.0, [NO_TIME]), (0.0, [SALON_DONE])],
        barge_in=True,
        replies=["", "", "", "미용실 12월 24일 오후 3시로 넣어 뒀어."],
        sentence_seconds=3.0,
        end=15,
    )
    assert r.interrupted == [2.0] and kinds(r) == [["ADD_EVENT"], ["ADD_EVENT"]]
    assert r.spoken.count("몇 시로 넣을까?") == 1


def test_other_talk_after_the_question_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, SALON), (4.0, "배고파")],
        plan=salon_plan,
        acts=[(0.0, [NO_TIME])],
        replies=["", "밥부터 먹자."],
    )
    assert kinds(r) == [["ADD_EVENT"]] and r.spoken[1:] == ["몇 시로 넣을까?", "밥부터 먹자."]


def test_failed_plan_of_the_answer_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    def once(req: PlanRequest) -> PlanResponse:
        return salon_plan(req) if req.message == SALON else fail(req)

    r = order(
        monkeypatch,
        [(1.0, SALON), (4.0, "세 시")],
        plan=once,
        acts=[(0.0, [NO_TIME])],
        replies=[""],
    )
    assert r.spoken[1:] == ["몇 시로 넣을까?", "이건 아직 못 했어."]


def test_next_answer_knows_what_was_done_in_this_call(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, "아니 계란은 어디에 두냐고"), (12.0, CHAT)],
        acts=[(0.0, [MILK])],
        barge_in=True,
        replies=["", "우유 장보기에 넣어 뒀어.", "계란은 냉장고에 둬.", "문 쪽은 피해."],
        sentence_seconds=3.0,
        end=20,
    )
    for system, _ in r.prompts[2:]:
        assert MILK.text in system.rsplit("<한일>", 1)[1]
        assert CAN_CHANGE in system
    assert "<한일>" not in r.prompts[0][0] and CAN_CHANGE in r.prompts[0][0]
    # 결과를 말하는 답에는 이번 결과의 규칙만 있다
    assert "<한일>" not in r.prompts[1][0] and CAN_CHANGE not in r.prompts[1][0]
    off = order(monkeypatch, [(1.0, NEWS)], can_act=False)
    assert CAN_CHANGE not in off.prompts[-1][0]


@pytest.mark.parametrize(
    ("again", "cut"),
    [(ORDER, []), ("내 말대로 그냥 넣어줘", [2.0])],
    ids=["queued", "cut in"],
)
def test_same_order_before_hearing_the_result_is_not_sent_twice(
    monkeypatch: pytest.MonkeyPatch, again: str, cut: list[float]
) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, again), (14.0, ORDER)],
        acts=[(0.0, [MILK]), (0.0, [MILK])],
        barge_in=True,
        replies=["우유 장보기에 넣어 뒀어."] * 6,
        sentence_seconds=3.0,
        end=20,
    )
    # 다 듣기 전에 다시 시킨 말에는 한 일을 말해 준다. 들은 뒤에 또 시키면 한 번 더 한다
    assert r.interrupted == cut and [at for at, _ in r.acted] == [1.1, 14.1]
    assert len(r.spoken) == 4 and all("우유" in said for said in r.spoken[1:])


def test_items_said_one_after_another_are_each_sent_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def model(_: str, prompt: str) -> actions.PlanDraft:
        # 합친 말의 앞줄에 있는 우유도 함께 내는 모델
        message = prompt.rsplit("<이번말>\n", 1)[1].split("\n</이번말>")[0]
        titles = [t for t in ("우유", "계란", "딸기우유") if t in message]
        return actions.PlanDraft(
            commands=[actions.CommandDraft(kind="ADD_SHOPPING", title=t) for t in titles]
        )

    def added(title: str) -> ActionResult:
        return result("ADD_SHOPPING", "DONE", f"장보기에 '{title}'를 추가했어요.")

    planned: dict[str, list[str | None]] = {}

    def plan(req: PlanRequest) -> PlanResponse:
        made = actions.plan(req, model)
        planned[req.message] = [c.title for c in made.commands]
        return made

    r = order(
        monkeypatch,
        [(1.0, ORDER), (5.0, "계란도"), (9.0, "딸기우유도")],
        plan=plan,
        acts=[(0.0, [added(t)]) for t in ("우유", "계란", "딸기우유")],
        replies=[f"{t} 장보기에 넣어 뒀어." for t in ("우유", "계란", "딸기우유")] * 3,
        end=14,
    )
    assert planned == {ORDER: ["우유"], "계란도": ["계란"], "딸기우유도": ["딸기우유"]}
    assert kinds(r) == [["ADD_SHOPPING"]] * 3
