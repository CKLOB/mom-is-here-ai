"""확인을 기다리는 중에 고치거나 거절한 말 (#252). 모델이 비우거나 실패해도 앞의 일을 취소한다."""

import time
from typing import Any

import pytest

from app.actions.groups import GROUPS, NO_GROUPS, Groups, with_device
from app.actions.schemas import PlanRequest
from app.actions.service import PlanDraft, by_rule, corrected, draft_type, plan
from app.errors import ProblemError
from evals.action_plan import CORRECTED, NOW, Case, matches, request
from tests.actions.test_groups import values

ALL: Groups = with_device(frozenset(GROUPS))
SMS = "'민수'에게 문자를 보낼까요? 내용: 나 10분 늦어"
CALL = "'민수'에게 전화를 걸까요?"
CART = "'할매집'의 '김치찌개' 1개를 배달 앱 장바구니에 담을까요? 주문과 결제는 하지 않아요."
QUESTION = "'엄마'에게 질문을 보낼까요? 보내면 바로 알림이 가요. 내용: 설탕 넣어?"
ANSWER = "'민지'의 질문 '간은 어떻게 맞춰?'에 답을 보낼까요? 보내면 되돌릴 수 없어요. 내용: 국간장"
POST = "'엄마', '아빠'에게 소식을 올릴까요? 올리면 바로 알림이 가요. 내용: 오늘 김장했어요"
TIP = "'얼룩 빼기' 노하우를 올릴까요? 검토를 거쳐 모든 사용자에게 공개돼요. 내용: 식초를 풀어"
RECIPE = "'된장찌개' 가족 레시피를 올릴까요? 연결된 가족도 볼 수 있어요: 엄마. 내용: 재료 두부"
FIX_TIP = "'얼룩 빼기' 노하우를 고칠까요? 고치면 되돌릴 수 없어요. 바꿀 값: 내용 식초를 풀어"
REACHING = [SMS, CALL, CART, QUESTION, ANSWER, POST, TIP, RECIPE, FIX_TIP]
# 전부터 켜져 있는 일을 묻는 글
OLD = [
    "장보기에서 '우유'를 지울까요?",
    "'치과' 일정을 바꿀까요? 바꿀 값: 시작 16:00",
    "'빨래' 할 일을 12월 25일로 미룰까요?",
]


def req(message: str, pending: str | None = SMS, **rest: Any) -> PlanRequest:
    history = [{"role": r, "content": c} for r, c in rest.pop("history", [])]
    body = {"message": message, "now": NOW, "pending": pending, "history": history}
    return PlanRequest.model_validate(body | rest)


def said(*drafts: dict[str, Any]) -> Any:
    out = draft_type(ALL).model_validate({"commands": list(drafts)})
    return lambda system, prompt: out


def nothing(system: str, prompt: str) -> PlanDraft | None:
    return PlanDraft(commands=[])


def unusable(system: str, prompt: str) -> PlanDraft | None:
    return None


def late(system: str, prompt: str) -> PlanDraft | None:
    raise ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)


def never(system: str, prompt: str) -> PlanDraft | None:
    raise AssertionError("모델을 부르면 안 된다")


def made(request: PlanRequest, llm: Any = nothing, groups: Groups = ALL) -> list[dict[str, Any]]:
    return [values(c) for c in plan(request, llm, groups=groups).commands]


def kinds(request: PlanRequest, llm: Any = nothing, groups: Groups = ALL) -> list[str]:
    return [c["kind"] for c in made(request, llm, groups)]


# --- 모델이 무엇을 내든 앞의 일을 취소한다 ---


@pytest.mark.parametrize("llm", [nothing, unusable, late])
@pytest.mark.parametrize("pending", REACHING)
@pytest.mark.parametrize(
    "message", ["아니 그게 아니고", "아니 다른 걸로", "아니 배고파", "보내지 말고 있어 봐"]
)
def test_correction_always_cancels_what_is_waiting(message: str, pending: str, llm: Any) -> None:
    assert kinds(req(message, pending), llm)[0] == "CANCEL"
    # 폰의 일과 묶음을 끈 앱에서 답해도 기다리는 일은 남에게 닿는다
    assert kinds(req(message, pending), llm, NO_GROUPS) == ["CANCEL"]


@pytest.mark.parametrize(
    ("message", "pending"),
    [
        ("민지한테 보내 줘", SMS),
        ("다시 써서 보내 줘", SMS),
        ("10분 말고 20분", SMS),
        ("20분으로 바꿔 줘", SMS),
        ("응 근데 20분 늦는다고 써 줘", SMS),
        ("민지한테 걸어 줘", CALL),
        ("두 개 담아 줘", CART),
        ("소금 넣냐고 물어봐 줘", QUESTION),
        ("제목은 셔츠 얼룩으로 해서 올려 줘", TIP),
        ("No, say I'll be twenty minutes late", SMS),
        ("Make it twenty minutes", SMS),
        ("いや、20分遅れるって送って", SMS),
        ("20分に変えて", SMS),
    ],
)
def test_same_work_said_differently_is_a_correction(message: str, pending: str) -> None:
    for llm in (nothing, unusable, late, said({"kind": "CONFIRM"})):
        got = kinds(req(message, pending), llm)
        assert got[0] == "CANCEL" and "CONFIRM" not in got


@pytest.mark.parametrize("pending", REACHING)
@pytest.mark.parametrize(
    "message",
    [
        "아니 보내지 마",
        "보내지 마",
        "안 보낼래",
        "됐어 하지 마",
        "응 아니 안 할래",
        "그거 취소해 줘",
    ]
    + ["안 보내도 돼", "보내지 말아 줘", "No, don't send it", "送らないで"],
)
def test_refusal_is_a_cancel_without_the_model(message: str, pending: str) -> None:
    assert made(req(message, pending), never) == [{"kind": "CANCEL"}]


@pytest.mark.parametrize(
    ("message", "pending"),
    [
        *((m, SMS) for m in ("그냥 안 보내는 게 낫겠다", "보내지 말까", "보내지 않을래")),
        *((m, SMS) for m in ("내가 직접 보낼게", "나중에 보낼게", "문자 말고 전화해 줘")),
        *((m, SMS) for m in ("미안하다고도 해 줘", "미안하다고 덧붙여 줘", "wait no, 20 minutes")),
        *((m, SMS) for m in ("오늘 늦는다고 엄마한테 전해 줘", "보내는 거 취소해 줘")),
        ("배달 말고 해 먹을래", CART),
    ],
)
def test_softer_refusal_or_addition_is_not_missed(message: str, pending: str) -> None:
    assert kinds(req(message, pending))[0] == "CANCEL"


@pytest.mark.parametrize(
    ("message", "pending"),
    [("아니 문자로 보내 줘", CALL), ("문자 말고 전화해 줘", SMS), ("배달 말고 해 먹을래", CART)],
)
def test_another_way_does_not_ask_the_old_work_again(message: str, pending: str) -> None:
    assert made(req(message, pending)) == [{"kind": "CANCEL"}]


# --- 분명한 확인은 그대로다 ---


@pytest.mark.parametrize("message", ["응 딱 좋아 보내 줘", "응 고마워 보내 줘", "완벽해 보내 줘"])
def test_praise_does_not_make_a_yes_unclear(message: str) -> None:
    assert made(req(message), never) == [{"kind": "CONFIRM"}]


@pytest.mark.parametrize(("message", "pending"), [("보내라", SMS), ("응 시켜 줘", CART)])
def test_same_order_with_nothing_new_is_not_a_correction(message: str, pending: str) -> None:
    assert made(req(message, pending)) == []


@pytest.mark.parametrize(
    ("message", "pending"),
    [
        *((m, SMS) for m in ("응", "응 보내 줘", "응 그렇게 보내 줘", "그대로 보내 줘")),
        *((m, SMS) for m in ("응 빨리 보내 줘", "응 문자 보내 줘", "응 민수한테 보내 줘")),
        *((m, SMS) for m in ("응 엄마 보내 줘", "어 그래 보내 줘", "Yes, send it", "うん、送って")),
        *((m, CALL) for m in ("응 걸어 줘", "응 지금 전화해 줘", "민수한테 전화해 줘")),
        *((m, CART) for m in ("응 담아 줘", "응 그대로 담아 줘", "응 장바구니에 담아 줘")),
        *((m, QUESTION) for m in ("응 물어봐 줘", "응 엄마한테 보내 줘")),
        *((m, TIP) for m in ("응 올려 줘", "응 노하우 올려 줘", "이대로 올려 줘")),
    ],
)
def test_clear_yes_stays_a_yes(message: str, pending: str) -> None:
    assert made(req(message, pending), never) == [{"kind": "CONFIRM"}]


@pytest.mark.parametrize(
    "message",
    ["지금", "민수한테", "문자", "응 이따가 보내 줘", "응 보내지 마", "응 민지한테 보내 줘"]
    + ["엄마 보내 줘", "전화 해 줘", "아니야 보내 줘", "응 한 번 더 보내 줘", "보낼까 말까"],
)
def test_unclear_answer_never_sends(message: str) -> None:
    for llm in (nothing, said({"kind": "CONFIRM"})):
        assert "CONFIRM" not in kinds(req(message), llm)


def test_yes_with_another_order_still_sends() -> None:
    message = "응 그리고 장보기에 우유 넣어 줘"
    draft = {"kind": "ADD_SHOPPING", "title": "우유"}
    assert kinds(req(message), said(draft)) == ["CONFIRM", "ADD_SHOPPING"]


# --- 관계없는 말은 지금 규칙을 따른다 ---


@pytest.mark.parametrize("pending", REACHING)
@pytest.mark.parametrize(
    "message",
    ["오늘 날씨 어때", "나 오늘 너무 힘들었어", "음 잠깐만 생각 좀 해 보고", "글쎄"]
    + ["what does it say?", "내일 치과 취소해 줘", "왜 안 보내?", "내가 저녁 할게"]
    + ["재밌는 얘기 해 줘", "엄마가 문자 보내 달래", "문자 보내 줘서 고마워", "아니면 내일 갈까?"],
)
def test_other_talk_leaves_what_is_waiting(message: str, pending: str) -> None:
    assert made(req(message, pending)) == []
    with pytest.raises(ProblemError):
        made(req(message, pending), late)


def test_new_order_is_left_as_it_is() -> None:
    """server가 새 명령을 받으면 앞의 확인을 스스로 닫는다."""
    draft = {"kind": "ADD_SHOPPING", "title": "우유"}
    assert kinds(req("장보기에 우유 넣어 줘"), said(draft)) == ["ADD_SHOPPING"]


# --- 고친 내용 ---


@pytest.mark.parametrize(
    ("message", "body"),
    [
        ("아니 20분 늦는다고 보내 줘", "20분 늦는다"),
        ("20분 늦는다고 보내 줘", "20분 늦는다"),
        ("아니, 20분 늦는다고.", "20분 늦는다"),
        ("아니야 먼저 먹고 있자고 해 줘", "먼저 먹고 있자"),
        ("응 근데 20분 늦는다고 보내 줘", None),
        ("아니 밥 먹었냐고 전해 줘", "밥 먹었냐"),
        ("아니 지금 가고 있어라고 보내 줘", "지금 가고 있어"),
        # 무엇이 내용인지 분명하지 않다
        ("아니 10분 말고 20분 늦는다고 보내 줘", None),
        ("아니 민지한테 20분 늦는다고 보내 줘", None),
        ("아니 엄마 20분 늦는다고 보내 줘", None),
        ("7시에 깨워 주고 20분 늦는다고 보내 줘", None),
        ("아니 내일 학교라고 보내 줘", None),
        ("아니 늦는다고 했잖아. 20분 늦는다고 보내 줘", None),
        ("엄마가 20분 늦는다고 보내라고 했어", None),
        ("아니 이거라고 보내 줘", None),
    ],
)
def test_clear_new_text_is_asked_again_without_the_model(message: str, body: str | None) -> None:
    decided = by_rule(req(message), ALL)
    if body is None:
        assert decided is None
        return
    device = {"name": "민수", "body": body}
    want = [{"kind": "CANCEL"}, {"kind": "SEND_SMS", "device": device}]
    assert [values(c) for c in decided or []] == want


@pytest.mark.parametrize(
    "pending",
    [
        f"Not done yet. {SMS} Should I go ahead?",
        f"{SMS}. 이대로 할까?",
        f"장보기에서 '우유'를 지울까요? {SMS}",
    ],
)
def test_receiver_is_read_from_the_question_in_every_form(pending: str) -> None:
    [_, sms] = made(req("아니 20분 늦는다고 보내 줘", pending), never)
    assert sms["device"] == {"name": "민수", "body": "20분 늦는다"}


@pytest.mark.parametrize("pending", [f"{SMS} {SMS.replace('민수', '민지')}", SMS + SMS])
def test_receiver_is_not_guessed_when_two_are_waiting(pending: str) -> None:
    assert made(req("아니 20분 늦는다고 보내 줘", pending)) == [{"kind": "CANCEL"}]


def test_danger_comes_first() -> None:
    assert made(req("아니 나 죽고 싶다고 보내 줘"), never) == []
    assert corrected(req("아니 나 죽고 싶다고 보내 줘"), ALL) == []


def test_receiver_the_model_left_out_is_filled_from_the_question() -> None:
    draft = {"kind": "SEND_SMS", "said": [{"slot": "body", "text": "20분 늦는다"}]}
    got = made(req("아니 10분 말고 20분 늦는다고 보내 줘"), said(draft))
    assert got[-1] == {"kind": "SEND_SMS", "device": {"name": "민수", "body": "20분 늦는다"}}
    # 받는 사람을 바꿨으면 채우지 않는다. server가 누구인지 묻는다
    got = made(req("아니 걔한테 20분 늦는다고 보내 줘"), said(draft))
    assert got[-1] == {"kind": "SEND_SMS", "device": {"body": "20분 늦는다"}}


@pytest.mark.parametrize(
    ("message", "pending", "again"),
    [
        ("아니 다른 말로 보내 줘", SMS, {"kind": "SEND_SMS", "device": {"name": "민수"}}),
        ("아니 민지한테 보내 줘", SMS, {"kind": "SEND_SMS"}),
        ("아니 민수한테 다르게 보내 줘", SMS, {"kind": "SEND_SMS", "device": {"name": "민수"}}),
        ("아니 민수 말고 다르게 보내 줘", SMS, {"kind": "SEND_SMS"}),
        ("아니 다른 사람한테 걸어 줘", CALL, {"kind": "CALL_CONTACT"}),
        ("아니 두 개 담아 줘", CART, {"kind": "FILL_DELIVERY_CART", "device": {"store": "할매집"}}),
        ("아니 다른 거 물어봐 줘", QUESTION, {"kind": "ASK_PARENT", "person": "엄마"}),
        (
            "아니 다르게 답장해 줘",
            ANSWER,
            {"kind": "ANSWER_PARENT", "title": "간은 어떻게 맞춰?"},
        ),
        ("아니 다르게 올려 줘", POST, {"kind": "ADD_POST"}),
        ("아니 내용은 다르게 올려 줘", TIP, {"kind": "ADD_TIP", "title": "얼룩 빼기"}),
        ("아니 다르게 올려 줘", RECIPE, {"kind": "ADD_FAMILY_RECIPE", "title": "된장찌개"}),
        ("아니 다르게 고쳐 줘", FIX_TIP, {"kind": "UPDATE_TIP", "title": "얼룩 빼기"}),
    ],
)
def test_unknown_new_text_makes_the_server_ask(
    message: str, pending: str, again: dict[str, Any]
) -> None:
    for llm in (nothing, late, said({"kind": "CANCEL"})):
        assert made(req(message, pending), llm) == [{"kind": "CANCEL"}, again]


# --- 무엇을 보낼지 되물은 뒤 ---

ASKED = [
    ("user", "민수한테 나 10분 늦는다고 문자 보내 줘"),
    ("assistant", SMS),
    ("user", "아니 다른 말로 보내 줘"),
    (
        "assistant",
        "'민수'에게 문자를 보내지 않기로 했어요. 말하는 대로 적을게. 뭐라고 보낼까?",
    ),
]


@pytest.mark.parametrize(
    ("message", "body"),
    [("20분 늦는다고", "20분 늦는다"), ("20분 늦는다고 보내 줘", "20분 늦는다")],
)
def test_answer_after_a_correction_goes_to_the_same_person(message: str, body: str) -> None:
    [sms] = made(req(message, None, history=ASKED), never)
    assert sms == {"kind": "SEND_SMS", "device": {"name": "민수", "body": body}}


def test_free_answer_after_a_correction_is_the_text() -> None:
    old = {"kind": "SEND_SMS", "said": [{"slot": "body", "text": "나 10분 늦는다"}]}
    for draft in (old, {"kind": "SEND_SMS"}, {"kind": "ASK_PARENT"}):
        [sms] = made(req("지금 막 출발했어", None, history=ASKED), said(draft))
        device = {"name": "민수", "body": "지금 막 출발했어"}
        assert sms == {"kind": "SEND_SMS", "device": device}
    assert made(req("됐어", None, history=ASKED), never) == []


# --- 전부터 있던 일은 그대로다 ---


@pytest.mark.parametrize("pending", OLD)
@pytest.mark.parametrize("groups", [NO_GROUPS, ALL])
@pytest.mark.parametrize(
    "message",
    ["아니 그게 아니고", "보내지 마", "그대로 지워 줘", "다시 보내 줘", "아니 4시로 바꿔 줘"],
)
def test_older_work_is_not_changed(message: str, groups: Groups, pending: str) -> None:
    assert by_rule(req(message, pending), groups) is None
    assert made(req(message, pending), nothing, groups) == []
    with pytest.raises(ProblemError):
        made(req(message, pending), late, groups)


# --- 문항 ---


@pytest.mark.parametrize("case", CORRECTED, ids=lambda c: c.message)
def test_eval_cases_hold_when_the_model_says_nothing(case: Case) -> None:
    got = plan(request(case), nothing, groups=ALL).commands
    assert matches(got, case.expected) or (case.either and matches(got, case.either))


def test_long_message_is_not_slow() -> None:
    started = time.perf_counter()
    for text in ("아니 " * 600, "늦는다고 " * 400, "응 " * 900, "보내 " * 600, "안 " * 900):
        kinds(req(text[:2000]))
    assert time.perf_counter() - started < 1
