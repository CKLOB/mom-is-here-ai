"""폰이 실행하는 일 (#238). 앱이 알리지 않으면 전과 같고, 시키지 않은 일은 만들지 않는다."""

import time
from typing import Any

import pytest
from pydantic import SecretStr

from app import llm
from app.actions import service
from app.actions.device import asks_device, device_kind
from app.actions.groups import NO_GROUPS, Groups, asks_shared, can_change_rule, kinds_of
from app.actions.judge import IS_ORDER, question
from app.actions.results import ActionResult, agrees, direct_answer, missing, results_prompt
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import PlanDraft, by_rule, make_plan, system_prompt
from app.config import Settings
from app.language import Language
from app.life import CAN_CHANGE
from evals.action_plan import (
    AFTER,
    BLIND,
    DEVICE,
    FRESH_ORDERS,
    FRESH_OTHERS,
    MORE,
    NOW,
    ORDERS,
    OTHERS,
    Case,
    matches,
    request,
)
from evals.action_plan import CASES as CASES_OLD
from tests.actions.test_groups import run as run_groups
from tests.actions.test_groups import values

ON: Groups = frozenset({"device"})
WITH_PARENT: Groups = frozenset({"device", "parent"})
CASES = [c for cases in DEVICE.values() for c in cases]
SMS_ASK = "'민수'에게 문자를 보낼까요? 내용: 나 10분 늦어"


def run(message: str, *drafts: dict[str, Any], groups: Any = ON, **rest: Any) -> list[Any]:
    return [values(c) for c in run_groups(message, *drafts, groups=groups, **rest)]


# --- 앱이 할 수 있는 일을 알리지 않으면 전과 같다 ---


def ask_model(monkeypatch: pytest.MonkeyPatch, **patch: Any) -> dict[str, Any]:
    """make_plan이 모델에 보낸 것."""
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> PlanDraft:
        seen.update(kwargs)
        return PlanDraft(commands=[])

    monkeypatch.setattr(llm, "complete_json", fake)
    body = {"message": "7시에 깨워 줘", "now": NOW} | patch
    make_plan(
        Settings(_env_file=None, service_token=SecretStr("test")), PlanRequest.model_validate(body)
    )
    return seen


def test_nothing_changes_without_device_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = ask_model(monkeypatch)
    assert seen["system"] == system_prompt(NO_GROUPS) and seen["output"] is PlanDraft
    assert not any(kind in seen["system"] for kind in kinds_of(ON))
    dumped = ActionCommand(kind="ADD_TASK", title="빨래").model_dump(by_alias=True)
    assert "device" not in dumped
    assert question(NO_GROUPS) is IS_ORDER and can_change_rule(NO_GROUPS) == CAN_CHANGE


@pytest.mark.parametrize("names", [[], ["ALARM"], ["SMS", "모르는 일"]])
def test_every_phone_command_is_known_even_when_it_is_off(
    monkeypatch: pytest.MonkeyPatch, names: list[str]
) -> None:
    """꺼진 일도 server에 보내 설정에서 켜 달라는 안내를 받는다."""
    seen = ask_model(monkeypatch, deviceCapabilities=names)
    assert all(kind in seen["system"] for kind in kinds_of(ON))
    assert "deviceCapabilities" not in seen["prompt"] and "모르는 일" not in seen["prompt"]


def test_device_is_not_a_setting() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, service_token=SecretStr("t"), action_groups="device")


# --- 시킨 말만 명령이 된다 ---


@pytest.mark.parametrize("case", [c for c in CASES if c.expected], ids=lambda c: c.message)
def test_rules_send_every_phone_order_to_the_model(case: Case) -> None:
    decided = by_rule(request(case), ON)
    assert decided is None or matches(decided, case.expected)


@pytest.mark.parametrize("case", [c for c in CASES if not c.expected], ids=lambda c: c.message)
def test_story_or_question_never_becomes_a_phone_command(case: Case) -> None:
    for kind in kinds_of(WITH_PARENT):
        draft = {"kind": kind, "title": case.message[:20], "app": ("", "VIDEO")}
        got = run(case.message, draft, groups=WITH_PARENT, pending=case.pending)
        assert got == [], kind


def test_words_for_the_app_are_not_orders_for_the_phone() -> None:
    """전부터 있던 문항과 다른 묶음의 문항. 폰의 일을 켜도 엉뚱하게 폰을 부르지 않는다."""
    cases = [c for cases in (CASES_OLD, BLIND, AFTER, *MORE.values()) for c in cases]
    messages = [*(c.message for c in cases), *ORDERS, *OTHERS, *FRESH_ORDERS, *FRESH_OTHERS]
    assert {m: device_kind(m) for m in messages if device_kind(m)} == {}


@pytest.mark.parametrize(
    "message",
    [
        "119에 전화해 줘",
        "나한테 전화해 줘",
        "7시에 전화해 줘",
        "엄마한테 카톡 보내 줘",
        "엄마가 아빠한테 문자 보내라고 했어",
        "민수한테 전화해 달라고 전해 줘",
        "빨래 안 깨워 줘도 돼",
        "알람 소리 키워 줘",
        "내일 엄마한테 전화하라고 알려 줘",
        "유튜브 링크 저장해 줘",
        "택시비 고정 지출에 넣어 줘",
        "너 알람도 맞춰 줄 수 있어?",
        "Call me later",
        "what does it cost to call a taxi",
    ],
)
def test_other_requests_are_not_phone_commands(message: str) -> None:
    for kind in kinds_of(ON):
        assert run(message, {"kind": kind, "person": "엄마", "app": ("", "VIDEO")}) == [], kind


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        (
            "민수한테 나 10분 늦는다고 문자 보내 줘",
            {"kind": "SEND_SMS", "person": "민수", "body": "나 10분 늦는다"},
            {"device": {"name": "민수", "body": "나 10분 늦는다"}},
        ),
        (
            "엄마한테 전화해 달라고 문자 보내 줘",
            {"kind": "SEND_SMS", "person": "엄마", "body": "전화해 줘"},
            {"device": {"name": "엄마", "body": "전화해 줘"}},
        ),
        (
            "우리 엄마한테 전화 좀 걸어 줘",
            {"kind": "CALL_CONTACT", "person": "엄마"},
            {"device": {"name": "엄마"}},
        ),
        (
            "강남역까지 가는 길 찾아 줘",
            {"kind": "OPEN_APP", "app": ("길", "MAP_ROUTE"), "place": "강남역"},
            {"device": {"app": "MAP_ROUTE", "destination": "강남역"}},
        ),
        (
            # 모델이 고른 앱이 말과 다르면 말을 따른다
            "택시 불러 줘",
            {"kind": "OPEN_APP", "app": ("택시", "MAP_SEARCH"), "query": "택시"},
            {"device": {"app": "TAXI"}},
        ),
        (
            "내일 오전 9시 서울에서 부산 가는 KTX 두 명 예매해 줘",
            {
                "kind": "OPEN_APP",
                "app": ("KTX", "TRAIN"),
                "date": "내일",
                "time": "오전 9시",
                "from": "서울",
                "to": "부산",
                "people": "두 명",
            },
            {
                "device": {
                    "app": "TRAIN",
                    "train": {
                        "from": "서울",
                        "to": "부산",
                        "date": "2026-12-24",
                        "time": "09:00",
                        "people": 2,
                    },
                }
            },
        ),
        (
            "할매집에서 김치찌개 두 개 안 맵게 배달 시켜 줘",
            {
                "kind": "FILL_DELIVERY_CART",
                "store": "할매집",
                "menu": ("김치찌개", "두 개"),
                "option": "안 맵게",
            },
            {
                "device": {
                    "store": "할매집",
                    "items": [{"name": "김치찌개", "quantity": 2, "options": ["안 맵게"]}],
                }
            },
        ),
    ],
)
def test_phone_order_becomes_a_command(
    message: str, draft: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert run(message, draft) == [{"kind": draft["kind"]} | expected]


@pytest.mark.parametrize(
    ("message", "draft", "device"),
    [
        # 하지 않은 말은 문자로 보내지 않고, server가 다시 묻게 비운다
        (
            "민수한테 늦는다고 문자 보내 줘",
            {"kind": "SEND_SMS", "person": "민수", "body": "미안해 차가 막혀서 늦어"},
            {"name": "민수"},
        ),
        (
            "민수한테 늦는다고 문자 보내 줘",
            {"kind": "SEND_SMS", "person": "김민수", "body": "늦는다"},
            {"body": "늦는다"},
        ),
        (
            "010-1234-5678로 늦는다고 문자 보내 줘",
            {"kind": "SEND_SMS", "person": "010-1234-5678", "body": "늦는다"},
            {"body": "늦는다"},
        ),
        ("걔한테 전화 걸어 줘", {"kind": "CALL_CONTACT", "person": "걔"}, None),
        (
            "치킨 시켜 줘",
            {"kind": "FILL_DELIVERY_CART", "store": "교촌치킨", "menu": ("치킨", "두 마리")},
            {"items": [{"name": "치킨"}]},
        ),
        (
            "집 가는 길 찾아 줘",
            {"kind": "OPEN_APP", "app": ("", "MAP_ROUTE"), "place": "강남구 역삼동"},
            {"app": "MAP_ROUTE"},
        ),
    ],
)
def test_words_the_user_did_not_say_are_dropped(
    message: str, draft: dict[str, Any], device: dict[str, Any] | None
) -> None:
    [command] = run(message, draft)
    assert command.get("device") == device


def test_name_only_the_ai_said_is_not_used() -> None:
    history = [("user", "누구한테 연락하지"), ("assistant", "지훈이는 어때?")]
    [command] = run(
        "그 친구한테 전화 걸어 줘", {"kind": "CALL_CONTACT", "person": "지훈"}, history=history
    )
    assert "device" not in command


# --- 비슷한 일과 섞지 않는다 ---


@pytest.mark.parametrize(
    ("message", "draft", "kind"),
    [
        ("엄마한테 저녁 뭐 먹는지 물어봐 줘", {"kind": "SEND_SMS", "person": "엄마"}, "ASK_PARENT"),
        ("엄마한테 잘 도착했다고 전해 줘", {"kind": "SEND_SMS", "person": "엄마"}, "ASK_PARENT"),
        ("엄마한테 늦는다고 문자 보내 줘", {"kind": "ASK_PARENT", "person": "엄마"}, "SEND_SMS"),
        ("7시에 치과 넣어 줘", {"kind": "SET_ALARM", "title": "치과", "time": "7시"}, None),
        ("7시에 깨워 줘", {"kind": "ADD_TASK", "title": "깨우기", "time": "7시"}, "SET_ALARM"),
        (
            "7시 알람 취소해 줘",
            {"kind": "DELETE_EVENT", "title": "", "time": "7시"},
            "CANCEL_ALARM",
        ),
        ("일곱 시에 약 먹으라고 알려 줘", {"kind": "SET_ALARM", "time": "일곱 시"}, None),
        ("장바구니에 우유 담아 줘", {"kind": "FILL_DELIVERY_CART", "menu": "우유"}, None),
        ("쿠팡에서 휴지 주문해 줘", {"kind": "FILL_DELIVERY_CART", "menu": "휴지"}, None),
    ],
)
def test_similar_work_is_not_mixed_up(
    message: str, draft: dict[str, Any], kind: str | None
) -> None:
    assert [c["kind"] for c in run(message, draft, groups=WITH_PARENT)] == ([kind] if kind else [])


def test_asking_a_parent_is_not_turned_into_a_text_when_it_is_off() -> None:
    assert run("엄마한테 물어봐 줘", {"kind": "SEND_SMS", "person": "엄마"}) == []


def test_other_work_said_together_is_kept() -> None:
    drafts = (
        {"kind": "ADD_EVENT", "title": "치과", "date": "내일", "time": "3시"},
        {"kind": "SET_ALARM", "date": "내일", "time": "오전 8시"},
        {"kind": "ADD_SHOPPING", "title": "우유"},
    )
    message = "내일 3시에 치과 넣고 내일 오전 8시에 깨워 주고 장보기에 우유 추가해 줘"
    assert [c["kind"] for c in run(message, *drafts)] == ["ADD_EVENT", "SET_ALARM", "ADD_SHOPPING"]


# --- 알람 시각 ---


@pytest.mark.parametrize(
    ("message", "date", "said", "expected"),
    [
        ("7시에 깨워 줘", "", "7시", ("", "07:00", True)),
        ("3시에 깨워 줘", "", "3시", ("", "03:00", True)),
        ("12시에 깨워 줘", "", "12시", ("", "00:00", True)),
        ("내일 7시 반에 깨워 줘", "내일", "7시 반", ("2026-12-24", "07:30", True)),
        # 오늘 오전 7시는 지났다
        ("오늘 7시에 깨워 줘", "오늘", "7시", ("2026-12-23", "19:00", False)),
        ("아침 7시에 깨워 줘", "", "7시", ("", "07:00", False)),
        ("저녁 7시에 깨워 줘", "", "저녁 7시", ("", "19:00", False)),
        ("새벽 두 시에 깨워 줘", "", "새벽 두 시", ("", "02:00", False)),
        ("19시에 깨워 줘", "", "19시", ("", "19:00", False)),
        ("정오에 깨워 줘", "", "정오", ("", "12:00", False)),
        ("밤 12시에 깨워 줘", "", "밤 12시", ("", "00:00", False)),
        ("내일 밤 12시에 깨워 줘", "내일", "밤 12시", ("2026-12-25", "00:00", False)),
        ("30분 뒤에 깨워 줘", "", "30분 뒤", ("2026-12-23", "10:30", False)),
        ("30분 뒤에 깨워 줘", "", "", ("2026-12-23", "10:30", False)),
        ("깨워 줘", "", "", ("", "", False)),
        # 모델이 지어낸 시각은 쓰지 않는다
        ("깨워 줘", "", "7시", ("", "", False)),
    ],
)
def test_alarm_time_is_never_guessed(
    message: str, date: str, said: str, expected: tuple[str, str, bool]
) -> None:
    slots = {k: v for k, v in (("date", date), ("time", said)) if v}
    [command] = run(message, {"kind": "SET_ALARM", "title": "알람", **slots})
    on, at, unclear = expected
    assert (command.get("date", ""), command.get("time", "")) == (on, at)
    assert command.get("device") == ({"amPmUnclear": True} if unclear else None)
    assert "title" not in command


def test_repeating_alarm_is_sent_as_repeating() -> None:
    """한 번만 울리는 알람으로 조용히 바꾸지 않는다. server가 아직 못 한다고 답한다."""
    for message, said in (
        ("매일 7시에 깨워 줘", {}),
        ("평일마다 7시에 깨워 줘", {"repeat": "평일마다"}),
    ):
        [command] = run(message, {"kind": "SET_ALARM", "time": "7시", **said})
        assert command["repeatDays"]


# --- 묻고 답하기 ---


def test_text_said_again_replaces_the_one_waiting() -> None:
    """server는 기다리는 일을 모두 확인하므로, 먼저 물은 문자를 취소하지 않으면 둘 다 나간다."""
    history = [("user", "민수한테 나 10분 늦는다고 문자 보내 줘"), ("assistant", SMS_ASK)]
    draft = {"kind": "SEND_SMS", "person": "민수", "body": "20분 늦는다"}
    got = run("아니 20분 늦는다고 보내 줘", draft, pending=SMS_ASK, history=history)
    assert [c["kind"] for c in got] == ["CANCEL", "SEND_SMS"]
    assert got[1]["device"] == {"name": "민수", "body": "20분 늦는다"}
    # 확인과 함께 시키면 물은 것은 보낸다
    got = run(
        "응 그리고 민수한테 20분 늦는다고 문자 보내 줘", draft, pending=SMS_ASK, history=history
    )
    assert [c["kind"] for c in got] == ["CONFIRM", "SEND_SMS"]


@pytest.mark.parametrize(
    ("pending", "words"),
    [
        (SMS_ASK, ["응", "보내 줘"]),
        ("'민수'에게 전화를 걸까요?", ["응", "걸어 줘", "전화해 줘"]),
        (
            "'할매집'의 '김치찌개' 1개를 배달 앱 장바구니에 담을까요? 주문과 결제는 하지 않아요.",
            ["응", "담아 줘"],
        ),
        ("모든 알람을 지울까요?", ["응", "지워 줘"]),
    ],
)
def test_phone_work_is_confirmed_only_by_a_plain_yes(pending: str, words: list[str]) -> None:
    for word in words:
        assert [c["kind"] for c in run(word, pending=pending)] == ["CONFIRM"], word
    assert run("응 근데 이따가", {"kind": "CONFIRM"}, pending=pending) == []


@pytest.mark.parametrize("pending", [SMS_ASK, "'민수'에게 전화를 걸까요?"])
def test_question_that_reaches_someone_is_shared(pending: str) -> None:
    assert asks_shared(pending)


def told(kind: str, status: str, text: str, **rest: Any) -> ActionResult:
    return ActionResult(kind=kind, status=status, text=text, **rest)


NO_HALF = told(
    "SET_ALARM",
    "AMBIGUOUS",
    "7시가 오전인지 오후인지 알려 주세요.",
    candidates=["오전 7시", "오후 7시"],
)


@pytest.mark.parametrize(
    ("result", "order", "answer", "draft", "expected"),
    [
        (
            NO_HALF,
            "7시에 깨워 줘",
            "오전",
            {"kind": "SET_ALARM", "time": "7시"},
            {"kind": "SET_ALARM", "time": "07:00"},
        ),
        (
            NO_HALF,
            "내일 7시에 깨워 줘",
            "저녁 7시로 해 줘",
            {"kind": "SET_ALARM", "date": "내일", "time": "7시"},
            {"kind": "SET_ALARM", "date": "2026-12-24", "time": "19:00"},
        ),
        (
            told("SET_ALARM", "INVALID", "알람 시각을 알려 주세요."),
            "알람 맞춰 줘",
            "아침 7시",
            {"kind": "SET_ALARM", "time": "아침 7시"},
            {"kind": "SET_ALARM", "time": "07:00"},
        ),
        (
            told("SEND_SMS", "INVALID", "누구인지 이름을 알려 주세요."),
            "늦는다고 문자 보내 줘",
            "엄마",
            {"kind": "SEND_SMS", "person": "엄마", "body": "늦는다"},
            {"kind": "SEND_SMS", "device": {"name": "엄마", "body": "늦는다"}},
        ),
        (
            # 답한 말이 곧 문자다. 모델이 고쳐 쓴 글은 쓰지 않는다
            told("SEND_SMS", "INVALID", "보낼 내용을 알려 주세요."),
            "민수한테 문자 보내 줘",
            "지금 출발해",
            {"kind": "SEND_SMS", "person": "민수", "body": "지금 막 출발했으니 기다려"},
            {"kind": "SEND_SMS", "device": {"name": "민수", "body": "지금 출발해"}},
        ),
        (
            told("OPEN_APP", "INVALID", "어디로 가는지 알려 주세요."),
            "길 찾아 줘",
            "강남역",
            {"kind": "OPEN_APP", "app": ("", "MAP_ROUTE"), "place": "강남역"},
            {"kind": "OPEN_APP", "device": {"app": "MAP_ROUTE", "destination": "강남역"}},
        ),
        (
            told("OPEN_APP", "INVALID", "무엇을 찾을지 알려 주세요."),
            "유튜브 틀어 줘",
            "김치찌개",
            {"kind": "OPEN_APP", "app": ("", "VIDEO"), "query": "김치찌개"},
            {"kind": "OPEN_APP", "device": {"app": "VIDEO", "query": "김치찌개"}},
        ),
        (
            told("FILL_DELIVERY_CART", "INVALID", "어느 가게인지 알려 주세요."),
            "치킨 시켜 줘",
            "교촌치킨",
            {"kind": "FILL_DELIVERY_CART", "store": "교촌치킨", "menu": "치킨"},
            {
                "kind": "FILL_DELIVERY_CART",
                "device": {"store": "교촌치킨", "items": [{"name": "치킨"}]},
            },
        ),
        (
            told("FILL_DELIVERY_CART", "INVALID", "담을 메뉴를 알려 주세요."),
            "할매집에서 배달 시켜 줘",
            "김치찌개",
            {"kind": "FILL_DELIVERY_CART", "store": "할매집", "menu": "김치찌개"},
            {
                "kind": "FILL_DELIVERY_CART",
                "device": {"store": "할매집", "items": [{"name": "김치찌개"}]},
            },
        ),
    ],
)
def test_one_missing_thing_is_asked_and_its_answer_completes_the_order(
    result: ActionResult, order: str, answer: str, draft: dict[str, Any], expected: dict[str, Any]
) -> None:
    asked = direct_answer([result], "ko")
    assert missing(result) and asked and asked.endswith("?")
    assert run(answer, draft, history=[("user", order), ("assistant", asked)]) == [expected]
    # 딴 이야기는 답이 아니다
    if missing(result) not in ("letter",):
        assert run("오늘 너무 힘들었어", history=[("user", order), ("assistant", asked)]) == []


# --- 결과 ---

WAITING = told(
    "SET_ALARM",
    "WAITING_DEVICE",
    "12월 24일 07:00 알람을 폰에 맞출게요.",
    device={"kind": "SET_ALARM"},
)


@pytest.mark.parametrize(
    "result",
    [
        WAITING,
        told(
            "CONFIRM", "WAITING_DEVICE", "'민수'에게 문자를 폰에서 보낼게요. 아직 보내지 않았어요."
        ),
        told("UNDO", "WAITING_DEVICE", "12월 24일 07:00 알람을 폰에서 지울게요."),
        told(
            "SEND_SMS", "NOT_ALLOWED", "앱 설정에서 꺼져 있어서 하지 않았어요. 설정에서 켜 주세요."
        ),
        told(
            "SEND_SMS",
            "FAILED",
            "'민수'에게 문자를 보냈는지 확인하지 못했어요. 폰에서 확인해 주세요.",
        ),
        told("SET_ALARM", "INVALID", "이미 지난 시각이라 알람을 맞추지 않았어요."),
        told("SET_ALARM", "DONE", "12월 24일 07:00 알람을 맞췄어요."),
        told("OPEN_APP", "NOT_FOUND", "연락처에서 찾지 못했어요."),
    ],
    ids=lambda r: f"{r.kind}-{r.status}",
)
def test_phone_result_is_told_in_the_servers_words(result: ActionResult) -> None:
    assert direct_answer([result], "ko") == result.text


def test_waiting_work_is_not_told_as_done() -> None:
    rule, data = results_prompt([WAITING])
    assert "[폰에 맡김" in data and "폰에 맡김" in rule
    today = PlanRequest(message="x", now=NOW).now.date()
    assert not agrees("7시 알람 추가했어.", [WAITING], today)
    # 폰이 하는 일이 없으면 규칙도 전과 같다
    milk = told("ADD_SHOPPING", "DONE", "'우유'를 추가했어요.")
    assert "폰에 맡김" not in results_prompt([milk])[0]


@pytest.mark.parametrize("language", ["en", "ja"])
def test_other_languages_never_claim_the_phone_did_it(language: Language) -> None:
    waiting = direct_answer([WAITING], language) or ""
    done = direct_answer([told("SET_ALARM", "DONE", "12월 24일 07:00 알람을 맞췄어요.")], language)
    unknown = direct_answer(
        [told("SEND_SMS", "FAILED", "'민수'에게 문자를 보냈는지 확인하지 못했어요.")], language
    )
    off = direct_answer([told("SEND_SMS", "NOT_ALLOWED", "앱 설정에서 꺼져 있어요.")], language)
    assert "07:00" in waiting and waiting != done
    assert ("not done yet" if language == "en" else "まだ") in waiting
    assert ("check your phone" if language == "en" else "スマホで確認") in (unknown or "")
    assert ("settings" if language == "en" else "設定") in (off or "")
    ask = direct_answer([told("SEND_SMS", "NEEDS_CONFIRM", SMS_ASK)], language) or ""
    assert "민수" in ask and "나 10분 늦어" in ask


def test_app_is_told_what_it_can_do_only_when_the_phone_can() -> None:
    assert "알람" in can_change_rule(ON) and "예매" in can_change_rule(ON)
    assert "alarm" in question(ON).instructions


@pytest.mark.parametrize(
    "message",
    [
        "로드맵 보여줘",
        "마인드맵 열어줘",
        "Open the roadmap",
        "ロードマップを見せて",
        "카카오맵 별로야",
    ],
)
def test_other_maps_do_not_open_the_map_app(message: str) -> None:
    assert not asks_device("OPEN_APP", message)


def test_long_words_do_not_hang() -> None:
    started = time.monotonic()
    for word in ("문자 ", "알람 ", "택시 ", "배달 에서 ", "지도 근처 ", "전화 한테 ", "send text "):
        req = PlanRequest.model_validate({"message": (word * 700)[:2000], "now": NOW})
        by_rule(req, ON)
        for kind in kinds_of(ON):
            service._is_unasked(kind, req)
    assert time.monotonic() - started < 3


# --- 운영 모델이 실제로 낸 것 (2026-12-24) ---


def device(message: str, draft: dict[str, Any], **rest: Any) -> Any:
    [command] = run(message, draft, **rest)
    return command.get("device")


@pytest.mark.parametrize(
    ("menus", "items"),
    [
        ("할매집", None),
        ("할매 집", None),
        (["할매집", "김치찌개"], [{"name": "김치찌개"}]),
        ("할매집 김치찌개", [{"name": "할매집 김치찌개"}]),
    ],
)
def test_store_is_not_a_menu(menus: Any, items: Any) -> None:
    """가게를 메뉴로 담지 않고, 비워서 메뉴를 묻게 한다."""
    said = "할매집에서 배달 시켜 줘" if items is None else "할매집에서 할매집 김치찌개 시켜 줘"
    got = device(said, {"kind": "FILL_DELIVERY_CART", "store": "할매집", "menu": menus})
    assert got == {"store": "할매집"} | ({"items": items} if items else {})


@pytest.mark.parametrize(
    ("message", "app", "query", "kept"),
    [
        ("유튜브 틀어 줘", "VIDEO", "유튜브", None),
        ("유튜브 앱 열어 줘", "VIDEO", "유튜브 앱", None),
        ("유튜브를 틀어 줘", "VIDEO", "유튜브를", None),
        ("쿠팡에서 뭐 좀 찾아 줘", "SHOPPING", "쿠팡에서", None),
        ("ユーチューブを開いて", "VIDEO", "ユーチューブを", None),
        ("Open YouTube", "VIDEO", "YouTube", None),
        ("ユーチューブを開いて", "VIDEO", "ユーチューブ", None),
        ("쿠팡 열어 줘", "SHOPPING", "쿠팡", None),
        ("지도 열어 줘", "MAP_SEARCH", "지도", None),
        ("네이버 지도 열어 줘", "MAP_SEARCH", "네이버 지도", None),
        ("지도에서 약국 찾아 줘", "MAP_SEARCH", "약국", "약국"),
        # 붙여 쓴 지도 앱의 이름 (#292)
        ("카카오맵 열어줘", "MAP_SEARCH", "카카오맵", None),
        ("네이버맵 열어줘", "MAP_SEARCH", "네이버맵", None),
        ("구글맵 열어줘", "MAP_SEARCH", "구글맵", None),
        ("애플 맵 열어줘", "MAP_SEARCH", "애플 맵", None),
        ("맵 열어줘", "MAP_SEARCH", "맵", None),
        ("카카오맵에서 약국 찾아줘", "MAP_SEARCH", "약국", "약국"),
        ("Open KakaoMap", "MAP_SEARCH", "KakaoMap", None),
        ("Open Naver Map", "MAP_SEARCH", "Naver Map", None),
        ("カカオマップを開いて", "MAP_SEARCH", "カカオマップ", None),
        ("マップを開いて", "MAP_SEARCH", "マップ", None),
        ("유튜브에서 김치찌개 영상 찾아 줘", "VIDEO", "김치찌개 영상", "김치찌개 영상"),
        # 다른 앱의 이름은 찾을 말이다
        ("쿠팡에서 지도 찾아 줘", "SHOPPING", "지도", "지도"),
        ("유튜브에서 쿠팡 찾아 줘", "VIDEO", "쿠팡", "쿠팡"),
    ],
)
def test_name_of_the_app_is_not_something_to_find(
    message: str, app: str, query: str, kept: str | None
) -> None:
    expected = {"app": app} | ({"query": kept} if kept else {})
    assert device(message, {"kind": "OPEN_APP", "app": (query, app), "query": query}) == expected
    # 모델이 이름 칸에 넣어도 같다
    assert device(message, {"kind": "OPEN_APP", "app": (query, app), "title": query}) == expected


@pytest.mark.parametrize(
    ("message", "body", "kept"),
    [
        ("ミカに遅れるってSMS送って", "遅れる", "遅れる"),
        ("ミカに遅れるってSMS送って", "遅れるって", "遅れる"),
        ("ミカに遅れるってSMS送って", "遅れる。", "遅れる。"),
        ("ミカに今日は遅れるってメッセージ送って", "今日は遅れる", "今日は遅れる"),
        ("ミカにSMSで遅れるって送って", "遅れる", "遅れる"),
        ("遅れるってミカにSMS送って", "遅れる", "遅れる"),
        # 뜻이 바뀌거나 빠진 글
        ("ミカに遅れるってSMS送って", "遅れない", None),
        ("ミカに遅れるってSMS送って", "遅れた", None),
        ("ミカに遅れるってSMS送って", "遅れる？", None),
        ("ミカに遅れるってSMS送って", "ごめん、遅れる", None),
        ("ミカに遅れないってSMS送って", "遅れる", None),
        ("ミカに今日は遅れるってSMS送って", "遅れる", None),
        ("ミカに遅れるかもってSMS送って", "遅れる", None),
        ("ミカに行けないかもしれないってSMS送って", "行けない", None),
    ],
)
@pytest.mark.parametrize("person", ["ミカ", "ミカに"])
def test_japanese_text_is_only_what_was_said(
    message: str, body: str, kept: str | None, person: str
) -> None:
    got = device(message, {"kind": "SEND_SMS", "person": person, "body": body})
    assert got == {"name": "ミカ"} | ({"body": kept} if kept else {})


@pytest.mark.parametrize(
    ("message", "person", "name"),
    [
        ("くにに電話して", "くに", "くに"),
        ("くにさんに電話して", "くに", "くに"),
        ("くにちゃんに電話して", "くに", "くに"),
        ("くにへ電話して", "くに", "くに"),
        ("くにと電話したいから電話して", "くに", "くに"),
        ("ミカに電話して", "ミカに", "ミカ"),
        ("母に電話して", "母に", "母"),
    ],
)
def test_name_that_ends_like_a_particle_is_kept(message: str, person: str, name: str) -> None:
    """ "くに"를 "く"로 줄이면 다른 사람에게 건다."""
    assert device(message, {"kind": "CALL_CONTACT", "person": person}) == {"name": name}


def test_text_goes_to_the_whole_name() -> None:
    draft = {"kind": "SEND_SMS", "person": "くに", "body": "遅れる"}
    for message in ("くにに遅れるってSMS送って", "くにさんに遅れるってSMS送って"):
        assert device(message, draft) == {"name": "くに", "body": "遅れる"}


@pytest.mark.parametrize("kind", ["SEND_SMS", "ASK_PARENT", "ANSWER_PARENT", "ADD_TASK"])
def test_english_text_to_mom_is_never_dropped_by_the_code(kind: str) -> None:
    """운영 모델로 세 번 가운데 한 번 비었다. 모델이 무엇이든 냈으면 문자가 된다."""
    draft = {"kind": kind, "person": "Mom", "body": "I'll be late"}
    [got] = run("Text Mom that I'll be late", draft, groups=WITH_PARENT)
    assert (got["kind"], got["device"]) == ("SEND_SMS", {"name": "Mom", "body": "I'll be late"})


def test_model_is_told_that_a_text_to_a_parent_is_a_text() -> None:
    """문자와 부모님 질문의 설명이 서로 미루면 모델이 빈 목록을 낸다. 폰의 일을 켰을 때만 알린다."""
    [line] = [s for s in system_prompt(WITH_PARENT).splitlines() if s.startswith("- SEND_SMS")]
    assert "text" in line and "엄마나 아빠에게" in line
    off = system_prompt(frozenset({"parent"}))
    assert "SEND_SMS" not in off and "엄마나 아빠에게" not in off


def by_rules(message: str, groups: Groups = ON, **rest: Any) -> list[str] | None:
    req = PlanRequest.model_validate({"message": message, "now": NOW} | rest)
    decided = by_rule(req, groups)
    return None if decided is None else [c.model_dump_json(exclude_defaults=True) for c in decided]


@pytest.mark.parametrize(
    "message",
    ["문자 하나 보내 줘", "문자 보내줘.", "저기, 문자 좀 보내 줄래?", "문자 한 통만 보내 주세요"]
    + ["문자 해 줘", "SMS 보내 줘", "send a text", "Please send a text message.", "Send an SMS"]
    + ["SMS送って", "SMSを送ってください。", "ショートメール送って"],
)
def test_text_without_a_name_or_words_needs_no_model(message: str) -> None:
    """운영 모델이 세 번에 두 번 넘게 비웠다. 누구에게 무엇을 보낼지는 server가 묻는다."""
    assert by_rules(message) == ['{"kind":"SEND_SMS"}']
    assert by_rules(message, WITH_PARENT) == ['{"kind":"SEND_SMS"}']
    # 폰의 일을 껐으면 전과 같다
    assert by_rules(message, NO_GROUPS) != ['{"kind":"SEND_SMS"}']


@pytest.mark.parametrize(
    "message",
    ["문자 왔어", "문자 보내 줄까?", "문자 보내 줘서 고마워", "문자 보내 줬어", "문자 보내지 마"]
    + ["문자 보내 줄 수 있어?", "문자 보내 줘?", "동생이 문자 보내 달래", "문자 보내", "문자"]
    + ["민수한테 문자 보내 줘", "문자 보내 줘 늦는다고", "문자 하나 보내 줘라고 했어"]
    + ["I got a text", "Should I send a text?", "Can you send a text?", "Don't send a text"]
    + ["Send a text to Mom", "SMS送ってくれてありがとう", "SMS送ってもいい？", "SMS来た"],
)
def test_other_words_about_a_text_are_not_decided_by_the_rule(message: str) -> None:
    assert by_rules(message) in (None, [])


def test_text_said_while_something_is_asked_is_left_to_the_model() -> None:
    assert by_rules("문자 하나 보내 줘", pending=SMS_ASK) is None
