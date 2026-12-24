"""통화에서 폰에 시키기 (#238). 시각은 가짜 시계로 재고 server, 모델, 폰은 부르지 않는다."""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.actions.groups import NO_GROUPS, can_change_rule, with_device
from app.actions.results import CHECK_APP_LINE, ActionResult
from app.actions.schemas import ActionCommand, PlanRequest, PlanResponse
from app.calls import act as calls_act
from app.calls import service
from app.calls.act import open_results
from app.calls.router import get_call_deps
from app.calls.speech_text import to_speech
from app.errors import ProblemError
from tests.calls.test_call_actions import CHAT, TOKEN, URL, kinds, order, result, settings
from tests.calls.test_turn_end import Talk

NOW = datetime(2026, 12, 24, 10, tzinfo=ZoneInfo("Asia/Seoul"))
WAKE = "7시에 깨워 줘"
PHONE = {"kind": "SET_ALARM", "expiresAt": "2026-12-24T01:00:20Z", "at": "2026-12-24T22:00:00Z"}
ALARM = result(
    "SET_ALARM",
    "WAITING_DEVICE",
    "12월 25일 07:00 알람을 폰에 맞출게요.",
    actionId=201,
    device=PHONE,
)
WILL = to_speech("12월 25일 오전 7시 알람을 폰에 맞출게요.")
SET = result("SET_ALARM", "DONE", "12월 25일 07:00 알람을 맞췄어요.", actionId=201, undoable=True)
DID = to_speech("12월 25일 오전 7시 알람을 맞췄어요.")
LOST = result("SET_ALARM", "FAILED", "알람을 맞췄는지 확인하지 못했어요. 폰에서 확인해 주세요.")
SMS_ASK = result(
    "SEND_SMS", "NEEDS_CONFIRM", "'민수'에게 문자를 보낼까요? 내용: 나 십 분 늦어", actionId=7
)
REPORT = {"type": "deviceResult", "actionId": 201}


@pytest.fixture(autouse=True)
def _today(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1초에 시킨 일은 앱이 20초 안에 시작해야 한다
    monkeypatch.setattr(service, "_now", lambda: NOW)


def plan(req: PlanRequest) -> PlanResponse:
    if req.device_capabilities is None:
        return PlanResponse(commands=[])
    if req.pending and req.message == "응":
        return PlanResponse(commands=[ActionCommand(kind="CONFIRM")])
    if "취소" in req.message:
        return PlanResponse(commands=[ActionCommand(kind="UNDO")] if req.can_undo else [])
    if "깨워" in req.message:
        return PlanResponse(commands=[ActionCommand(kind="SET_ALARM")])
    if "문자" in req.message:
        return PlanResponse(commands=[ActionCommand(kind="SEND_SMS")])
    return PlanResponse(commands=[])


def phone(monkeypatch: pytest.MonkeyPatch, script: list[tuple[float, str]], **kwargs: Any) -> Talk:
    values: dict[str, Any] = {"capabilities": ["ALARM", "SMS"], "plan": plan, "end": 15.0}
    return order(monkeypatch, script, **(values | kwargs))


def handed(r: Talk) -> list[dict[str, Any]]:
    return [m for m in r.sent if m["type"] == "device"]


# --- 폰에 맡기기 ---


def test_phone_work_is_handed_to_the_app_as_it_is_and_not_called_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = phone(monkeypatch, [(1.0, WAKE)], acts=[(0.0, [ALARM])])
    assert handed(r) == [
        {"type": "device", "actionId": 201, "text": ALARM.text, "device": PHONE},
    ]
    assert r.planned[0][1].device_capabilities == ["ALARM", "SMS"]
    assert r.spoken[1:] == [WILL] and r.read == []


def test_result_is_read_from_the_server_and_told_in_its_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.1, SET)],
    )
    assert [i for _, i in r.read] == [201] and 4.0 <= r.read[0][0] <= 4.3
    assert r.spoken[1:] == [WILL, DID] and r.spoken_at[2] <= 4.7
    assert [t.role for t in r.call.history] == ["user", "assistant"]
    assert "맞출게요" in r.call.history[1].content and "맞췄어요" in r.call.history[1].content


def test_empty_list_still_orders_and_tells_how_to_turn_it_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    off = result("SEND_SMS", "NOT_ALLOWED", "앱 설정에서 꺼져 있어서 하지 않았어요. 켜 주세요.")
    r = phone(monkeypatch, [(1.0, "민수한테 문자 보내 줘")], capabilities=[], acts=[(0.0, [off])])
    assert r.planned[0][1].device_capabilities == []
    assert " ".join(r.spoken[1:]) == off.text and handed(r) == []


def test_call_without_the_claim_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    r = phone(monkeypatch, [(1.0, WAKE)], capabilities=None, controls=[(4.0, REPORT)])
    assert r.planned[0][1].device_capabilities is None
    assert (r.acted, handed(r), r.read, r.spoken[1:]) == ([], [], [], ["그래."])


def test_confirmed_text_is_handed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    device = {"kind": "SEND_SMS", "expiresAt": PHONE["expiresAt"], "name": "민수", "body": "늦어"}
    sending = result(
        "CONFIRM",
        "WAITING_DEVICE",
        "'민수'에게 문자를 폰에서 보낼게요. 아직 보내지 않았어요.",
        actionId=7,
        device=device,
    )
    r = phone(
        monkeypatch,
        [(1.0, "민수한테 나 십 분 늦는다고 문자 보내 줘"), (4.0, "…응"), (4.5, "응")],
        acts=[(0.0, [SMS_ASK]), (0.0, [sending])],
    )
    assert [k for _, k in r.acted] == [["SEND_SMS"], ["CONFIRM"]]
    assert [m["device"] for m in handed(r)] == [device]
    assert " ".join(r.spoken[-2:]).endswith(sending.text)


# --- 결과를 읽는 때 ---


def test_report_of_work_this_call_did_not_give_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    others: list[tuple[float, str | dict[str, Any]]] = [
        (2.0, {"type": "deviceResult", "actionId": 999}),
        (3.0, {"type": "deviceResult"}),
        (4.0, REPORT),
        (6.0, REPORT),
    ]
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=others,
        reads=[(0.0, SET)],
        end=40,
    )
    # 이미 읽은 일도 다시 읽지 않는다
    assert [i for _, i in r.read] == [201] and r.spoken[1:] == [WILL, DID]


def test_silent_phone_is_checked_once_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    r = phone(monkeypatch, [(1.0, WAKE)], acts=[(0.0, [ALARM])], reads=[(0.0, LOST)], end=60)
    [(at, _)] = r.read
    assert 21.0 <= at <= 23.0
    assert " ".join(r.spoken[1:]) == f"{WILL} {LOST.text}"


@pytest.mark.parametrize("unread", [None, ALARM], ids=["failed", "still-waiting"])
def test_report_is_not_believed_without_the_server(
    monkeypatch: pytest.MonkeyPatch, unread: ActionResult | None
) -> None:
    """신호가 왔어도 server가 했다고 하지 않으면 했다고 하지 않는다. 기한에 한 번 더 본다."""
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, unread), (0.0, unread)],
        end=60,
    )
    assert len(r.read) == 2 and r.read[1][0] >= 21.0
    assert r.spoken[1:] == [WILL, CHECK_APP_LINE["ko"]]


@pytest.mark.parametrize("expires", [None, "soon", "2099-01-01T00:00:00Z"])
def test_strange_deadline_still_ends(monkeypatch: pytest.MonkeyPatch, expires: str | None) -> None:
    odd = ALARM.model_copy(update={"device": PHONE | {"expiresAt": expires}})
    r = phone(monkeypatch, [(1.0, WAKE)], acts=[(0.0, [odd])], reads=[(0.0, LOST)], end=145)
    assert len(r.read) == 1 and 120 <= r.read[0][0] <= 125


# --- 기다리는 동안의 대화 ---


def test_talk_goes_on_while_the_phone_works(monkeypatch: pytest.MonkeyPatch) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE), (3.0, CHAT)],
        acts=[(0.0, [ALARM])],
        controls=[(8.0, REPORT)],
        reads=[(3.0, SET)],
        replies=["", "냉장고에 둬."],
    )
    assert r.spoken[1:] == [WILL, "냉장고에 둬.", DID]
    assert r.spoken_at[2] < 4.0


def test_result_waits_while_the_user_speaks(monkeypatch: pytest.MonkeyPatch) -> None:
    talking = [(3.5 + i / 2, f"…우유{'우' * i}") for i in range(8)]
    r = phone(
        monkeypatch,
        [(1.0, WAKE), *talking, (7.4, CHAT)],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, SET)],
        replies=["", "냉장고에 둬."] * 2,
        sentence_seconds=1.0,
    )
    assert r.read[0][0] < 4.5 and r.spoken_at[2] >= 7.4
    # 말이 끝나면 결과부터 말하고 답한다
    assert r.spoken[1:4] == [WILL, DID, "냉장고에 둬."]


def test_result_waits_until_the_answer_is_over(monkeypatch: pytest.MonkeyPatch) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=[(2.0, REPORT)],
        reads=[(0.0, SET)],
        sentence_seconds=5.0,
        end=20,
    )
    assert r.spoken[1:] == [WILL, DID] and r.spoken_at[2] >= 6.1


def test_result_does_not_take_the_place_of_a_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """확인을 묻고 기다리는 사이에 앞의 결과가 왔다. 그 뒤의 "응"은 여전히 확인이다."""
    done = result("CONFIRM", "DONE", "'민수'에게 문자를 보냈어요.")
    r = phone(
        monkeypatch,
        [(1.0, WAKE), (3.0, "민수한테 문자 보내 줘"), (8.0, "…응"), (8.5, "응")],
        acts=[(0.0, [ALARM]), (0.0, [SMS_ASK]), (0.0, [done])],
        controls=[(5.0, REPORT)],
        reads=[(0.0, SET)],
    )
    assert [k for _, k in r.acted] == [["SET_ALARM"], ["SEND_SMS"], ["CONFIRM"]]
    assert " ".join(r.spoken).endswith(f"{DID} {done.text}")


def test_words_over_the_result_are_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE), (6.0, "아니 계란은 어디에 두냐고")],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, SET)],
        replies=["", "계란은 냉장고에 둬."],
        barge_in=True,
        sentence_seconds=2.5,
        end=25,
    )
    assert len(r.interrupted) == 1
    # 끝까지 듣지 못한 결과를 먼저 다시 말한다
    assert r.spoken[2:5] == [DID, DID, "계란은 냉장고에 둬."]


@pytest.mark.parametrize("language", ["en", "ja"])
def test_result_is_told_in_the_language_of_the_call(
    monkeypatch: pytest.MonkeyPatch, language: Any
) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, SET)],
        language=language,
    )
    said = " ".join(r.spoken[1:])
    assert ("not done yet" if language == "en" else "まだ") in said
    assert ("did it" if language == "en" else "できた") in said


@pytest.mark.parametrize("language", ["en", "ja"])
def test_times_of_the_phone_are_not_told_in_korean(
    monkeypatch: pytest.MonkeyPatch, language: Any
) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE)],
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, SET)],
        language=language,
    )
    said = " ".join(r.spoken[1:])
    assert said.count("07:00") == 2 and "오전" not in said


def test_text_to_send_is_read_as_it_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = result(
        "SEND_SMS", "NEEDS_CONFIRM", "'Mom'에게 문자를 보낼까요? 내용: I'll be home at 7:30"
    )
    r = phone(
        monkeypatch,
        [(1.0, "민수한테 문자 보내 줘")],
        acts=[(0.0, [ask])],
        language="en",
    )
    assert "I'll be home at 7:30" in " ".join(r.spoken)


# --- 되돌리기와 끝난 뒤 ---


def test_undo_can_be_asked_while_waiting_and_after(monkeypatch: pytest.MonkeyPatch) -> None:
    early = result("UNDO", "NOT_ALLOWED", "폰이 아직 하고 있어서 되돌릴 수 없어요.")
    removing = result(
        "UNDO",
        "WAITING_DEVICE",
        "알람을 폰에서 지울게요.",
        actionId=202,
        device=PHONE | {"kind": "CANCEL_ALARM", "alarmActionId": 201},
    )
    r = phone(
        monkeypatch,
        [(1.0, WAKE), (3.0, "취소해 줘"), (8.0, "취소해 줘")],
        acts=[(0.0, [ALARM]), (0.0, [early]), (0.0, [removing])],
        controls=[(5.0, REPORT)],
        reads=[(0.0, SET)],
    )
    assert [k for _, k in r.acted] == [["SET_ALARM"], ["UNDO"], ["UNDO"]]
    assert [m["actionId"] for m in handed(r)] == [201, 202]


def test_ending_the_call_stops_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """talk이 남은 태스크가 없는지도 본다."""
    r = phone(monkeypatch, [(1.0, WAKE)], acts=[(0.0, [ALARM])], end=3.0)
    assert r.read == [] and r.sent[-1]["type"] == "summary"
    # 하겠다고 한 말만 기록에 있고 했다는 말은 없다
    assert "맞출게요" in r.summarized[0] and "맞췄" not in r.summarized[0]


def test_failed_plan_of_phone_work_never_sounds_done(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(req: PlanRequest) -> PlanResponse:
        raise ProblemError(502, "UPSTREAM_INVALID_RESPONSE", "x", retryable=True)

    for words in ("강남역까지 길 안내해 줘", "택시 불러 줘", WAKE):
        r = phone(monkeypatch, [(1.0, words)], plan=fail, replies=["응 해 뒀어."] * 2)
        assert r.spoken[1:] == ["이건 아직 못 했어."], words


def test_answers_know_what_the_phone_can_do_only_with_the_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def rules() -> tuple[str, str]:
        async for deps in get_call_deps(settings()):
            return deps.can_change, deps.can_change_on_phone
        raise AssertionError

    assert asyncio.run(rules()) == (
        can_change_rule(NO_GROUPS),
        can_change_rule(with_device(NO_GROUPS)),
    )
    on = phone(monkeypatch, [(1.0, CHAT)], capabilities=[])
    off = phone(monkeypatch, [(1.0, CHAT)], capabilities=None)
    assert "결제는 하지 못하고" in on.prompts[-1][0]
    assert "결제는 하지 못하고" not in off.prompts[-1][0]


# --- server에서 읽기 ---


def read(*answers: Any) -> tuple[ActionResult | None, list[httpx.Request]]:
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

    async def main() -> ActionResult | None:
        async with open_results(settings(), httpx.MockTransport(handle)) as get:
            assert get is not None
            return await get("call/7", 201)

    return asyncio.run(main()), requests


def answer(r: ActionResult) -> httpx.Response:
    return httpx.Response(200, content=r.model_dump_json(by_alias=True))


def test_reading_follows_the_server_contract() -> None:
    got, [request] = read(answer(SET))
    assert got == SET and request.method == "GET"
    assert str(request.url) == f"{URL}/internal/ai-calls/call%2F7/actions/201"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize(
    "first",
    [httpx.ConnectError("x"), httpx.Response(503), httpx.Response(200, text="<html>"), "slow"],
    ids=["connect", "5xx", "not-json", "timeout"],
)
def test_reading_is_tried_twice(monkeypatch: pytest.MonkeyPatch, first: Any) -> None:
    monkeypatch.setattr(calls_act, "ACT_SECONDS", 0.05)
    assert read(first, answer(SET))[0] == SET
    assert read(first, httpx.Response(500))[0] is None


@pytest.mark.parametrize("status", [401, 404])
def test_refused_reading_is_unknown(status: int) -> None:
    got, requests = read(httpx.Response(status))
    assert got is None and len(requests) == 1


def test_log_has_no_name_or_text_of_the_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="app")
    sent = result("SEND_SMS", "DONE", "'민수'에게 문자를 보냈어요.")
    read(httpx.ConnectError(f"{URL} {TOKEN}"), answer(sent))
    sending = result(
        "SEND_SMS",
        "WAITING_DEVICE",
        "'민수'에게 문자를 폰에서 보낼게요. 내용: 늦어",
        actionId=201,
        device=PHONE | {"name": "민수", "body": "늦어"},
    )
    phone(
        monkeypatch,
        [(1.0, "민수한테 문자 보내 줘")],
        acts=[(0.0, [sending])],
        controls=[(3.0, {"type": "deviceResult", "actionId": "민수"}), (4.0, REPORT)],
        reads=[(0.0, sent)],
    )
    said = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("app"))
    assert "SEND_SMS=DONE" in said and "ConnectError" in said
    assert not any(word in said for word in ("민수", "늦어", TOKEN, "app:8080", "call/7"))


def test_deadline_is_read_with_its_time_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """server는 UTC로 준다. 한국 시각으로 준 같은 때도 같다."""
    seoul = (NOW + timedelta(seconds=20)).isoformat()
    same = ALARM.model_copy(update={"device": PHONE | {"expiresAt": seoul}})
    ats = [
        phone(monkeypatch, [(1.0, WAKE)], acts=[(0.0, [a])], reads=[(0.0, LOST)], end=40).read
        for a in (ALARM, same)
    ]
    assert ats[0] == ats[1] and json.dumps(ats[0])


def test_result_stopped_by_mistake_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """맞장구에 멈춘 결과를 이어 말한다. 안부를 새로 묻지 않는다."""
    script = [
        (1.0, WAKE),
        (5.2, "…계란은 냉장고 어디에 두"),
        (5.5, "…계란은 냉장고 어디에 두냐고"),
        (6.0, "응"),
    ]
    r = phone(
        monkeypatch,
        script,
        acts=[(0.0, [ALARM])],
        controls=[(4.0, REPORT)],
        reads=[(0.0, SET)],
        barge_in=True,
        sentence_seconds=2.5,
        end=25,
    )
    assert len(r.interrupted) == 1 and r.spoken[1:] == [WILL, DID, DID]


@pytest.mark.parametrize("words", ["가스 냄새가 나", "죽고 싶어"])
def test_result_does_not_break_into_an_emergency(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    r = phone(
        monkeypatch,
        [(1.0, WAKE), (3.0, words)],
        acts=[(0.0, [ALARM])],
        controls=[(6.0, REPORT)],
        reads=[(0.0, SET)],
        end=20,
    )
    assert len(r.read) == 1 and DID not in r.spoken
    assert "맞췄어요" in r.call.history[-1].content


# --- 확인을 기다리는 중에 고친 말 (#252) ---


@pytest.mark.parametrize("error", [ProblemError(504, "UPSTREAM_TIMEOUT", "x"), TimeoutError()])
@pytest.mark.parametrize(
    ("message", "sent"),
    [("아니 다른 말로 보내 줘", ["CANCEL", "SEND_SMS"]), ("보내지 말고 있어 봐", ["CANCEL"])],
)
def test_text_before_a_correction_is_never_sent_when_the_plan_fails(
    monkeypatch: pytest.MonkeyPatch, message: str, sent: list[str], error: Exception
) -> None:
    def broken(req: PlanRequest) -> PlanResponse:
        if req.message == message:
            raise error
        return plan(req)

    stopped = result("SEND_SMS", "CANCELLED", "'민수'에게 문자를 보내지 않기로 했어요.")
    r = phone(
        monkeypatch,
        [(1.0, "민수한테 문자 보내 줘"), (8.0, message), (15.0, "응")],
        plan=broken,
        acts=[(0.0, [SMS_ASK]), (0.0, [stopped])],
        end=20.0,
    )
    assert kinds(r) == [["SEND_SMS"], sent]
    # 고치기 전의 글을 다시 묻지 않는다. 그 뒤의 "응"은 확인이 아니다
    assert sum("십 분 늦어" in s for s in r.spoken) == 1
    assert r.planned[-1][1].pending is None
