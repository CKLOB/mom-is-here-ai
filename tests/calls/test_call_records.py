"""통화에서 앱의 내 기록 물어보기 (#241). 시각은 가짜 시계로 재고 server와 모델은 부르지 않는다."""

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.calls import lookup as calls_lookup
from app.calls.lookup import open_lookup
from app.calls.router import get_call_deps
from app.calls.schemas import CallContext
from app.config import Settings
from app.life import LifeContext, LifeLookup
from tests.calls.test_call_actions import MILK, ORDER, order
from tests.calls.test_turn_end import Talk, talk
from tests.calls.test_turn_taking import pause

ASK = "내 고정 지출 얼마야"
CHAT = "우유 어디 둬"
MILK_TIP = "냉장고에 넣어."


def found(*items: str, title: str = "고정 지출", others: bool = False) -> LifeLookup:
    record = {"title": title, "items": items, "byOthers": others}
    return LifeLookup.model_validate({"records": [record]})


BILL = found("넷플릭스: 17,000원")
RENT = found("월세: 500,000원")


def ask(monkeypatch: pytest.MonkeyPatch, script: list[tuple[float, str]], **kwargs: Any) -> Talk:
    finals = sum(not text.startswith("…") for _, text in script)
    options: dict[str, Any] = {"verdicts": [(0.1, True)] * finals, "early": True} | kwargs
    return talk(monkeypatch, script, **options)


# --- 켜지지 않은 통화 ---


@pytest.mark.parametrize("early", [True, False])
def test_call_without_the_claim_is_the_same_and_never_asks(
    monkeypatch: pytest.MonkeyPatch, early: bool
) -> None:
    script = [(1.0, ASK), (4.0, CHAT)]
    times = {"search_seconds": 0.16, "reply_seconds": 0.5, "early": early}
    off = ask(monkeypatch, script, look_ups=[], can_lookup=False, **times)
    before = ask(monkeypatch, script, **times)
    assert off.looked == []
    assert off == before and off.prompts == before.prompts


# --- 찾는 때와 늘어나는 시간 ---


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize(("seconds", "added"), [(0.05, 0), (0.16, 0), (0.5, 340)])
def test_records_are_found_during_the_search_so_only_the_excess_is_added(
    monkeypatch: pytest.MonkeyPatch, early: bool, seconds: float, added: int
) -> None:
    times = {"search_seconds": 0.16, "reply_seconds": 0.5, "early": early}
    on = ask(monkeypatch, [(1.0, ASK)], look_ups=[(seconds, BILL)], **times)
    off = ask(monkeypatch, [(1.0, ASK)], **times)
    # 미리 만들면 판단(0.1초)을 기다리지 않고 확정 전사에서 찾는다
    assert on.looked == [(1.0 if early else 1.1, ASK, None)]
    assert "찾아본 고정 지출:\n- 넷플릭스: 17,000원\n" in on.prompts[0][0]
    assert on.latencies == [off.latencies[0] + added]
    assert len(on.answered) == 1


def test_answer_goes_on_when_nothing_was_found(monkeypatch: pytest.MonkeyPatch) -> None:
    life = LifeContext.model_validate({"shopping": ["우유"]})
    ctx = CallContext(style="gentle", life_context=life)
    r = ask(monkeypatch, [(1.0, ASK)], look_ups=[(0.1, None)], context=ctx, replies=["글쎄."])
    system = r.prompts[0][0]
    assert r.spoken[1:] == ["글쎄."]
    assert "살 것:\n- 우유\n" in system and "찾아본 고정" not in system
    # 찾지 못했다는 것을 모르면 금액을 지어낸다
    assert "고정 지출" in system and "지어내지 말고 지금은 확인이 안 된다고" in system
    assert life.lookup is None


# --- 다른 말의 기록이 섞이지 않는지 ---


def test_corrected_words_do_not_use_the_records_of_the_first_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, ASK), (1.2, "…아니"), (2.0, "아니 월세")]
    verdicts = [(0.4, True), (0.1, True)]
    r = ask(monkeypatch, script, verdicts=verdicts, look_ups=[(0.1, BILL), (0.1, RENT)])
    joined = f"{ASK} 아니 월세"
    assert r.looked == [(1.0, ASK, None), (2.0, joined, None)]
    assert "월세: 500,000원" in r.prompts[-1][0] and "넷플릭스" not in r.prompts[-1][0]
    assert r.answered[-1][1] == joined and len(r.spoken) == 2


def test_records_that_come_after_the_words_changed_are_thrown_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """앞말의 기록이 뒷말의 기록보다 늦게 온다."""
    script = [(1.0, ASK), (1.2, "…아니"), (1.5, "아니 월세")]
    verdicts = [(0.4, True), (0.1, True)]
    r = ask(monkeypatch, script, verdicts=verdicts, look_ups=[(0.9, BILL), (0.1, RENT)])
    assert [text for _, text in r.answered] == [f"{ASK} 아니 월세"]
    assert "월세: 500,000원" in r.prompts[0][0] and "넷플릭스" not in r.prompts[0][0]


def test_words_joined_after_the_answer_started_are_looked_up_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """첫 소리가 난 뒤에 이은 말(#236). 앞말의 답과 기록은 버리고 합친 말로 다시 찾는다."""
    script = [(2.4, "…계란은 어디에"), (2.7, "…계란은 어디에 두면"), (3.2, "계란은 어디에 두면 돼")]
    r = pause(monkeypatch, script, look_ups=[(0.1, BILL), (0.1, RENT)])
    joined = "우유랑 계란은 어디에 두면 돼"
    assert [q for _, q, _ in r.looked] == ["우유랑", joined]
    assert r.answered[-1][1] == joined
    assert "월세" in r.prompts[-1][0] and "넷플릭스" not in r.prompts[-1][0]


def test_answer_that_goes_on_after_a_false_stop_is_not_looked_up_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """잘못 멈춰 이어 말하는 답(#236)은 처음 찾은 기록으로 만든 그 답이다."""
    options: dict[str, Any] = {
        "barge_in": True,
        "sentence_seconds": 4.0,
        "cut_ins": [(0.05, True)] * 4,
        "replies": ["넷플릭스는 만 칠천 원이야. 다음 납부일은 다음 주 화요일이야."],
        "end": 14,
    }
    script = [(1.0, ASK), (3.0, "…아니 이불은 그러"), (3.3, "…아니 이불은 그러면"), (4.0, "")]
    r = ask(monkeypatch, script, verdicts=[(0.1, True)], look_ups=[(0.0, BILL)], **options)
    assert len(r.interrupted) == 1 and len(r.spoken) > 2
    assert len(r.looked) == len(r.answered) == 1


def test_records_are_used_only_for_the_words_that_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, ASK), (3.0, CHAT)]
    r = ask(monkeypatch, script, look_ups=[(0.0, BILL), (0.0, None)], replies=["만 칠천 원이야."])
    assert r.looked == [(1.0, ASK, None), (3.0, CHAT, ASK)]
    assert "넷플릭스" in r.prompts[0][0] and "넷플릭스" not in r.prompts[1][0]


# --- 찾지 않는 말 ---


@pytest.mark.parametrize("language", ["ko", "en"])
def test_urgent_words_are_not_looked_up(monkeypatch: pytest.MonkeyPatch, language: Any) -> None:
    urgent = {"ko": "집에 불이 났어", "en": "There is a fire in my house"}[language]
    r = ask(monkeypatch, [(1.0, urgent)], look_ups=[], language=language, end=20)
    assert r.looked == [] and r.answered[0] == (1.0, urgent)
    assert "찾아본" not in r.prompts[0][0]


def test_words_right_after_urgent_ones_are_not_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "집에 불이 났어"), (5.0, "이제 어떡해")]
    r = ask(monkeypatch, script, verdicts=[(0.1, True)], look_ups=[])
    assert len(r.answered) == 2 and r.looked == []


def test_check_in_is_not_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    r = ask(monkeypatch, [], look_ups=[], check_in=True)
    assert len(r.answered) == 1 and r.looked == []


def test_telling_what_the_app_did_does_not_wait_for_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = order(
        monkeypatch,
        [(1.0, ORDER)],
        look_ups=[(0.0, None)],
        acts=[(0.2, [MILK])],
        replies=["", "우유 장보기에 넣어 뒀어."],
    )
    assert r.spoken[1:] == ["우유 장보기에 넣어 뒀어."]
    # 말이 끝났는지 판단하는 동안 미리 만든 답이 한 번 찾은 것뿐이다
    assert len(r.looked) == 1


# --- 답의 검사 ---


def test_only_phone_numbers_the_user_wrote_can_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """저장한 노하우는 모르는 회원의 글이다. 거기 적힌 번호를 읽어 주면 사기 번호를 권할 수 있다."""
    text = "'보일러' 고장 나면 02-123-4567로 전화한다"
    mine = found(text, title="내가 쓴 노하우")
    others = found(text, title="저장한 노하우", others=True)
    reply = ["거기 번호는 02-123-4567이야."]
    said = [
        ask(monkeypatch, [(1.0, "보일러 어디다 전화해")], look_ups=[(0.0, x)], replies=[*reply])
        for x in (mine, others, None)
    ]
    assert ["번호는" in r.spoken[1] for r in said] == [True, False, False]


def test_parent_answer_in_the_records_can_be_quoted_only_for_that_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = CallContext.model_validate({"style": "gentle", "parentProfile": {"label": "엄마"}})
    sent = found(
        "보낸 질문: 언제 해? 답변: 토요일에 하자", title="부모님께 보낸 질문과 답변", others=True
    )
    quote = "엄마가 '토요일에 하자'라고 했어."
    r = ask(
        monkeypatch,
        [(1.0, "엄마가 답장했어"), (3.0, CHAT)],
        look_ups=[(0.0, sent), (0.0, None)],
        replies=[quote, quote],
        context=ctx,
    )
    assert r.spoken[1] == quote and quote not in r.spoken[2:]


def test_log_has_no_words_or_records(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    ask(monkeypatch, [(1.0, ASK)], look_ups=[(0.0, BILL)], replies=["넷플릭스 만 칠천 원이야."])
    assert not any(word in caplog.text for word in ("넷플릭스", "17,000", "고정"))


# --- server 호출 ---

URL = "http://app:8080"
TOKEN = "action-secret"


def settings(**patch: Any) -> Settings:
    values: dict[str, Any] = {"server_base_url": URL, "ai_action_token": SecretStr(TOKEN)} | patch
    return Settings(_env_file=None, service_token=SecretStr("t"), **values)


def send(
    answer: Any, question: str = ASK, previous: str | None = None
) -> tuple[LifeLookup | None, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if isinstance(answer, Exception):
            raise answer
        if answer == "slow":
            await asyncio.sleep(10)
        assert isinstance(answer, httpx.Response)
        return answer

    async def main() -> LifeLookup | None:
        async with open_lookup(settings(), httpx.MockTransport(handle)) as look_up:
            assert look_up is not None
            return await look_up("call/7", question, previous)

    return asyncio.run(main()), requests


def ok(lookup: LifeLookup | None) -> httpx.Response:
    return httpx.Response(200, json={"lookup": lookup and lookup.model_dump(by_alias=True)})


def test_request_follows_the_server_contract() -> None:
    lookup, [request] = send(ok(BILL), previous=CHAT)
    assert lookup == BILL
    assert str(request.url) == f"{URL}/internal/ai-calls/call%2F7/lookup"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(request.content) == {"question": ASK, "previousQuestion": CHAT}


def test_long_words_are_cut_to_what_the_server_accepts() -> None:
    _, [request] = send(ok(None), question="가" * 1500 + ASK, previous="나" * 1500)
    body = json.loads(request.content)
    # 묻는 말은 대개 끝에 있다
    assert len(body["question"]) == 1000 and body["question"].endswith(ASK)
    assert len(body["previousQuestion"]) == 1000


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ConnectError("down"),
        httpx.Response(404),
        httpx.Response(503),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"lookup": {"records": [{"title": "가" * 101, "items": []}]}}),
        "slow",
        ok(None),
    ],
    ids=["connect", "off", "5xx", "not-json", "too-long", "timeout", "nothing"],
)
def test_failure_means_nothing_found_and_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    monkeypatch.setattr(calls_lookup, "LOOKUP_SECONDS", 0.05)
    lookup, requests = send(answer)
    assert lookup is None and len(requests) == 1


def test_gives_up_in_about_a_second() -> None:
    assert calls_lookup.LOOKUP_SECONDS <= 1.0


def test_server_log_has_only_the_outcome_and_time(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="app")
    bad = {"lookup": {"records": [{"title": "넷플릭스" * 50, "items": ["17,000원"]}]}}
    for answer in (ok(BILL), httpx.ConnectError(f"{URL} {TOKEN}"), httpx.Response(200, json=bad)):
        send(answer)
    said = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("app"))
    assert "찾음" in said and "ConnectError" in said and "ValidationError" in said
    assert not any(word in said for word in ("넷플", "17,000", ASK, TOKEN, "app:8080", "call"))


@pytest.mark.parametrize(
    ("patch", "on"),
    [({}, True), ({"server_base_url": ""}, False), ({"ai_action_token": SecretStr("")}, False)],
)
def test_server_is_called_only_when_both_settings_are_present(
    patch: dict[str, Any], on: bool
) -> None:
    async def main() -> bool:
        async for deps in get_call_deps(settings(**patch)):
            return deps.look_up is not None
        raise AssertionError

    assert asyncio.run(main()) is on
