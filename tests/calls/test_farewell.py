"""작별 인사하면 자연스럽게 끊는 기능(#284).

끊어야 하는 말 20개·끊으면 안 되는 말 30개로 is_farewell을 보고, 안전·확인·시킨 일이 걸려
있으면 끊지 않는지(_should_end_on), 끝날 때 턴 대신 고정 문장만 들려주는지(_farewell)를 본다.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, cast

import pytest
from anthropic.types import MessageParam

from app.calls.schemas import CallContext
from app.calls.service import FAREWELL_KO, Call, CallDeps, is_farewell
from app.calls.ticket import CallTicket
from app.chat.schemas import ChatTurn
from app.language import Language
from tests.calls.test_service import FakeSocket, make_call

# 끊어야 하는 말 20개 - 작별 뜻이 분명하다
MUST_HANG_UP = (
    "이제 끊을게",
    "나중에 또 전화할게",
    "잘 자, 끊어",
    "들어가",
    "그만 끊을게",
    "끊는다",
    "끊을게",
    "끊자",
    "다음에 다시 전화할게",
    "또 전화할게",
    "그럼 들어갈게",
    "들어갈게",
    "전화 끊을게",
    "이만 끊을게",
    "엄마 끊을게",
    "나 이제 끊어야 돼",
    "잘 자 끊을게",
    "알았어 끊을게",
    "응 끊을게",
    "그래 끊자",
)

# 끊으면 안 되는 말 30개 - 다른 뜻·부정·물음·부탁 동반·애매함
MUST_NOT_HANG_UP = (
    "가스 끊을게",
    "술 끊을게",
    "전화 끊겼었어",
    "친구가 전화 끊어 버렸어",
    "끊지 마",
    "끊어도 돼?",
    "알람 맞춰줘, 끊을게",
    "잘 자",
    "고마워",
    "오늘 뭐 먹지",
    "내일 또 얘기하자",
    "끊을까 말까 고민중이야",
    "담배를 끊을 거야",
    "연락 끊을까 생각중이야",
    "전화가 끊겼어",
    "왜 전화 끊었어?",
    "신호가 안 좋아서 끊어질 것 같아",
    "숨이 끊어질 것 같아",
    "인연을 끊고 싶어",
    "이따 전화해도 돼?",
    "전화 받을 수 있어?",
    "핸드폰 충전 좀 해야겠다",
    "숙제하고 올게",
    "밥 먹고 올게",
    "지금 바빠서 가야 돼",
    "나 이제 가야 돼, 학교 늦었어",
    "응",
    "어",
    "네",
    "알겠어",
)


@pytest.mark.parametrize("text", MUST_HANG_UP)
def test_must_hang_up(text: str) -> None:
    assert is_farewell(text, "ko") is True


@pytest.mark.parametrize("text", MUST_NOT_HANG_UP)
def test_must_not_hang_up(text: str) -> None:
    assert is_farewell(text, "ko") is False


def test_must_not_hang_up_list_has_no_fewer_than_thirty_cases() -> None:
    assert len(MUST_NOT_HANG_UP) >= 30
    assert len(MUST_HANG_UP) >= 20


@pytest.mark.parametrize("language", ["en", "ja"])
def test_is_farewell_is_korean_only(language: Language) -> None:
    assert is_farewell("이제 끊을게", language) is False


def make_ticket_call(
    *, history: list[ChatTurn] | None = None, persona: Any = None
) -> tuple[Call, list[str], list[bool]]:
    read: list[str] = []
    called_llm: list[bool] = []

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        called_llm.append(True)
        yield "그래."

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        read.append(text)
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    ctx = CallContext(style="gentle", history=history or [])
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona=persona
    )
    call = Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60)
    return call, read, called_llm


def test_farewell_speaks_a_fixed_line_and_does_not_call_the_llm() -> None:
    call, read, called_llm = make_ticket_call()
    asyncio.run(call._farewell("이제 끊을게"))
    assert read == [FAREWELL_KO[service_time_slot(call)]]
    assert called_llm == []
    assert call._farewell_pending is True
    assert call.history[-2] == ChatTurn(role="user", content="이제 끊을게")
    assert call.history[-1].role == "assistant"


def service_time_slot(call: Call) -> str:
    from app.calls.service import _now, _time_slot

    return _time_slot(_now().hour)


def test_farewell_ends_the_call_even_if_synthesis_fails() -> None:
    call, _, _ = make_ticket_call()

    async def broken_speak(*args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        raise RuntimeError("synthesis down")
        yield b""

    call.deps = replace(call.deps, speak=broken_speak)
    asyncio.run(call._farewell("이제 끊을게"))
    assert call._farewell_pending is True


def test_should_end_on_true_for_a_plain_farewell() -> None:
    call, _, _ = make_ticket_call()
    assert call._should_end_on("이제 끊을게") is True


@pytest.mark.parametrize(
    "setup",
    [
        lambda call: setattr(call, "_crisis", True),
        lambda call: call._untold.append("some result"),
    ],
)
def test_should_end_on_false_when_safety_or_pending_results_block_it(setup: Any) -> None:
    call, _, _ = make_ticket_call()
    setup(call)
    assert call._should_end_on("이제 끊을게") is False


def test_should_end_on_false_when_danger_signal_is_present() -> None:
    call, _, _ = make_ticket_call(
        history=[ChatTurn(role="user", content="집에서 불이 났어")],
    )
    assert call._should_end_on("이제 끊을게") is False


def test_should_end_on_false_for_empty_text() -> None:
    call, _, _ = make_ticket_call()
    assert call._should_end_on("   ") is False


def test_start_dispatches_farewell_text_to_farewell_not_a_turn() -> None:
    call, read = make_call(["안 쓰일 답"], persona=None)

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            call.group = group
            call._start("이제 끊을게", 0.0)
            assert call.turn is not None
            await call.turn

    asyncio.run(run())
    assert call._farewell_pending is True
    assert read == [FAREWELL_KO[service_time_slot(call)]]


def test_start_dispatches_normal_text_to_a_turn_when_not_a_farewell() -> None:
    call, read = make_call(["그래, 알겠어."], persona=None)

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            call.group = group
            call._start("오늘 뭐 먹지", 0.0)
            assert call.turn is not None
            await call.turn

    asyncio.run(run())
    assert call._farewell_pending is False
    assert read == ["그래, 알겠어."]
