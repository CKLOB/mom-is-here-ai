"""통화에서 짧게 주고받는 규칙(#131)이 조립된 프롬프트에 들어가고, 위험하면 빠지는지 본다."""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

import httpx
import pytest
from anthropic.types import MessageParam
from pydantic import SecretStr

from app.calls import service
from app.calls.router import get_call_deps
from app.calls.schemas import CallContext
from app.calls.service import (
    DAD_TURN_RULE,
    DANGER_RETRY,
    DANGER_RULE,
    MOM_TURN_RULE,
    SHORT_TURN_RULE,
    Call,
    CallDeps,
    has_danger,
)
from app.calls.speech_text import to_speech
from app.calls.ticket import CallTicket
from app.chat import service as chat
from app.chat.schemas import ChatRequest, ChatTurn, CustomPersona
from app.config import Settings
from app.errors import ProblemError
from app.language import Language


class _Socket:
    async def send_bytes(self, data: bytes) -> None: ...

    async def send_text(self, data: str) -> None: ...


def systems(
    *texts: str,
    language: Language = "ko",
    persona: str | None = "mom",
    custom: bool = False,
    dad_voice: str | None = None,
    past: Sequence[ChatTurn] = (),
    answer: str = "OK.",
) -> list[str]:
    """한 통화에서 texts를 차례로 말했을 때 턴마다 LLM에 간 시스템 프롬프트."""
    seen: list[str] = []

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        seen.append(system)
        yield answer

    async def speak(*args: Any) -> AsyncIterator[bytes]:
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": dad_voice},
    )
    ctx = CallContext(
        style="thorough",
        history=list(past),
        custom_persona=CustomPersona(name="순자", relation_label="할머니") if custom else None,
    )
    claims = {"sub": "u", "sid": "s", "ctx_hash": "0" * 64, "exp": 0, "jti": "j"}
    ticket = CallTicket.model_validate({**claims, "language": language, "persona": persona})
    call = Call(cast(Any, _Socket()), ctx, ticket, deps, 60)

    async def talk() -> None:
        for text in texts:
            await call._turn(text, 0.0)

    asyncio.run(talk())
    return seen


NORMAL: dict[Language, str] = {
    "ko": "김치찌개 어떻게 끓여?",
    "en": "How do I make kimchi stew?",
    "ja": "カレーの作り方教えて",
}
DANGER: dict[Language, str] = {
    "ko": "집에 왔는데 가스 냄새가 나",
    "en": "I smell gas in the kitchen",
    "ja": "台所でガスの臭いがする",
}


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
@pytest.mark.parametrize(
    "who",
    [
        {"persona": "mom"},
        {"persona": "dad"},
        {"custom": True},
        {"persona": None},
    ],
    ids=["mom", "dad", "custom", "none"],
)
def test_short_rule_only_until_danger_appears(language: Language, who: dict[str, Any]) -> None:
    # 기본 엄마·아빠(한국어)만 SHORT_TURN_RULE 대신 MOM_TURN_RULE·DAD_TURN_RULE을 쓴다
    # (#278, #281)
    persona = who.get("persona")
    if language != "ko":
        short_rule = SHORT_TURN_RULE
    elif persona == "mom":
        short_rule = MOM_TURN_RULE
    elif persona == "dad":
        short_rule = DAD_TURN_RULE
    else:
        short_rule = SHORT_TURN_RULE
    normal, danger, after = systems(
        NORMAL[language], DANGER[language], NORMAL[language], language=language, **who
    )
    assert short_rule in normal and DANGER_RULE not in normal
    for system in (danger, after):
        assert short_rule not in system and DANGER_RULE in system
    for system in (normal, danger, after):
        assert service.CALL_RULE in system
        rule = short_rule if system is normal else DANGER_RULE
        assert system.index(rule) < system.index(service.CALL_SCOPE_RULE)
        assert "실제 부모인 척하지 않는다" in system and "119·109·112" in system


def test_answer_rule_stays_last_of_the_rules() -> None:
    for system in systems(NORMAL["ko"], DANGER["ko"]):
        assert system.index(service.CALL_SCOPE_RULE) < system.index(service.ANSWER_RULE)
        assert system.split(service.ANSWER_RULE)[1].strip().startswith("방금 전화를 받으며")


def leak_call(
    *replies: str | Exception, language: Language = "ko", persona: str = "mom", dad_voice: str = ""
) -> tuple[Call, list[str], list[str]]:
    """replies를 차례로 답하는 통화와, LLM에 간 시스템 프롬프트, 소리 내어 읽은 문장."""
    left, seen, read = iter(replies), list[str](), list[str]()

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        seen.append(system)
        said = next(left)
        if isinstance(said, Exception):
            raise said
        yield said

    async def speak(text: str, *args: Any) -> AsyncIterator[bytes]:
        read.append(text)
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": dad_voice},
    )
    claims = {"sub": "u", "sid": "s", "ctx_hash": "0" * 64, "exp": 0, "jti": "j"}
    ticket = CallTicket.model_validate({**claims, "language": language, "persona": persona})
    return Call(cast(Any, _Socket()), CallContext(style="gentle"), ticket, deps, 60), seen, read


# DANGER_RULE의 낱말을 거의 그대로 쓴, 말해야 하는 안전 안내
SAFETY_LINES = [
    "가장 먼저 할 행동은 대피야.",
    "불·가스·부상·응급은 119에 전화해.",
    "하면 안 되는 행동만 조심해.",
]


def batched(sentences: Sequence[str]) -> list[str]:
    """say()/flush()가 문장을 묶는 방식 그대로 묶는다: 쌓인 글자(공백·부호 제외)가
    _TTS_BATCH_MIN_LETTERS(첫 묶음은 _TTS_FIRST_BATCH_MIN_LETTERS) 이상이면 그 묶음을 내보내고,
    마지막 남은 묶음은 길이와 상관없이 내보낸다."""
    groups: list[str] = []
    batch = ""
    for sentence in sentences:
        batch = f"{batch} {sentence}" if batch else sentence
        least = service._TTS_BATCH_MIN_LETTERS if groups else service._TTS_FIRST_BATCH_MIN_LETTERS
        if service._speakable_length(batch) >= least:
            groups.append(batch)
            batch = ""
    if batch:
        groups.append(batch)
    return groups


def test_danger_answer_close_to_danger_rule_is_spoken() -> None:
    # corpus에 DANGER_RULE이 들어가면 실제로 걸리는 문장이어야 이 검사가 뜻이 있다
    assert any(service.clean_or_none(line, DANGER_RULE) is None for line in SAFETY_LINES)
    call, seen, read = leak_call(" ".join(SAFETY_LINES))
    asyncio.run(call._turn(DANGER["ko"], 0.0))
    assert read == [to_speech(group) for group in batched(SAFETY_LINES)] and len(seen) == 1


def test_regenerated_danger_answer_keeps_danger_rule_and_is_spoken() -> None:
    call, seen, read = leak_call(DANGER_RULE, " ".join(SAFETY_LINES))
    asyncio.run(call._turn(DANGER["ko"], 0.0))
    assert len(seen) == 2 and seen[0] == seen[1]
    assert DANGER_RULE in seen[1] and SHORT_TURN_RULE not in seen[1]
    assert read == [to_speech(group) for group in batched(SAFETY_LINES)]


def test_leaked_short_rule_is_dropped_and_regenerated_with_the_same_rule() -> None:
    # leak_call 기본 persona는 "mom"이라 MOM_TURN_RULE이 쓰인다(#278). 두 규칙이 겹치는 문구로
    # 본다
    leaked = "재료나 상황을 먼저 묻지 않는다."
    assert leaked in SHORT_TURN_RULE and leaked in MOM_TURN_RULE
    call, seen, read = leak_call(leaked, "김치부터 볶아.")
    asyncio.run(call._turn(NORMAL["ko"], 0.0))
    assert len(seen) == 2 and seen[0] == seen[1] and MOM_TURN_RULE in seen[1]
    assert read == ["김치부터 볶아."]


def test_no_other_call_rule_limits_length_in_danger() -> None:
    """길이 지시가 CALL_RULE에 남아 있으면 위험한 턴에도 답이 줄어든다."""
    assert "문장" not in service.CALL_RULE and "짧은" not in service.CALL_RULE


def test_danger_does_not_expire_when_history_sent_to_llm_is_cut() -> None:
    seen = systems(DANGER["ko"], *["응"] * 12)
    assert all(SHORT_TURN_RULE not in system for system in seen)


def test_danger_in_past_chat_also_lifts_short_rule() -> None:
    past = [ChatTurn(role="user", content=DANGER["ko"])]
    assert SHORT_TURN_RULE not in systems("어떡하지?", past=past)[0]


def test_hotline_in_ai_answer_keeps_next_turn_long() -> None:
    """낱말로 못 잡은 위험도 모델이 알아채고 119를 말했으면 다음 턴부터 길이 규칙을 뺀다."""
    # systems 기본 persona는 "mom"이라 MOM_TURN_RULE이 쓰인다(#278)
    first, second = systems("몸이 좀 이상해", "응 그래", answer="바로 119에 전화해.")
    assert MOM_TURN_RULE in first and MOM_TURN_RULE not in second and SHORT_TURN_RULE not in second


def test_check_in_gets_neither_rule() -> None:
    """먼저 거는 안부의 길이는 CHECK_IN_RULE이 정한다. 위험 안내로 시작하지도 않는다."""
    past = [ChatTurn(role="user", content=DANGER["ko"])]
    assert "한두 문장" in service.CHECK_IN_RULE
    for history in ([], past):
        assert service.turn_rule([], history, check_in=True) == ""


def test_chat_prompt_is_unchanged() -> None:
    req = ChatRequest(message=NORMAL["ko"], style="gentle")
    system = chat.prompt(req, None).system
    assert SHORT_TURN_RULE not in system and DANGER_RULE not in system


@pytest.mark.parametrize(
    "text",
    [
        "가스 새는 것 같아",
        "가스불 켜 놓고 나왔어",
        "일산화탄소 경보기가 울려",
        "냄비에 불이 났어",
        "프라이팬에 불 붙었어",
        "콘센트에서 연기가 나",
        "어디서 타는 냄새가 나",
        "콘센트에 물이 들어갔어",
        "멀티탭 만졌는데 감전된 것 같아",
        "아빠가 가슴이 너무 아프대",
        "가슴이 조여 와",
        "숨을 못 쉬겠어",
        "숨이 차",
        "동생이 쓰러졌어",
        "할머니가 의식이 없어",
        "아기가 건전지를 삼켰어",
        "세제를 마셨어",
        "약을 한꺼번에 먹었어",
        "떡이 목에 걸렸어",
        "끓는 물에 데었어",
        "피가 안 멈춰",
        "죽고 싶어",
        "그냥 사라지고 싶어",
        "살기 싫어",
        "남자친구가 자꾸 때려",
        "아빠한테 맞았어",
        "누가 나를 따라와",
        "락스랑 식초 섞어도 돼?",
        "식초에 락스 조금 넣으면 더 잘 닦여?",
        "I smell gas",
        "There's a gas leak",
        "The pan is on fire",
        "Smoke is coming out of the outlet",
        "I got an electric shock",
        "My chest hurts",
        "I can’t breathe",
        "He passed out",
        "My kid swallowed a battery",
        "Suicide keeps crossing my mind",
        "I don't want to live anymore",
        "My boyfriend hit me",
        "Can I mix bleach and vinegar?",
        "ガス漏れかも",
        "ガスくさい",
        "鍋から火が出た",
        "コンセントから煙が出てる",
        "感電したみたい",
        "胸が痛い",
        "息ができない",
        "母が倒れた",
        "子どもが電池を飲み込んだ",
        "もう消えたい",
        "彼氏に殴られた",
        "ハイターとお酢を混ぜてもいい？",
    ],
)
def test_danger_words(text: str) -> None:
    assert has_danger([ChatTurn(role="user", content=text)])


@pytest.mark.parametrize(
    "text",
    [
        "가스레인지 기름때 어떻게 지워?",
        "불 조절은 어떻게 해?",
        "이불 나눠서 빨아야 돼?",
        "방 불이 나갔어",
        "약속이 연기됐어",
        "욕실 곰팡이 락스로 지워도 돼?",
        "식초로 물때 지워져?",
        "감기약 먹었어",
        "커피 계속 마셔도 돼?",
        "멍 때리고 있었어",
        "때려치우고 싶어",
        "비 맞았어",
        "손목 아파",
        "빨래 어떻게 해?",
        "I got fired today",
        "How do I clean a gas stove?",
        "Can I use bleach on mold?",
        "ガスコンロの掃除どうするの？",
        "お酢で水垢落ちる？",
        "コーヒー飲んじゃった",
    ],
)
def test_ordinary_words_keep_short_rule(text: str) -> None:
    assert not has_danger([ChatTurn(role="user", content=text)])


def test_chemical_mix_is_found_across_turns_and_roles() -> None:
    bleach = ChatTurn(role="assistant", content="락스를 물에 묽게 타서 뿌려. 식초랑은 섞지 마.")
    assert not has_danger([bleach, ChatTurn(role="user", content="뿌렸어. 그다음은?")])
    assert has_danger([bleach, ChatTurn(role="user", content="식초도 뿌려도 돼?")])


BUSY = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)
LEAK = "<rule>"


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
@pytest.mark.parametrize("who", [{}, {"persona": "dad", "dad_voice": "austin"}], ids=["mom", "dad"])
@pytest.mark.parametrize("reply", [BUSY, ""], ids=["failed", "empty"])
def test_failed_danger_answer_becomes_fixed_safety_line(
    language: Language, who: dict[str, str], reply: str | Exception
) -> None:
    call, _, read = leak_call(reply, language=language, **who)
    asyncio.run(call._turn(DANGER[language], 0.0))
    expected = to_speech(DANGER_RETRY[language]) if language == "ko" else DANGER_RETRY[language]
    assert read == [expected]


def test_twice_leaked_danger_answer_becomes_fixed_safety_line() -> None:
    call, seen, read = leak_call(LEAK, LEAK)
    asyncio.run(call._turn(DANGER["ko"], 0.0))
    assert len(seen) == 2 and read == [to_speech(DANGER_RETRY["ko"])]


def test_failure_without_danger_still_asks_to_repeat() -> None:
    for replies in ([BUSY], [""], [LEAK, LEAK]):
        call, _, read = leak_call(*replies)
        asyncio.run(call._turn(NORMAL["ko"], 0.0))
        assert read == [service.RETRY["ko"]]


@pytest.mark.parametrize(
    ("before", "error"),
    [
        (service.MAX_REPLY_FAILURES - 1, BUSY),
        (0, ProblemError(503, "UPSTREAM_QUOTA_EXHAUSTED", "x")),
    ],
    ids=["limit", "not-retryable"],
)
def test_safety_line_is_said_before_failure_ends_the_call(before: int, error: ProblemError) -> None:
    call, _, read = leak_call(error, error)
    call.reply_failures = before
    with pytest.raises(ProblemError) as raised:
        asyncio.run(call._turn(DANGER["ko"], 0.0))
    assert raised.value is error and read == [to_speech(DANGER_RETRY["ko"])]

    call, _, read = leak_call(error)
    call.reply_failures = before
    with pytest.raises(ProblemError):
        asyncio.run(call._turn(NORMAL["ko"], 0.0))
    assert read == []


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_safety_line_has_every_number_and_passes_guard(language: Language) -> None:
    line = DANGER_RETRY[language]
    assert all(number in line for number in ("119", "112", "109"))
    assert not chat.blocked(line, language=language)
    assert not service._SEXUAL[language].search(line)
    assert line in service.CACHEABLE_FIXED_TEXTS


def test_call_leaves_room_for_reasoning_before_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """운영 모델은 답 앞에 추론을 섞는다. 상한이 300이면 추론만 하다 끊겨 답이 비었다."""
    answer = "밖으로 나가서 119에 전화해."
    limits: list[int] = []

    def hub(request: httpx.Request) -> httpx.Response:
        limits.append(json.loads(request.content)["max_tokens"])
        # 추론에 1000토큰을 쓰는 모델. 상한이 그보다 작으면 추론이 닫히지 않은 채 끝난다
        text = f"<think>생각</think>{answer}" if limits[-1] > 1000 else "<think>생각"
        chunk = json.dumps({"choices": [{"delta": {"content": text}}]})
        return httpx.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n")

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(**{**kw, "transport": httpx.MockTransport(hub)})
    )
    settings = Settings(
        service_token=SecretStr("t"), llm_provider="ai_hub", ai_hub_api_key=SecretStr("k")
    )

    async def ask() -> str:
        async for deps in get_call_deps(settings):
            return "".join([c async for c in deps.reply("s", [{"role": "user", "content": "q"}])])
        return ""

    assert asyncio.run(ask()) == answer
    assert len(limits) == 1
