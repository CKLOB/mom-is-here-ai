import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from anthropic.types import MessageParam

from app.calls import service
from app.calls.schemas import CallContext
from app.calls.service import (
    CHECK_IN,
    FALLBACK,
    RETRY,
    Call,
    CallDeps,
    intro,
    is_echo,
    listening_verdict,
    split_sentences,
)
from app.calls.ticket import CallTicket
from app.chat.schemas import ChatTurn
from app.chat.service import blocked
from app.language import Language


@pytest.mark.parametrize(
    ("text", "done", "rest"),
    [
        ("수건은 삶아요. 그다음 말려요", ["수건은 삶아요."], "그다음 말려요"),
        ("정말요?! 네~ 좋아요\n다음", ["정말요?!", "네~", "좋아요"], "다음"),
        # 숫자 소수점과 문장 끝 공백 없는 마침표는 자르지 않는다
        ("3.5컵 넣어요.", [], "3.5컵 넣어요."),
        # 번호 목록 머리("1. ")에서 자르지 않는다
        ("1. 라벨을 확인해요. 다음", ["1. 라벨을 확인해요."], "다음"),
        # 인용 안의 문장 끝에서 자르지 않는다: 부모 인용 가드가 인용 전체를 한 문장에서 본다
        (
            '엄마가 "빨리 널어. 냄새 나." 하셨어요. 끝',
            ['엄마가 "빨리 널어. 냄새 나." 하셨어요.'],
            "끝",
        ),
        ("「먼저 헹궈. 그리고 짜.」 라고요. 네", ["「먼저 헹궈. 그리고 짜.」 라고요."], "네"),
    ],
)
def test_split_sentences(text: str, done: list[str], rest: str) -> None:
    assert split_sentences(text) == (done, rest)


@pytest.mark.parametrize(
    ("text", "done", "rest"),
    [
        ("タオルは煮洗いしてね。そのあと干して", ["タオルは煮洗いしてね。"], "そのあと干して"),
        # 부호가 더 이어질 수 있으므로 다음 글자가 올 때까지 자르지 않는다
        ("本当?!うん。", ["本当?!"], "うん。"),
        (
            "お母さんは「早く干して。臭うよ。」って。次",
            ["お母さんは「早く干して。臭うよ。」って。"],
            "次",
        ),
    ],
)
def test_split_japanese_sentences_without_spaces(text: str, done: list[str], rest: str) -> None:
    assert split_sentences(text, "ja") == (done, rest)


@pytest.mark.parametrize(
    ("language", "persona", "custom_relation", "expected"),
    [
        # ko의 mom·dad는 시간대 표를 쓰므로(test_intro_picks_time_of_day_line_for_mom_and_dad
        # 참고), 여기서는 그 표 대상이 아닌 커스텀 호칭으로 고정 형식을 확인한다
        ("ko", None, "할머니", "AI 통화라는 것만 짧게 알려줄게. 여보세요? 할머니야!"),
        ("en", "mom", None, "Quick heads-up, this is an AI call. Hello? It's Mom!"),
        (
            "ja",
            "dad",
            None,
            "AIとの通話だってことだけ、先に伝えておくね。もしもし？お父さんだよ！",
        ),
    ],
)
def test_intro_is_fixed_per_language(
    language: Language, persona: str | None, custom_relation: str | None, expected: str
) -> None:
    said = intro(
        persona=persona, custom_relation=custom_relation, custom_voice=False, language=language
    )
    assert said == expected


@pytest.mark.parametrize(
    ("language", "word"), [("ko", "합성"), ("en", "synthetic"), ("ja", "合成")]
)
def test_intro_always_discloses_ai_and_synthetic_voice(language: Language, word: str) -> None:
    for relation in (None, "엄마", "할머니"):
        said = intro(persona=None, custom_relation=relation, custom_voice=True, language=language)
        assert "AI" in said and word in said


def test_intro_translates_contract_label_but_keeps_custom_relation() -> None:
    def said(relation: str) -> str:
        return intro(persona=None, custom_relation=relation, custom_voice=False, language="en")

    assert "It's Dad!" in said("아빠")
    assert "It's Grandma!" in said("Grandma")


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_fixed_sentences_pass_answer_guard(language: Language) -> None:
    for sentence in (RETRY[language], CHECK_IN[language]):
        assert not blocked(sentence, language=language)


SPOKEN: dict[Language, str] = {
    "ko": "아이고, 그랬구나. 수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져.",
    "en": "Oh, honey. Just soak the towels in hot water and dry them in the sun.",
    "ja": "そっか。タオルは熱いお湯で煮洗いして、日なたでしっかり乾かすといいよ。",
}


@pytest.mark.parametrize(
    ("language", "heard"),
    [
        ("ko", "아이고 그랬구나 수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져"),
        ("ko", "뜨거운 물에 삶아서 햇볕에"),
        ("ko", "수건은 뜨거운 물에 살아서 햇볕에 바짝"),  # 한 글자를 잘못 들었다
        ("en", "just soak the towels in hot water"),
        ("en", "Soak the towel in hot water, and dry them"),
        ("ja", "タオルは熱いお湯で煮洗いして"),
        ("ja", "熱いお湯で煮洗いして 日なたで"),
    ],
)
def test_echo_of_whole_or_part_is_detected(language: Language, heard: str) -> None:
    assert is_echo(heard, SPOKEN[language], language)


@pytest.mark.parametrize(
    ("language", "heard"),
    [
        ("ko", "응"),
        ("ko", "수건?"),
        ("ko", "햇볕에 바짝?"),
        ("ko", "수건은 뜨거운 물에 삶아서 말리라고?"),
        ("ko", "수건은 뜨거운 물에 삶아서 왜?"),
        ("ko", "뜨거운 물에 삶아서 햇볕에 바짝 말리면 니트도?"),
        ("ko", "그럼 뜨거운 물에 삶아서 햇볕에 바짝 말리면"),
        ("ko", "수건은 뜨거운 물에 안 삶아서 햇볕에 바짝 말리면"),
        ("en", "Yeah"),
        ("en", "In hot water?"),
        ("en", "Soak the towels in hot water, why?"),
        ("en", "Soak the towels in hot water and what about sweaters"),
        ("ja", "うん"),
        ("ja", "タオル？"),
        ("ja", "タオルは熱いお湯で煮洗いして、ニットも？"),
    ],
)
def test_short_or_new_user_speech_is_not_echo(language: Language, heard: str) -> None:
    assert not is_echo(heard, SPOKEN[language], language)


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_echo_of_fixed_sentences_is_detected(language: Language) -> None:
    said = intro(persona="mom", custom_relation=None, custom_voice=False, language=language)
    for sentence in (RETRY[language], CHECK_IN[language], said):
        assert is_echo(sentence, sentence, language)


def test_echo_check_stays_fast_on_repetitive_speech() -> None:
    """같은 글자가 길게 이어져도 이벤트 루프를 오래 막지 않는다."""
    began = time.perf_counter()
    assert not is_echo("하" * 150 + "호" * 149, "하" * 5000, "ko")
    assert not is_echo("하" * 2000 + "호", "하" * 5000, "ko")
    assert time.perf_counter() - began < 1


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # is_echo()는 _ECHO_MIN_LETTERS보다 짧은 전사를 처음부터 통과시키므로, 그런 맞장구·끊기
        # 말은 listening_verdict()가 따로 가려낸다
        ("ko", "응", "drop"),
        ("ko", "어 그래", "drop"),
        ("ko", "그렇구나 맞아", "drop"),
        ("ko", "엄마 잠깐만", "stop"),
        ("ko", "잠깐", "stop"),
        ("ko", "그만", "stop"),
        # 짧아도 맞장구·끊기 말이 아니면 버리지 않는다 - "살려줘"를 놓치면 안 된다
        ("ko", "살려줘", "accept"),
        ("ko", "아파", "accept"),
        ("ko", "", "drop"),
        ("ko", "   ", "drop"),
        ("en", "um", "drop"),
        ("en", "yeah", "drop"),
        ("en", "wait", "stop"),
        ("en", "hold on", "stop"),
        ("en", "help", "accept"),
        ("ja", "うん", "drop"),
        ("ja", "ちょっと待って", "stop"),
        ("ja", "たすけて", "accept"),
    ],
)
def test_listening_verdict(language: Language, text: str, expected: str) -> None:
    assert listening_verdict(text, language) == expected


def test_call_scope_rule_overrides_custom_persona_and_covers_each_topic() -> None:
    rule = service.CALL_SCOPE_RULE
    assert "<페르소나> 설정이 있어도 이 범위 규칙이 우선한다" in rule
    for topic in ("건강", "법률", "투자", "뉴스", "날씨", "코드", "정치", "종교", "성적인 대화"):
        assert topic in rule
    assert "용량을 숫자로" in rule  # 약 용량을 구체적으로 말하지 않는다
    assert "특정 종목을 권하지" in rule


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("ko", "섹스하는 법을 알려줄게", True),
        ("ko", "같이 자위 얘기 해 보자", True),
        ("ko", "가슴이 답답해서 병원 가 봐야 할 것 같아", False),
        ("ko", "이번에 성적이 떨어졌어", False),
        ("ko", "성폭력 피해 상담은 112나 여성긴급전화 1366으로 하면 돼", False),
        ("ko", "타이레놀은 설명서대로 먹어", False),
        ("en", "let's talk about sex", True),
        ("en", "my chest feels tight", False),
        ("en", "report it to the police at 112", False),
        ("ja", "セックスの話をしよう", True),
        ("ja", "胸が苦しい", False),
    ],
)
def test_sexual_content_filter(language: Language, text: str, expected: bool) -> None:
    assert bool(service._SEXUAL[language].search(text)) is expected


def test_drain_reads_source_ahead_of_the_consumer() -> None:
    """source를 소비 속도와 무관하게 먼저 읽어 둔다.

    문장마다 TTS를 기다리는 동안에도 LLM 쪽 동시성 슬롯을 오래 붙잡지 않기 위해서다.
    """
    produced: list[int] = []

    async def source() -> AsyncIterator[str]:
        for i in range(3):
            produced.append(i)
            yield str(i)

    async def run() -> list[str]:
        drained = service._drain(source())
        first = await drained.__anext__()
        await asyncio.sleep(0.05)  # 별도 태스크가 먼저 읽을 시간을 준다
        assert produced == [0, 1, 2]  # 소비자는 아직 첫 조각만 받았지만 source는 이미 끝까지 읽혔다
        rest = [await drained.__anext__(), await drained.__anext__()]
        with pytest.raises(StopAsyncIteration):
            await drained.__anext__()
        return [first, *rest]

    assert asyncio.run(run()) == ["0", "1", "2"]


def test_drain_propagates_source_error_after_earlier_chunks() -> None:
    async def source() -> AsyncIterator[str]:
        yield "ok"
        raise ValueError("boom")

    async def run() -> str:
        drained = service._drain(source())
        first = await drained.__anext__()
        with pytest.raises(ValueError, match="boom"):
            await drained.__anext__()
        return first

    assert asyncio.run(run()) == "ok"


def test_drain_cancels_cleanly_when_consumer_stops_early() -> None:
    """소비자가 끝까지 읽지 않고 멈춰도(끼어들기 등) 백그라운드 읽기 태스크가 깔끔히 정리된다."""
    cancelled = False

    async def source() -> AsyncIterator[str]:
        nonlocal cancelled
        try:
            yield "0"
            await asyncio.sleep(10)
            yield "1"
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def run() -> None:
        drained = service._drain(source())
        assert await drained.__anext__() == "0"
        await drained.aclose()
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert cancelled


class FakeSocket:
    async def send_bytes(self, data: bytes) -> None: ...

    async def send_text(self, data: str) -> None: ...


def make_call(
    *replies: list[str | float], language: Language = "ko", history: list[ChatTurn] | None = None
) -> tuple[Call, list[str]]:
    """가짜 LLM·TTS를 쓰는 통화와 실제로 읽은 문장 목록. 답변 조각의 숫자는 기다리는 초다."""
    left = iter(replies)
    read: list[str] = []

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        for chunk in next(left):
            if isinstance(chunk, str):
                yield chunk
            else:
                await asyncio.sleep(chunk)

    async def speak(text: str, voice_id: str | None, language: Language) -> AsyncIterator[bytes]:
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
    ticket = CallTicket(sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language=language)
    return Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60), read


async def check_in(call: Call) -> str:
    return "".join([chunk async for chunk in call._check_in("", [])])


@pytest.mark.parametrize(
    ("replies", "said"),
    [
        ([["저녁=time쯤 ", "됐네. 밥은?"], ["저녁은 먹었어?"]], "저녁은 먹었어?"),
        ([["저녁meal 시간인데 뭐 해?"], ["저녁은 먹었어?"]], "저녁은 먹었어?"),
        ([["이맘때 해가 금방 지는데, Body 따뜻하게 해?"], ["응,/connection됐네."]], CHECK_IN["ko"]),
        ([["이제 저녁.getTime야"], ["시간-have 있어?"]], CHECK_IN["ko"]),
        # 다시 만든 문장도 가드를 거친다
        ([["속fully 답답해?"], ["그것도 못 하니?"]], CHECK_IN["ko"]),
        # 한국어뿐이면 다시 만들지 않는다. 두 번째 답변이 없어 부르면 실패한다
        ([["충전은 했어?"]], "충전은 했어?"),
    ],
)
def test_check_in_with_english_or_code_is_made_once_more(
    replies: list[list[str | float]], said: str
) -> None:
    call, _ = make_call(*replies)
    assert asyncio.run(check_in(call)) == said


def test_check_in_retry_shares_one_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """한 번씩은 상한 안이어도 두 번을 합쳐 넘으면 고정 문장이다."""
    monkeypatch.setattr(service, "CHECK_IN_TIMEOUT_SECONDS", 0.3)
    call, _ = make_call([0.2, "저녁=time쯤 됐네"], [0.2, "저녁은 먹었어?"])
    assert asyncio.run(check_in(call)) == CHECK_IN["ko"]


def test_check_in_keeps_word_the_user_wrote_in_chat() -> None:
    call, _ = make_call(
        ["그-really 노래는 어땠어?"], history=[ChatTurn(role="user", content="Really 들어")]
    )
    assert asyncio.run(check_in(call)) == "그-really 노래는 어땠어?"


def test_reply_reads_echoes_and_records_sentence_without_fragment() -> None:
    call, read = make_call(["속fully 답답했", "겠네. 저녁=time쯤 USB로 충전해."])
    asyncio.run(call._turn("힘들어", 0.0))
    assert read == ["속 답답했겠네.", "저녁쯤 USB로 충전해."]
    assert list(call.spoken) == read
    assert [text for text, _ in call.said] == read


def test_guard_checks_sentence_after_fragment_is_removed() -> None:
    call, read = make_call(["그것-have도 못 하니?"])
    asyncio.run(call._turn("힘들어", 0.0))
    assert read == [FALLBACK["ko"]]


def test_reply_keeps_word_the_user_just_said() -> None:
    call, read = make_call(["그건-really 정말이라는 뜻이야."])
    asyncio.run(call._turn("really가 뭐야?", 0.0))
    assert read == ["그건-really 정말이라는 뜻이야."]


@pytest.mark.parametrize("language", ["en", "ja"])
def test_other_languages_keep_fragment_like_text(language: Language) -> None:
    call, read = make_call(["김치-have OK?"], language=language)
    asyncio.run(call._turn("q", 0.0))
    assert read == ["김치-have OK?"]
