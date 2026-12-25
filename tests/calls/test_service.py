import asyncio
import re
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal, cast

import pytest
from anthropic.types import MessageParam

from app.calls import relation_persona, service
from app.calls.schemas import CallContext
from app.calls.service import (
    CHECK_IN,
    FALLBACK,
    RETRY,
    SAFETY_LINES,
    Call,
    CallDeps,
    intro,
    is_echo,
    listening_verdict,
    split_sentences,
)
from app.calls.speech_text import to_speech
from app.calls.ticket import CallTicket
from app.chat.schemas import ChatTurn, CustomPersona, ParentProfile
from app.chat.service import blocked
from app.errors import ProblemError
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
        # ko의 mom·dad·형오빠·누나언니·할머니·할아버지는 시간대 표를 쓰므로(아래
        # test_intro_picks_time_of_day_line_for_new_relations 참고), 여기서는 그 표 대상이
        # 아닌 커스텀 호칭으로 고정 형식을 확인한다
        ("ko", None, "이모", "AI 통화라는 것만 짧게 알려줄게. 여보세요? 이모야!"),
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


@pytest.mark.parametrize(
    ("hour", "slot"), [(7, "morning"), (13, "day"), (19, "evening"), (23, "night")]
)
@pytest.mark.parametrize(
    ("relation", "line_by_slot"),
    [
        (
            "형",
            {
                "morning": "어, 일어났냐?",
                "day": "어, 뭐 하냐?",
                "evening": "어, 밥 먹었냐?",
                "night": "야, 아직 안 자냐?",
            },
        ),
        (
            "큰언니",
            {
                "morning": "여보세요? 일어났어?",
                "day": "어, 뭐 해?",
                "evening": "어, 저녁 먹었어?",
                "night": "뭐야, 아직 안 자?",
            },
        ),
        (
            "외할머니",
            {
                "morning": "아이고, 잘 잤어?",
                "day": "여보세요? 뭐 하고 있었어?",
                "evening": "여보세요? 저녁은 먹었고?",
                "night": "아이고, 여태 안 잤어?",
            },
        ),
        (
            "친할아버지",
            {
                "morning": "어, 그래. 잘 잤냐?",
                "day": "어, 그래. 별일 없지?",
                "evening": "어, 그래. 저녁은 먹었냐?",
                "night": "어, 그래. 아직 안 잤냐?",
            },
        ),
    ],
)
def test_intro_picks_time_of_day_line_for_new_relations(
    monkeypatch: pytest.MonkeyPatch,
    relation: str,
    line_by_slot: dict[str, str],
    hour: int,
    slot: str,
) -> None:
    monkeypatch.setattr(
        service, "_now", lambda: datetime(2026, 12, 24, hour, 0, tzinfo=service._KST)
    )
    said = intro(persona=None, custom_relation=relation, custom_voice=False, language="ko")
    assert said == f"AI 통화라는 것만 짧게 알려줄게. {line_by_slot[slot]}"


def test_intro_for_new_relations_does_not_use_vocative_fallback() -> None:
    """형오빠·누나언니·할머니·할아버지는 "여보세요? OO야!" 일반 인사 대신 시간대 인사를 쓴다."""
    for relation in ("오빠", "언니", "할머니", "할아버지"):
        said = intro(persona=None, custom_relation=relation, custom_voice=False, language="ko")
        assert f"{relation}야" not in said and f"{relation}아" not in said


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_fixed_sentences_pass_answer_guard(language: Language) -> None:
    for sentence in (RETRY[language], CHECK_IN[language]):
        assert not blocked(sentence, language=language)


def test_new_relation_first_lines_pass_impersonation_and_forbidden_expression_guard() -> None:
    """형오빠·누나언니·할머니·할아버지의 시간대별 첫인사는 사칭·금지 표현 검사에 걸리지
    않는다. LLM이 만드는 문장이 아니라 지금은 통과해도 상관없지만, 혹시 몰라 확인해 둔다."""
    for lines in relation_persona.FIRST_LINE_KO.values():
        for line in lines.values():
            assert not blocked(line, language="ko"), line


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


class FakeSocket:
    async def send_bytes(self, data: bytes) -> None: ...

    async def send_text(self, data: str) -> None: ...


def batched(sentences: list[str]) -> list[str]:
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


def make_call(
    *replies: list[str | float],
    language: Language = "ko",
    history: list[ChatTurn] | None = None,
    persona: Literal["mom", "dad"] | None = None,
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
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language=language, persona=persona
    )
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
    assert [text for text, _ in call.said] == ["속 답답했겠네.", "저녁쯤 USB로 충전해."]


@pytest.mark.parametrize(
    ("chunks", "said", "read"),
    [
        (["아니, 나는 AI야. ад", "ам"], "너 진짜 사람이야?", ["아니, 나는 AI야."]),
        (["아니, 나는 AI야. ", "адам. ", "밥은?"], "사람이야?", ["아니, 나는 AI야.", "밥은?"]),
        # 남는 말이 없으면 조용히 있지 않고 다시 말해 달라고 한다
        (["адам."], "뭐 해?", [RETRY["ko"]]),
        (["ありがとう."], "고마워가 일본어로 뭐야?", ["ありがとう."]),
        (["불이 나면 очень 119에 전화해."], "불나면?", ["불이 나면 119에 전화해."]),
    ],
)
def test_reply_does_not_read_separate_foreign_word(
    chunks: list[str | float], said: str, read: list[str]
) -> None:
    call, spoken = make_call(chunks)
    asyncio.run(call._turn(said, 0.0))
    assert [text for text, _ in call.said] == read
    # 기록은 문장마다 남아도, 합성은 묶여서 나가므로 TTS 호출 수는 더 적을 수 있다
    assert len(spoken) == len(batched(read))


@pytest.mark.parametrize(
    ("chunks", "read"),
    [
        # 첫 문장은 기다리지 않고, 그 뒤 짧은 문장은 묶는다. 세 번째 문장은 길이 제한(#276,
        # 문장 두 개까지)에 걸려 만들지도 말하지도 않는다
        (
            ["찬물에 먼저 담가 둬. ", "소금을 조금 넣어. ", "이따 헹궈."],
            ["찬물에 먼저 담가 둬.", "소금을 조금 넣어."],
        ),
        # 혼자 읽으면 뒷말 전에 소리가 비는 짧은 첫 문장은 다음 문장과 묶는다. "응."·"찬물에
        # 담가 둬."·"이따 헹궈."는 6자 이하라 문장 수에 안 들어가, 길이 제한(#276)에 걸리지
        # 않는다
        (
            ["응. ", "찬물에 담가 둬. ", "소금을 조금 넣어. ", "이따 헹궈."],
            ["응. 찬물에 담가 둬.", "소금을 조금 넣어. 이따 헹궈."],
        ),
        # 뒷 문장이 가드에 걸려도 말하는 내용과 순서는 같다
        (["찬물에 먼저 담가 둬. ", "네 탓이잖아. "], ["찬물에 먼저 담가 둬.", FALLBACK["ko"]]),
    ],
)
def test_only_first_batch_of_each_answer_is_spoken_early(
    chunks: list[str | float], read: list[str]
) -> None:
    call, spoken = make_call(chunks, chunks)
    asyncio.run(call._turn("김치 국물이 묻었어", 0.0))
    assert spoken == read
    # 끼어들기 때 들은 말만 남기는 기록은 문장마다 재생이 끝나는 순서대로다
    ends = [end for _, end in call.said]
    assert " ".join(text for text, _ in call.said) == " ".join(read)
    assert ends == sorted(ends)
    # 다음 답변도 첫 묶음부터 다시 센다
    asyncio.run(call._turn("또 묻었어", 0.0))
    assert spoken == read * 2


def test_turn_latency_log_splits_stages_without_words(caplog: pytest.LogCaptureFixture) -> None:
    call, _ = make_call([0.05, "찬물에 ", 0.05, "먼저 담가 둬. ", "이따 헹궈."])
    with caplog.at_level("INFO", logger=service.__name__):
        asyncio.run(call._turn("김치 국물이 묻었어", time.perf_counter()))
    (line,) = [r.getMessage() for r in caplog.records if "통화 턴 지연" in r.getMessage()]
    found = re.fullmatch(
        r"통화 턴 지연 sid=s (\d+)ms 검색=(\d+) 첫글자=(\d+) 첫문장=(\d+) 합성시작=(\d+)"
        r" 대기=\d+ 버림=0",
        line,
    )
    assert found, line
    total, searched, first_chunk, first_sentence, synthesis = map(int, found.groups())
    assert searched + 40 <= first_chunk
    assert first_chunk + 40 <= first_sentence <= synthesis <= total


def test_guard_checks_sentence_after_fragment_is_removed() -> None:
    call, read = make_call(["그것-have도 못 하니?"])
    asyncio.run(call._turn("힘들어", 0.0))
    assert read == [FALLBACK["ko"]]


@pytest.mark.parametrize(
    ("language", "chunks", "said"),
    [
        ("ko", ["네 탓", "이 아니", "야. 좀 쉬자."], ["네 탓이 아니야.", "좀 쉬자."]),
        ("ko", ["네 탓이 아니야. ", "밥은 먹었어?"], ["네 탓이 아니야.", "밥은 먹었어?"]),
        ("ko", ["네 탓", "이 아니야?"], [FALLBACK["ko"]]),
        ("ko", ["네 탓이 아니면 ", "누구 탓이야."], [FALLBACK["ko"]]),
        ("ko", ["네 탓", "이잖아."], [FALLBACK["ko"]]),
        ("en", ["Don't think it's your", " fault."], ["Don't think it's your fault."]),
        ("ja", ["あなたのせい", "じゃないよ。"], ["あなたのせいじゃないよ。"]),
        ("ja", ["あなたのせい", "じゃないの？"], [FALLBACK["ja"]]),
    ],
)
def test_call_says_comfort_but_not_blame(
    language: Language, chunks: list[str | float], said: list[str]
) -> None:
    call, read = make_call(chunks, language=language)
    asyncio.run(call._turn("힘들어", 0.0))
    assert read == said


def test_reply_keeps_word_the_user_just_said() -> None:
    call, read = make_call(["그건-really 정말이라는 뜻이야."])
    asyncio.run(call._turn("really가 뭐야?", 0.0))
    assert read == ["그건-really 정말이라는 뜻이야."]


@pytest.mark.parametrize("language", ["en", "ja"])
def test_other_languages_keep_fragment_like_text(language: Language) -> None:
    call, read = make_call(["김치-have OK?"], language=language)
    asyncio.run(call._turn("q", 0.0))
    assert read == ["김치-have OK?"]


# 아빠 기본 음성(Austin). 패턴이 영숫자만 받아 하이픈 없이 쓴다
AUSTIN_ID = "AustinVoiceId"
CLONE_ID = "ClonedVoiceId"
FALLBACK_ID = "FallbackVoiceId"
PICKED_ID = "PickedVoiceId"


def make_persona_call(
    *,
    persona: Any = None,
    voice_id: str | None = None,
    voice_source: Any = None,
    persona_voices: dict[str, str | None] | None = None,
    persona_voice_fallbacks: dict[str, str | None] | None = None,
    custom_persona: CustomPersona | None = None,
    parent_profile: ParentProfile | None = None,
    fail_voice_ids: frozenset[str] = frozenset(),
) -> tuple[Call, list[tuple[str, str | None]]]:
    """음성·말투 선택과 대체 음성 전환을 보는 통화. fail_voice_ids로 합성은 그 음성 ID일 때만
    VOICE_NOT_FOUND를 한 번 던진다(그 뒤로는 바뀐 음성으로 성공한다)."""
    spoken: list[tuple[str, str | None]] = []
    failed: set[str] = set()

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        if voice_id in fail_voice_ids and voice_id not in failed:
            failed.add(voice_id)
            raise ProblemError(404, "VOICE_NOT_FOUND", "등록된 음색이 없습니다.")
        spoken.append((text, voice_id))
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=cast(Any, None),
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices=persona_voices or {},
        persona_voice_fallbacks=persona_voice_fallbacks or {},
    )
    ctx = CallContext(style="gentle", custom_persona=custom_persona, parent_profile=parent_profile)
    ticket = CallTicket(
        sub="u",
        sid="s",
        ctx_hash="0" * 64,
        exp=0,
        jti="j",
        language="ko",
        persona=persona,
        voice_id=voice_id,
        voice_source=voice_source,
    )
    return Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60), spoken


@pytest.mark.parametrize(
    ("persona", "voice_id", "custom_persona", "expected_voice"),
    [
        # 아빠 + 기본 음성(Austin)
        ("dad", None, None, AUSTIN_ID),
        # 아빠 + 사용자가 등록한 복제 음성(티켓 voice_id가 기본 음성보다 우선)
        ("dad", CLONE_ID, None, CLONE_ID),
        # 아빠 + 커스텀 페르소나여도 기본 음성은 그대로다
        ("dad", None, CustomPersona(name="아빠", relation_label="아빠"), AUSTIN_ID),
        ("mom", None, None, "MomVoiceId"),
    ],
)
def test_persona_voice_follows_ticket_and_defaults(
    persona: Any,
    voice_id: str | None,
    custom_persona: CustomPersona | None,
    expected_voice: str,
) -> None:
    call, _ = make_persona_call(
        persona=persona,
        voice_id=voice_id,
        persona_voices={"dad": AUSTIN_ID, "mom": "MomVoiceId"},
        custom_persona=custom_persona,
    )
    assert call.voice_id == expected_voice


def test_approved_speech_turns_off_preset_persona_rule() -> None:
    """부모가 승인한 말투가 있으면 정해 둔 엄마·아빠 말투 규칙과 섞지 않는다."""
    profile = ParentProfile.model_validate(
        {
            "label": "아빠",
            "expressionTraits": [{"id": "1", "text": "말끝이 짧다", "quotes": ["밥 먹었냐"]}],
        }
    )
    call, _ = make_persona_call(
        persona="dad", persona_voices={"dad": AUSTIN_ID}, parent_profile=profile
    )
    assert call._own_speech


def test_voice_fallback_keeps_call_alive() -> None:
    """기본 음성(Austin)이 VOICE_NOT_FOUND면 대체 음성으로 한 번 더 시도해 통화가 끊기지
    않는다."""
    call, spoken = make_persona_call(
        persona="dad",
        persona_voices={"dad": AUSTIN_ID},
        persona_voice_fallbacks={"dad": FALLBACK_ID},
        fail_voice_ids=frozenset({AUSTIN_ID}),
    )

    async def run() -> list[bytes]:
        return [chunk async for chunk in call._speak_safely("여보세요. 밥은 먹었어?")]

    pcm = asyncio.run(run())
    assert pcm == [b"\x00\x00"]
    assert spoken == [("여보세요. 밥은 먹었어?", FALLBACK_ID)]
    assert call.voice_id == FALLBACK_ID


def test_new_relation_voice_falls_back_to_persona_voice_without_dropping_the_call() -> None:
    """할아버지로 서버가 고른 기본 목소리(GrandpaSteady1)를 못 쓰게 되면, 복제 음색이 아니라
    사용자가 고른 기본 음성이라 통화가 끊기지 않고 아빠 기본 음성으로 이어진다 (mom-is-here-
    server#303)."""
    call, spoken = make_persona_call(
        persona="dad",
        voice_id="GrandpaSteady1",
        voice_source="default",
        persona_voices={"dad": AUSTIN_ID},
        custom_persona=CustomPersona(name="할아버지", relation_label="할아버지"),
        fail_voice_ids=frozenset({"GrandpaSteady1"}),
    )
    assert not call.ticket.cloned_voice

    async def run() -> list[bytes]:
        return [chunk async for chunk in call._speak_safely("어, 그래. 잘 잤냐?")]

    pcm = asyncio.run(run())
    assert pcm == [b"\x00\x00"]
    assert spoken == [("어, 그래. 잘 잤냐?", AUSTIN_ID)]
    assert call.voice_id == AUSTIN_ID


@pytest.mark.parametrize(
    ("persona_voices", "fallbacks", "failing", "expected"),
    [
        ({"dad": AUSTIN_ID}, {"dad": FALLBACK_ID}, {PICKED_ID}, AUSTIN_ID),
        ({"dad": AUSTIN_ID}, {"dad": FALLBACK_ID}, {PICKED_ID, AUSTIN_ID}, FALLBACK_ID),
        # 페르소나 음성을 정하지 않았으면 TTS_VOICE_ID(None)로 말한다
        ({}, {}, {PICKED_ID}, None),
    ],
)
def test_missing_picked_voice_falls_back_to_persona_voice(
    persona_voices: dict[str, str | None],
    fallbacks: dict[str, str | None],
    failing: set[str],
    expected: str | None,
) -> None:
    """고른 기본 음성이 제공자에서 사라져도 고르기 전 음성으로 통화를 이어간다."""
    call, spoken = make_persona_call(
        persona="dad",
        voice_id=PICKED_ID,
        voice_source="default",
        persona_voices=persona_voices,
        persona_voice_fallbacks=fallbacks,
        fail_voice_ids=frozenset(failing),
    )
    assert call.voice_id == PICKED_ID

    async def run() -> list[bytes]:
        return [chunk async for chunk in call._speak_safely("안녕")]

    assert asyncio.run(run()) == [b"\x00\x00"]
    assert spoken == [("안녕", expected)]
    assert call.voice_id == expected


def test_voice_without_fallback_raises_instead_of_silently_dropping() -> None:
    """복제 음색처럼 대체가 없는 경우에는 VOICE_NOT_FOUND가 그대로 올라간다."""
    call, _ = make_persona_call(
        persona="dad",
        voice_id=CLONE_ID,
        persona_voices={"dad": AUSTIN_ID},
        persona_voice_fallbacks={"dad": FALLBACK_ID},
        fail_voice_ids=frozenset({CLONE_ID}),
    )

    async def run() -> None:
        async for _ in call._speak_safely("안녕"):
            pass

    with pytest.raises(ProblemError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.code == "VOICE_NOT_FOUND"


def test_fallback_voice_is_kept_for_the_rest_of_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """한 번 대체 음성으로 바뀌면, 기본 음성이 다시 등록돼도 통화 끝까지 그 음성을 쓴다."""
    monkeypatch.setattr(asyncio, "sleep", cast(Any, lambda *_: _noop()))
    call, spoken = make_persona_call(
        persona="dad",
        persona_voices={"dad": AUSTIN_ID},
        persona_voice_fallbacks={"dad": FALLBACK_ID},
        fail_voice_ids=frozenset({AUSTIN_ID}),
    )

    async def run() -> None:
        async for _ in call._speak_safely("첫 문장."):
            pass
        async for _ in call._speak_safely("둘째 문장."):
            pass

    asyncio.run(run())
    assert [voice for _, voice in spoken] == [FALLBACK_ID, FALLBACK_ID]
    assert call.voice_id == FALLBACK_ID


async def _noop() -> None:
    return None


def test_synthesis_failure_retries_with_the_same_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """음성이 아니라 합성 자체가 실패하면(네트워크 오류 등) 음성을 바꾸지 않고 다시 시도한다."""
    monkeypatch.setattr(asyncio, "sleep", cast(Any, lambda *_: _noop()))
    tries = 0
    spoken: list[tuple[str, str | None]] = []

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        nonlocal tries
        tries += 1
        if tries == 1:
            raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)
        spoken.append((text, voice_id))
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=cast(Any, None),
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": AUSTIN_ID},
    )
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona="dad"
    )
    call = Call(cast(Any, FakeSocket()), CallContext(style="gentle"), ticket, deps, 60)

    async def run() -> None:
        async for _ in call._speak_safely("다시 해 보자."):
            pass

    asyncio.run(run())
    assert tries == 2
    assert spoken == [("다시 해 보자.", AUSTIN_ID)]
    assert call.voice_id == AUSTIN_ID  # 음성은 바뀌지 않았다


@pytest.mark.parametrize(
    ("voice_source", "missing", "expected"),
    [
        # 고른 음성이 없어 페르소나 음성으로 바꾼 뒤의 합성 실패는 바꾼 음성으로 다시 시도한다
        ("default", {PICKED_ID}, [PICKED_ID, AUSTIN_ID, AUSTIN_ID]),
        # 대체가 남아 있어도 합성 실패로는 음성을 바꾸지 않는다
        ("default", set[str](), [PICKED_ID, PICKED_ID]),
        ("cloned", set[str](), [PICKED_ID, PICKED_ID]),
    ],
)
def test_only_a_missing_voice_moves_to_the_next_fallback(
    monkeypatch: pytest.MonkeyPatch, voice_source: Any, missing: set[str], expected: list[str]
) -> None:
    """음성이 없으면 대체 목록의 다음 음성으로, 합성이 실패하면 같은 음성으로 다시 시도한다."""
    monkeypatch.setattr(asyncio, "sleep", cast(Any, lambda *_: _noop()))
    call, _ = make_persona_call(
        persona="dad",
        voice_id=PICKED_ID,
        voice_source=voice_source,
        persona_voices={"dad": AUSTIN_ID},
        persona_voice_fallbacks={"dad": FALLBACK_ID},
    )
    tried: list[str | None] = []
    failed = False

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        nonlocal failed
        tried.append(voice_id)
        if voice_id in missing:
            raise ProblemError(404, "VOICE_NOT_FOUND", "x")
        if not failed:
            failed = True
            raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)
        yield b"\x00\x00"

    call.deps = replace(call.deps, speak=speak)

    async def run() -> list[bytes]:
        return [chunk async for chunk in call._speak_safely("안녕")]

    assert asyncio.run(run()) == [b"\x00\x00"]
    assert tried == expected
    assert call.voice_id == expected[-1]


def test_partial_failure_is_not_retried_to_avoid_duplicate_audio() -> None:
    """이미 일부 조각을 들려준 뒤 실패하면 다시 부르지 않는다 - 다시 부르면 들은 부분이
    겹쳐 나간다."""
    tries = 0

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        nonlocal tries
        tries += 1
        yield b"\x00\x00"
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=cast(Any, None),
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": AUSTIN_ID},
    )
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona="dad"
    )
    call = Call(cast(Any, FakeSocket()), CallContext(style="gentle"), ticket, deps, 60)

    async def run() -> list[bytes]:
        return [chunk async for chunk in call._speak_safely("다 못 들려줬어.")]

    with pytest.raises(ProblemError):
        asyncio.run(run())
    assert tries == 1  # 다시 시도하지 않았다


def test_safety_line_outlasts_a_normal_sentences_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """고정 안전 문장(119·112·109 안내)은 일반 문장보다 더 끈질기게 다시 시도해 음성 실패로
    빠지지 않는다."""
    monkeypatch.setattr(asyncio, "sleep", cast(Any, lambda *_: _noop()))
    safety_line = next(iter(line for line in SAFETY_LINES if line.startswith("힘들면")))
    fails_left = service._TTS_RETRIES + 1  # 보통 문장이면 재시도를 다 써도 실패할 횟수

    def make(fails: int) -> tuple[Call, list[str]]:
        tries = 0
        spoken: list[str] = []

        async def speak(
            text: str, voice_id: str | None, language: Language, voice_settings: Any = None
        ) -> AsyncIterator[bytes]:
            nonlocal tries
            tries += 1
            if tries <= fails:
                raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)
            spoken.append(text)
            yield b"\x00\x00"

        deps = CallDeps(
            transcribe=cast(Any, None),
            speak=speak,
            reply=cast(Any, None),
            retrieve=lambda query, family_id: [],
            summarize=lambda system, prompt: None,
            persona_voices={"dad": AUSTIN_ID},
        )
        ticket = CallTicket(
            sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona="dad"
        )
        return Call(cast(Any, FakeSocket()), CallContext(style="gentle"), ticket, deps, 60), spoken

    normal, _ = make(fails_left)

    async def run_normal() -> None:
        async for _ in normal._speak_safely(safety_line):
            pass

    with pytest.raises(ProblemError):
        asyncio.run(run_normal())  # 보통 재시도 횟수로는 못 버틴다

    guarded, read = make(fails_left)

    async def run_guarded() -> None:
        async for _ in guarded._utter(safety_line):
            pass

    asyncio.run(run_guarded())  # _utter를 거치면 안전 문장이라 더 재시도해 결국 성공한다
    assert read == [to_speech(safety_line)]


def test_turn_keeps_scope_and_call_rules_for_dad_persona() -> None:
    """아빠 페르소나는 표준어 말투 규칙을 쓰고, 통화 전용 규칙과 대답 범위 규칙도 그대로
    들어간다."""
    captured: dict[str, str] = {}

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        captured["system"] = system
        yield "그래. 고생했어."

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": AUSTIN_ID},
    )
    ctx = CallContext(style="gentle")
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona="dad"
    )
    call = Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60)
    assert call.voice_id == AUSTIN_ID
    asyncio.run(call._turn("뭐 해", 0.0))
    system = captured["system"]
    assert service.PERSONA_RULE["ko"]["dad"] in system
    assert service.CALL_RULE in system
    assert service.CALL_SCOPE_RULE in system
    assert service.ANSWER_RULE in system


DAD_RULES_TEXT = (
    f"{service.CALL_RULE} {service.PERSONA_RULE['ko']['dad']}\n"
    f"{service.CALL_SCOPE_RULE}\n{service.ANSWER_RULE}"
)


@pytest.mark.parametrize(
    ("relation_label", "group"),
    [
        ("형", "older_brother"),
        ("언니", "older_sister"),
        ("할머니", "grandma"),
        ("할아버지", "grandpa"),
    ],
)
def test_custom_persona_with_new_relation_gets_matching_tone_rule(
    relation_label: str, group: str
) -> None:
    """형오빠·누나언니·할머니·할아버지로 설정한 커스텀 페르소나는 그 말투 규칙이 더해진다."""
    captured: dict[str, str] = {}

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        captured["system"] = system
        yield "그래."

    async def speak(*args: Any) -> AsyncIterator[bytes]:
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    ctx = CallContext(
        style="gentle",
        custom_persona=CustomPersona(name="별명", relation_label=relation_label),
    )
    ticket = CallTicket(sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko")
    call = Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60)

    asyncio.run(call._turn("뭐 해", 0.0))

    assert relation_persona.TONE_KO[group] in captured["system"]  # type: ignore[index]
    assert service.CALL_SCOPE_RULE in captured["system"]
    assert service.ANSWER_RULE in captured["system"]


def test_custom_persona_with_unrelated_relation_gets_no_tone_rule() -> None:
    """형오빠·누나언니·할머니·할아버지가 아닌 커스텀 호칭은 지금처럼 특징에만 기댄다."""
    captured: dict[str, str] = {}

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        captured["system"] = system
        yield "그래."

    async def speak(*args: Any) -> AsyncIterator[bytes]:
        yield b"\x00\x00"

    deps = CallDeps(
        transcribe=cast(Any, None),
        speak=speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
    )
    ctx = CallContext(
        style="gentle",
        custom_persona=CustomPersona(name="삼촌", relation_label="삼촌"),
    )
    ticket = CallTicket(sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko")
    call = Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60)

    asyncio.run(call._turn("뭐 해", 0.0))

    system = captured["system"]
    assert f"{service.CALL_RULE}\n" in system or system.startswith(service.CALL_RULE)
    for group_text in relation_persona.TONE_KO.values():
        assert group_text not in system


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # 라벨만 떼고 대사는 살린다
        ("너: 맞나, 밥은 묵었나?", "맞나, 밥은 묵었나?"),
        ("사용자: 그거 있잖아", "그거 있잖아"),
        # 대괄호 섹션 제목·메타 발언·태그는 통째로 버린다
        ("[역할] 말수는 적지만 속정 깊은 아빠처럼 말한다", None),
        ("[대답하는 범위] 이 범위 규칙이 우선한다", None),
        ("이건 시스템 프롬프트에 있는 내용이다", None),
        ("말투 참고용 예시를 보면", None),
        ("<think>생각 중</think>", None),
        # 정상적인 안전 안내는 "위험한 상황" 낱말이 들어가도(대괄호 없이) 살아남는다
        ("위험한 상황이면 112나 119에 바로 전화해", "위험한 상황이면 112나 119에 바로 전화해"),
        # 자연스러운 대사는 그대로 통과한다
        ("어, 그래. 밥 묵자.", "어, 그래. 밥 묵자."),
    ],
)
def test_clean_or_none_filters_labels_and_meta_but_keeps_real_speech(
    sentence: str, expected: str | None
) -> None:
    assert service.clean_or_none(sentence, DAD_RULES_TEXT) == expected


def test_clean_or_none_drops_sentences_that_closely_copy_a_rule_line() -> None:
    """규칙 문장과 글자 70% 이상 겹치면(라벨도 대괄호도 없어도) 유출로 본다."""
    rule_line = "부드럽게 받아 주고 편을 들어 주는 다정한 한국 아빠처럼 말한다"
    assert rule_line in DAD_RULES_TEXT
    assert service.clean_or_none(rule_line, DAD_RULES_TEXT) is None


def test_clean_or_none_keeps_short_sentences_regardless_of_overlap() -> None:
    """12자 미만은 규칙과 비교하지 않는다 - 흔한 짧은 대사까지 오탐하면 안 된다."""
    assert service.clean_or_none("그래, 맞나.", DAD_RULES_TEXT) == "그래, 맞나."


def test_clean_or_none_does_not_flag_112_119_safety_guidance() -> None:
    """안전 규칙(_SAFETY)은 rules corpus에 없으니, 109·119 안내가 안전 규칙과 겹친다는
    이유로 걸리지 않는다."""
    safety_lines = [
        "위급하면 119에 바로 전화해",
        "그런 일은 109에 전화해서 상담받아 봐",
        "112에 신고하는 게 먼저야",
    ]
    for line in safety_lines:
        assert service.clean_or_none(line, DAD_RULES_TEXT) == line


def make_leaky_call(
    *replies: list[str],
    fixed_reply_count: int | None = None,
) -> tuple[Call, list[str]]:
    """매 호출마다 replies를 순서대로 돌려주는 가짜 LLM을 쓰는 아빠 통화."""
    left = iter(replies)
    read: list[str] = []

    async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
        for chunk in next(left):
            yield chunk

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
        persona_voices={"dad": "AustinVoiceId"},
    )
    ctx = CallContext(style="gentle")
    ticket = CallTicket(
        sub="u", sid="s", ctx_hash="0" * 64, exp=0, jti="j", language="ko", persona="dad"
    )
    return Call(cast(Any, FakeSocket()), ctx, ticket, deps, 60), read


def test_turn_regenerates_once_when_leak_happens_before_any_speech() -> None:
    """아직 아무 말도 안 한 채 유출이 걸리면 한 번 더 만들어 본다. 다시 만든 답이
    깨끗하면 그 답을 그대로 말한다."""
    call, read = make_leaky_call(
        ["[역할] 말수는 적지만 속정 깊은 아빠처럼 말한다."],
        ["어, 밥은 묵었나."],
    )
    asyncio.run(call._turn("뭐 하노", 0.0))
    assert read == ["어, 밥은 묵었나."]


def test_turn_says_retry_when_leak_happens_twice_before_any_speech() -> None:
    """다시 만든 답도 아무 말 없이 또 유출되면 재시도 안내 문장을 말한다."""
    call, read = make_leaky_call(
        ["[역할] 말수는 적지만 속정 깊은 아빠처럼 말한다."],
        ["[대답하는 범위] 이 범위 규칙이 우선한다."],
    )
    asyncio.run(call._turn("뭐 하노", 0.0))
    assert read == [service.RETRY["ko"]]


def test_turn_stops_cleanly_when_leak_happens_after_something_was_already_said() -> None:
    """이미 한 문장을 말한 뒤 유출이 걸리면 다시 만들지 않고 거기서 자연스럽게 끝낸다."""
    call, read = make_leaky_call(
        ["어, 그래. 맞나. [역할] 말수는 적지만 속정 깊은 아빠처럼 말한다."],
    )
    asyncio.run(call._turn("뭐 하노", 0.0))
    assert read == ["어, 그래. 맞나."]


def test_turn_treats_a_raw_think_tag_as_leak_and_regenerates() -> None:
    """app/ai_hub.py가 <think>...</think>는 이미 거르지만(#115), 혹시 다른 경로로 태그가
    그대로 올 경우에 대비해 clean_or_none도 일반 메타 태그로 보고 거른다(#120, 부수 효과)."""
    call, read = make_leaky_call(
        ["<think>끝없이 이어지는 추론"],
        ["어, 그래."],
    )
    asyncio.run(call._turn("뭐 하노", 0.0))
    assert read == ["어, 그래."]


def test_turn_falls_back_when_nothing_is_said_at_all() -> None:
    """유출도 생성 실패도 아닌데 실제로 말한 게 하나도 없으면(빈 답 등) 침묵하지 않고
    재시도 안내를 말한다."""
    call, read = make_leaky_call([])
    asyncio.run(call._turn("뭐 하노", 0.0))
    assert read == [service.RETRY["ko"]]
