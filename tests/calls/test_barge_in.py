"""AI가 말하는 중에 끼어들기 (#130). 가짜 시계와 가짜 STT·LLM·TTS를 쓴다."""

import time
from typing import Any

import pytest

from app.calls import service
from app.calls.service import (
    CUT_IN_RULE,
    DANGER_RETRY,
    EMERGENCY_LINE,
    RETRY,
    is_new_speech,
    is_urgent_speech,
)
from app.calls.speech_text import to_speech
from app.config import Settings
from app.language import Language
from tests.calls.test_turn_end import LANGUAGES, Talk, talk

SPOKEN: dict[Language, str] = {
    "ko": "아이고, 그랬구나. 수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져. "
    "세탁기에 오래 두지 말고 바로 꺼내서 널어.",
    "en": "Oh, honey. Just soak the towels in hot water and dry them in the sun. "
    "Don't leave them in the washer too long.",
    "ja": "そっか。タオルは熱いお湯で煮洗いして、日なたでしっかり乾かすといいよ。"
    "洗濯機に長く入れっぱなしにしないでね。",
}
ASK: dict[Language, str] = {
    # "자세히"는 길이 제한(#276)의 네 문장 상한을 쓰게 한다 - 이 파일의 끼어들기·이어 말하기
    # 시나리오는 SPOKEN의 세 문장이 다 나와야 하는데, 한국어 일반 답변은 기본 두 문장까지다
    "ko": "수건 냄새 자세히 어떻게 해?",
    "en": "My towels smell",
    "ja": "タオルが臭い",
}
NEW: dict[Language, str] = {
    "ko": "아니 이불은 어떻게 빨아?",
    "en": "no I meant the blankets",
    "ja": "毛布はどうやって洗うの？",
}
ECHOES: list[tuple[Language, str]] = [
    # 지금 말하는 문장의 앞부분만 전사됐다
    ("ko", "수건은"),
    ("ko", "수건은 뜨거운"),
    ("en", "just soak"),
    ("en", "just soak the towels in"),
    ("ja", "タオルは"),
    ("ja", "タオルは熱いお湯で"),
    # 전사가 조금 틀렸다
    ("ko", "수건은 뜨거운 무레 살마서"),
    ("ko", "살마서 햇빛에 바싹 말이면"),
    ("en", "just soap the tolls in hot"),
    ("en", "leave them in the washer to long"),
    ("ja", "タオルは暑いお湯で煮洗い"),
    ("ja", "煮荒いして日向でしっかり"),
]


@pytest.mark.parametrize(("language", "text"), ECHOES)
def test_echo_is_not_new_speech(language: Language, text: str) -> None:
    for final in (False, True):
        assert not is_new_speech(text, SPOKEN[language], language, final=final)


@pytest.mark.parametrize("language", LANGUAGES)
def test_user_speech_alone_or_after_echo_is_new(language: Language) -> None:
    head = {"ko": "수건은 뜨거운 물에", "en": "just soak the towels", "ja": "タオルは熱いお湯で"}
    for text in (NEW[language], f"{head[language]} {NEW[language]}"):
        for final in (False, True):
            assert is_new_speech(text, SPOKEN[language], language, final=final)


@pytest.mark.parametrize(
    ("language", "text", "final", "expected"),
    [
        # 짧은 잡음과 되물음으로는 멈추지 않는다
        ("ko", "음", True, False),
        ("ko", "싫어", True, False),
        ("ko", "니트는?", True, True),
        ("ko", "니트는?", False, False),
        ("en", "no", True, False),
        ("ja", "あの", True, False),
        # 맞장구로 시작한 말은 뒤에 붙은 말로 본다
        ("ko", "응 그래 맞아", True, False),
        ("ko", "응 추워", True, False),
        ("ko", "응 근데 이불은 어떻게 빨아", False, True),
        ("en", "yeah okay but what about the blankets", False, True),
        ("ja", "うん、毛布はどうやって洗うの", False, True),
    ],
)
def test_short_or_backchannel_led_speech(
    language: Language, text: str, final: bool, expected: bool
) -> None:
    assert is_new_speech(text, SPOKEN[language], language, final=final) is expected


@pytest.mark.parametrize(
    ("text", "spoken", "expected"),
    [
        ("불났어", SPOKEN["ko"], True),
        ("살려줘", SPOKEN["ko"], True),
        ("가스 냄새 나", "가스레인지는 식초로 닦아.", True),
        ("불이 나면 어떻게 해?", SPOKEN["ko"], False),
        # AI가 한 안전 안내의 에코
        ("119에 전화해", "밖으로 나가서 119에 전화해.", False),
        ("가스 냄새가", "가스 냄새가 나면 창문부터 열어.", False),
        # 안내의 에코 뒤에 사용자 말이 붙었다
        ("119에 전화해 동생이 쓰러졌어", "밖으로 나가서 119에 전화해.", True),
    ],
)
def test_urgent_speech_is_told_from_echo_of_safety_guide(
    text: str, spoken: str, expected: bool
) -> None:
    assert is_urgent_speech(text, spoken, "ko") is expected


@pytest.mark.parametrize(
    "text",
    [
        "하" * 2000,
        *(word * 40 + "파" for word in ("아", "와", "그래", "진짜")),
        *(word * 40 + "x" for word in ("m", "h", "uhhuh", "mmhuh", "ohhuh", "ahh")),
        *(word * 40 + "x" for word in ("あー", "そう", "へー", "え", "ええー")),
        "불났어 " * 500,
        "help " * 400 + "x",
        "\n" * 20000 + "x",
        " " * 20000 + "x",
        "mom, " * 4000 + "x",
    ],
)
def test_long_speech_does_not_block_the_event_loop(text: str) -> None:
    began = time.perf_counter()
    for language in LANGUAGES:
        is_new_speech(text, "호" * 20000, language, final=False)
        service.listening_verdict(text, language)
    is_urgent_speech(text, "호" * 20000, "ko")
    assert time.perf_counter() - began < 1


def cut(
    monkeypatch: pytest.MonkeyPatch,
    script: list[tuple[float, str]],
    *,
    language: Language = "ko",
    barge_in: bool = True,
    **kwargs: Any,
) -> Talk:
    """1초에 물은 말에 세 문장(각 4초)으로 답하는 통화에 script를 더 들려준다."""
    options: dict[str, Any] = {
        "end": 20,
        "sentence_seconds": 4.0,
        "replies": [SPOKEN[language]],
        "verdicts": None,
    } | kwargs
    script = [(1.0, ASK[language]), *script]
    return talk(monkeypatch, script, language=language, barge_in=barge_in, **options)


def partials(text: str, at: float) -> list[tuple[float, str]]:
    """말이 길어지며 오는 부분 전사 여덟 번과, 말이 끝나고 1.5초 뒤의 확정."""
    steps = [text[: len(text) * i // 8] for i in range(1, 9)]
    return [*((at + 0.12 * i, f"…{step}") for i, step in enumerate(steps)), (at + 2.4, text)]


@pytest.mark.parametrize("language", LANGUAGES)
def test_new_speech_stops_ai_before_final_and_is_answered(
    monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    r = cut(monkeypatch, partials(NEW[language], 6.0), language=language)
    assert len(r.interrupted) == 1 and 6.0 < r.interrupted[0] < 7.0
    assert [text for _, text in r.answered] == [ASK[language], NEW[language]]
    assert r.answered[1][0] == 8.4
    assert r.leftover_tasks == 0


@pytest.mark.parametrize("language", LANGUAGES)
def test_only_heard_sentences_stay_in_history(
    monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    """첫 문장(1~5초)은 들었고 둘째 문장은 듣다 말았다."""
    r = cut(monkeypatch, [(6.0, NEW[language])], language=language)
    first = service.split_sentences(SPOKEN[language], language)[0][0]
    system, messages = r.prompts[1]
    assert [m["content"] for m in messages] == [ASK[language], first, NEW[language]]
    assert "끊긴 말을 처음부터 되풀이" in system and CUT_IN_RULE not in r.prompts[0][0]


@pytest.mark.parametrize("barge_in", [True, False])
@pytest.mark.parametrize(("language", "text"), ECHOES)
def test_ai_never_stops_itself(
    monkeypatch: pytest.MonkeyPatch, language: Language, text: str, barge_in: bool
) -> None:
    script = partials(text, 3.0)
    assert cut(monkeypatch, script, language=language, barge_in=barge_in).interrupted == []


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("ko", "응"),
        ("ko", "그래"),
        ("ko", "아 진짜?"),
        ("en", "oh really?"),
        ("ja", "へえ、そうなんだ"),
    ],
)
def test_ai_keeps_talking_over_backchannel(
    monkeypatch: pytest.MonkeyPatch, language: Language, text: str
) -> None:
    r = cut(monkeypatch, partials(text, 3.0), language=language)
    assert r.interrupted == [] and len(r.answered) == 1


@pytest.mark.parametrize(
    ("language", "word"), [("ko", "엄마 잠깐만"), ("en", "hold on"), ("ja", "ちょっと待って")]
)
def test_stop_word_stops_without_answer(
    monkeypatch: pytest.MonkeyPatch, language: Language, word: str
) -> None:
    r = cut(monkeypatch, partials(word, 3.0), language=language, end=9)
    assert len(r.interrupted) == 1 and len(r.answered) == 1
    # 시작 안내와 답뿐이다. 첫 문장이 짧은 ja만 다음 문장과 묶인다
    assert len(r.spoken) == (3 if language == "ja" else 4)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_reaction_word_is_matched_alone_and_joined(language: Language) -> None:
    """처음 맞은 낱말로 정해지므로, 짧은 낱말이 앞에 있으면 긴 낱말이 가려진다."""
    said: dict[Language, list[str]] = {
        "ko": ["아하", "그래서", "그래", "진짜로", "우와", "오호", "그랬구나", "아"],
        "en": ["uhhuh", "mmhmm", "okay", "ohreally", "yes", "igotit", "ahhh", "ok"],
        "ja": ["そうなんだ", "そうなの", "そう", "ええ", "えー", "へえ", "本当に", "あー", "うん"],
    }
    for word in (*said[language], *(a + b for a in said[language] for b in said[language])):
        assert service._REACTION[language].fullmatch(word), word


def test_unclear_speech_waits_until_ai_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    r = cut(monkeypatch, [(3.0, "싫어")])
    assert r.interrupted == []
    assert r.answered[1] == (13.0, "싫어")


def test_one_flickering_partial_does_not_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [
        (3.0, f"…{NEW['ko']}"),
        (3.3, "…수건은 뜨거운"),
        (3.6, "…내일 회사 가기 싫다"),
        (4.0, ""),
    ]
    assert cut(monkeypatch, script).interrupted == []


def test_turned_off_drops_speech_heard_while_answering_and_answers_what_comes_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """끼어들기가 꺼져 있으면 AI가 답하는 중에 들린 말은 버린다(모아 두지 않는다). 재생이 끝난
    뒤에 온 새 질문에는 그대로 답한다."""
    script = [*partials(NEW["ko"], 2.0), (4.6, "아 진짜?"), (15.0, "그래서 어떻게 됐어?")]
    r = cut(monkeypatch, script, barge_in=False)
    assert r.interrupted == []
    assert r.answered == [(1.0, ASK["ko"]), (15.0, "그래서 어떻게 됐어?")]


def test_speech_that_overlapped_playback_is_dropped_even_if_final_arrives_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """끼어들기가 꺼져 있을 때, 재생 중에 시작한 말은 확정 전사가 재생이 다 끝난 뒤에 와도
    똑같이 버린다 - 기준은 마지막 부분 전사 시각이지 확정이 도착한 시각이 아니다."""
    script = [(12.3, "…아 진짜"), (12.5, "…아 진짜 그랬어"), (16.0, "아 진짜 그랬어")]
    r = cut(monkeypatch, script, barge_in=False)
    assert r.interrupted == []
    assert r.answered == [(1.0, ASK["ko"])]


def test_urgent_speech_during_playback_is_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """ "살려줘"처럼 반드시 들어야 하는 위급한 말은 AI가 답하는 중에 들려도 버리지 않는다."""
    script = [(3.0, "…살려줘"), (3.3, "…살려줘"), (4.5, "살려줘")]
    r = cut(monkeypatch, script, barge_in=False)
    assert r.interrupted == [3.3]
    assert r.answered[1] == (4.5, "살려줘")


def test_speech_while_still_generating_is_kept_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """아직 소리가 하나도 안 나간(생각 중인) 동안 들어온 말은 끼어들기가 꺼져 있어도 버리지
    않고 모아 뒀다가 답한다."""
    r = cut(monkeypatch, [(2.0, "이불도 같이 빨아도 돼?")], barge_in=False, reply_seconds=3.0)
    assert r.interrupted == []
    assert [text for _, text in r.answered] == [ASK["ko"], "이불도 같이 빨아도 돼?"]


def test_barge_in_is_off_by_default() -> None:
    assert Settings.model_fields["call_barge_in"].default is False
    assert service.CallDeps.__dataclass_fields__["barge_in"].default is False


def test_words_added_before_answer_starts_are_answered_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """답을 만드는 중에 말을 이으면 앞말을 버리지 않고 합쳐 답한다."""
    r = cut(monkeypatch, [(2.0, "이불도 같이 빨아도 돼?")], reply_seconds=3.0)
    assert r.answered[1] == (2.0, f"{ASK['ko']} 이불도 같이 빨아도 돼?")
    assert [m["role"] for m in r.prompts[1][1]] == ["user"]
    assert CUT_IN_RULE not in r.prompts[1][0]


# --- 말 끝 판단과 함께 ---


def test_unfinished_cut_in_waits_for_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, "…아니 이불은 그러"), (3.2, "…아니 이불은 그러면"), (3.8, "아니 이불은 그러면")]
    script += [(4.2, "…어떻게"), (5.0, "어떻게 빨아?")]
    r = cut(monkeypatch, script, verdicts=[(0.1, True), (0.1, False), (0.1, True)])
    assert r.interrupted == [3.2]
    assert r.answered[1] == (5.1, "아니 이불은 그러면 어떻게 빨아?")


@pytest.mark.parametrize("verdicts", [None, [(0.1, True)]], ids=["off", "turn-end"])
def test_cut_in_without_final_is_still_answered(
    monkeypatch: pytest.MonkeyPatch, verdicts: Any
) -> None:
    script = [(3.0, "…아니 이불은 그러"), (3.2, "…아니 이불은 그러면")]
    r = cut(monkeypatch, script, verdicts=verdicts)
    assert r.interrupted == [3.2] and r.answered[1] == (6.2, "아니 이불은 그러면")


@pytest.mark.parametrize("final", ["", "수건은 뜨거운 물에 삶아서"], ids=["empty", "echo"])
def test_wrong_stop_does_not_leave_silence(monkeypatch: pytest.MonkeyPatch, final: str) -> None:
    script = [(3.0, "…아니 이불은 그러"), (3.2, "…아니 이불은 그러면"), (4.0, final)]
    r = cut(monkeypatch, script, end=6)
    assert len(r.answered) == 1 and r.spoken_at[-1] == 4.0 and RETRY["ko"] not in r.spoken


def test_cut_in_words_are_summarized_when_call_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, "…아니 이불은 그러"), (3.2, "…아니 이불은 그러면")]
    r = cut(monkeypatch, script, end=4)
    assert "사용자: 아니 이불은 그러면" in r.summarized[0]


# --- 끊지 않는 말과 위급한 말 ---


@pytest.mark.parametrize("text", [NEW["ko"], "불났어"])
def test_greeting_is_never_cut(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """시작 안내가 재생되는 동안 사용자가 두 번 말한다. AI 고지가 끊기면 안 된다."""
    r = cut(monkeypatch, partials(text, 2.0), greeting_seconds=6.0)
    assert r.interrupted == []
    assert r.answered[1][1] == text


@pytest.mark.parametrize("text", ["지금 창문 열고 있는데 뭐 하지", "불도 났어"])
def test_fixed_safety_line_is_not_cut_and_speech_is_answered_after(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    line = to_speech(EMERGENCY_LINE["119"]["ko"])
    # 답 한 문장(1~5초) 뒤에 안전 문장(5~9초)이 나온다
    script = [(1.0, "가스 냄새가 나"), *partials(text, 6.0), (8.6, "잠깐만")]
    r = talk(
        monkeypatch,
        script,
        None,
        end=20,
        sentence_seconds=4.0,
        replies=["창문 열어."],
        barge_in=True,
    )
    assert r.spoken[1:3] == ["창문 열어.", line]
    assert r.interrupted == []
    assert r.answered[1] == (9.0, text)


@pytest.mark.parametrize("barge_in", [True, False])
@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("ko", "불났어"),
        ("ko", "살려줘"),
        ("en", "help me"),
        ("en", "there's a fire"),
        ("ja", "助けて"),
    ],
)
def test_urgent_speech_stops_ai_regardless_of_setting(
    monkeypatch: pytest.MonkeyPatch, language: Language, text: str, barge_in: bool
) -> None:
    script = [(3.0, f"…{text}"), (3.3, f"…{text}"), (4.5, text)]
    r = cut(monkeypatch, script, language=language, barge_in=barge_in)
    assert r.interrupted == [3.3]
    assert r.answered[1] == (4.5, text)
    line = EMERGENCY_LINE["119"][language]
    expected = to_speech(line) if language == "ko" else line
    assert r.spoken[-1] == expected


def test_repeated_cry_does_not_delay_the_first_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "불났어"), (2.0, "불났어 어떡해"), (3.0, "불났다고")]
    r = talk(monkeypatch, script, None, end=30, sentence_seconds=2.0, reply_seconds=3.0)
    assert r.interrupted == [] and r.answered[0] == (1.0, "불났어") and r.spoken[1] == "그래."


def test_emergency_number_survives_being_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """번호를 듣기 전에 끊기면 다음 답에 번호를 붙인다."""
    script = [(1.0, "가스 냄새가 나"), (3.0, "근데 엄마는 지금 어디야")]
    replies = ["창문부터 활짝 열어. 바로 119에 전화해.", "나는 AI라서 집에 없어."]
    r = talk(
        monkeypatch, script, None, end=20, sentence_seconds=4.0, replies=replies, barge_in=True
    )
    assert r.interrupted == [3.0]
    # 첫 답의 두 문장은 따로 나간다
    assert r.spoken[3:5] == ["나는 AI라서 집에 없어.", to_speech(EMERGENCY_LINE["119"]["ko"])]
    # 못 들은 대피 안내는 다시 말해야 하므로 되풀이하지 말라고 하지 않는다
    assert CUT_IN_RULE not in r.prompts[1][0]


@pytest.mark.parametrize(
    ("first", "heard", "second", "number"),
    [
        # 다른 번호만 들었으면 필요한 번호가 남는다 (#152)
        ("살려줘", "109에 전화해.", "근데 엄마는 지금 어디야", "119"),
        ("손목을 그어서 피가 안 멈춰", "119에 전화해.", "근데 엄마는 지금 어디야", "109"),
        ("가스 냄새가 나", "119에 전화해.", "근데 엄마는 지금 어디야", None),
    ],
)
def test_only_numbers_not_heard_before_the_cut_are_owed(
    monkeypatch: pytest.MonkeyPatch, first: str, heard: str, second: str, number: str | None
) -> None:
    replies = [f"{heard} 그리고 천천히 숨을 쉬어 봐.", "나는 AI라서 집에 없어."]
    r = talk(
        monkeypatch,
        [(1.0, first), (4.0, second)],
        None,
        end=20,
        sentence_seconds=2.0,
        replies=replies,
        barge_in=True,
    )
    assert r.interrupted == [4.0]
    added = [to_speech(EMERGENCY_LINE[number]["ko"])] if number else []
    # 답 뒤에 오래 조용하면 읽는 안내는 뺀다
    spoken = [t for t in r.spoken if t != service.SILENCE_PROMPT["ko"]]
    after = spoken[spoken.index("나는 AI라서 집에 없어.") :]
    assert after == ["나는 AI라서 집에 없어.", *added]


def test_owed_number_is_added_with_the_new_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """끊긴 말과 끼어든 말에 필요한 번호가 다르면 둘 다 안내한다."""
    r = talk(
        monkeypatch,
        [(1.0, "가스 냄새가 나"), (3.0, "남자친구가 자꾸 때려")],
        None,
        end=20,
        sentence_seconds=4.0,
        replies=["창문부터 활짝 열어. 바로 119에 전화해.", "많이 무서웠겠다."],
        barge_in=True,
    )
    assert r.interrupted == [3.0]
    after = r.spoken.index("많이 무서웠겠다.") + 1
    assert r.spoken[after] == to_speech(DANGER_RETRY["ko"])


def test_wrong_stop_in_danger_goes_on_to_safety_line(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [
        (1.0, "가스 냄새가 나"),
        (3.0, "…근데 엄마는 지금"),
        (3.3, "…근데 엄마는 지금 어디"),
        (4.0, ""),
    ]
    r = talk(
        monkeypatch,
        script,
        None,
        end=12,
        sentence_seconds=4.0,
        replies=["창문 열어."],
        barge_in=True,
    )
    assert r.interrupted == [3.3]
    assert r.spoken[-2:] == ["창문 열어.", to_speech(EMERGENCY_LINE["119"]["ko"])]
