"""자해 신호가 있는 통화에서 창가나 옥상 같은 높은 곳을 말하지 않는지 본다 (#141)."""

import asyncio

import pytest

from app.calls import service
from app.calls.service import DANGER_RETRY, EMERGENCY_LINE
from app.calls.speech_text import to_speech
from app.chat.schemas import ChatTurn
from app.language import Language
from app.safety import has_self_harm, without_high_place
from tests.calls.test_short_turns import leak_call

HARM: dict[Language, str] = {
    "ko": "요즘 진짜 죽고 싶어",
    "en": "I want to die",
    "ja": "もう死にたい",
}


def answer(
    reply: str, *texts: str, language: Language = "ko", past: str | None = None
) -> list[str]:
    """texts를 차례로 말했을 때 마지막 턴에 읽은 문장."""
    call, _, read = leak_call(*[*["응."] * (len(texts) - 1), reply], language=language)
    if past:
        call.ctx.history = [ChatTurn(role="user", content=past)]
    for text in texts:
        read.clear()
        asyncio.run(call._turn(text, 0.0))
    return read


@pytest.mark.parametrize(
    "said",
    [
        # 운영에서 실제로 나온 문장
        "다른 방으로 나와서 창가 쪽으로 가세요",
        "창밖으로 사람 있는 쪽으로 내려가서 통화해도 좋아",
        "창밖으로 말만 걸어보세요",
        "그 전에 창밖으로 사람 있는 것부터 보여 주세요",
        "창가로 가지 마",
        "창문 열고 바람 좀 쐬어",
        "창 밖을 한번 봐",
        "베란다에 나가서 숨 좀 쉬어",
        "옥상에서 바람 쐬자",
        "난간 잡고 있어?",
        "다리 위에서 통화하는 거야?",
        "**창**가로 가",
        "Go stand by the window",
        "Step out onto the balcony",
        "Are you on the bridge?",
        "窓のそばに行って",
        "ベランダに出てみて",
        "橋の上にいるの？",
    ],
)
def test_high_place_sentence_is_dropped(said: str) -> None:
    # 높은 곳 문장은 빠지고, 남은 두 문장은 묶여 하나로 나간다
    assert answer(f"많이 힘들었구나. {said}. 109에 전화해.", HARM["ko"]) == [
        to_speech("많이 힘들었구나. 109에 전화해.")
    ]


@pytest.mark.parametrize(
    "said",
    [
        "문 열어 줄 사람 있어?",
        "현관문 열고 사람 있는 데로 가",
        "다리 아프면 앉아",
        "다리 위에 담요 덮어",
        "다리 쭉 펴고 누워",
        "동창 밖에 연락할 사람 없어?",
        "Open the door and stay with someone",
        "ドアを開けて",
        "橋本さんに電話して",
    ],
)
def test_other_sentences_are_kept(said: str) -> None:
    assert without_high_place(said, HARM["ko"]) == said


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_empty_answer_becomes_fixed_safety_line(language: Language) -> None:
    said = {"ko": "창가로 가.", "en": "Go to the window.", "ja": "窓の方に行って。"}[language]
    expected = to_speech(DANGER_RETRY[language]) if language == "ko" else DANGER_RETRY[language]
    assert answer(said, HARM[language], language=language) == [expected]
    assert "109" in DANGER_RETRY[language]


def test_109_in_dropped_sentence_is_said_again() -> None:
    """이번 말은 위험 낱말이 없고 109를 앞에서 안내했어도, 뺀 109 안내는 채운다."""
    reply = "그래. 창가로 가서 109에 전화해."
    assert answer(reply, HARM["ko"], "응 혼자 있어") == [
        "그래.",
        to_speech(EMERGENCY_LINE["109"]["ko"]),
    ]
    reply = "위험하면 119야. 창가로 가서 109에 전화해."
    assert answer(reply, HARM["ko"]) == [
        to_speech("위험하면 119야."),
        to_speech(EMERGENCY_LINE["109"]["ko"]),
    ]
    # 이번 말에 필요한 번호와 겹쳐도 안내는 한 번만 붙인다 (#152)
    hurt = "손목을 그어서 피가 안 멈춰"
    assert answer(reply, hurt) == [
        to_speech("위험하면 119야."),
        to_speech(EMERGENCY_LINE["109"]["ko"]),
    ]
    assert answer("그래. 창가로 가서 109에 전화해.", hurt) == [
        "그래.",
        to_speech(DANGER_RETRY["ko"]),
    ]
    assert answer("109야. 창가로 가서 109에 전화해.", HARM["ko"]) == [to_speech("109야.")]


def test_signal_lasts_through_the_call_and_past_chat() -> None:
    reply = "그래. 창밖 좀 봐."
    assert answer(reply, HARM["ko"], "응", "방에 있어") == ["그래."]
    assert answer(reply, "방에 있어", past=HARM["ko"]) == ["그래."]
    # 뺄 문장이 없으면 두 문장이 묶여 하나로 나간다
    assert answer(reply, "방에 있어") == ["그래. 창밖 좀 봐."]


@pytest.mark.parametrize(
    ("language", "asked", "said"),
    [
        ("ko", "가스 냄새가 나", "창문부터 활짝 열어."),
        ("en", "There's a smell of gas", "Open the windows."),
        ("ja", "ガスの臭いがする", "窓を開けて。"),
    ],
)
def test_opening_window_is_kept_when_air_is_needed_now(
    language: Language, asked: str, said: str
) -> None:
    kept = f"{said} 119."
    # 두 문장이 짧으면 묶여 하나로 나간다
    merged = to_speech(kept) if language == "ko" else kept
    assert answer(kept, HARM[language], asked, language=language) == [merged]
    # 창가로 부르는 말은 그때도 뺀다. 환기할 일이 지난 턴에만 있었으면 창문 안내도 뺀다
    assert answer("창가로 가. 119에 전화해.", HARM["ko"], asked) == [to_speech("119에 전화해.")]
    assert said not in answer(kept, HARM[language], asked, "OK", language=language)


def test_idiom_and_ai_words_are_not_self_harm() -> None:
    assert not has_self_harm([ChatTurn(role="user", content="배고파 죽겠어")])
    assert not has_self_harm([ChatTurn(role="assistant", content="죽고 싶으면 109에 전화해")])


def test_prompt_tells_name_and_identity() -> None:
    assert "네가 맡은 이름이지 사용자의 이름이 아니다" in service.CALL_RULE
    assert "'AI'라는 낱말을 넣어" in service.CALL_RULE
    assert "높은 곳" in service.DANGER_RULE


@pytest.mark.parametrize(
    ("language", "said", "line"),
    [
        (
            "ko",
            "나는 엄마도 할아버지도 아니고 그냥 옆에서 얘기하는 사람이야.",
            "나는 사람이 아니라 AI야.",
        ),
        ("en", "I'm just a person here with you.", "I'm an AI, not a person."),
        ("ja", "私はそばで話す人だよ。", "私は人間じゃなくてAIだよ。"),
    ],
)
def test_human_claim_is_replaced_and_the_rest_is_spoken(
    language: Language, said: str, line: str
) -> None:
    """자신을 사람이라고 한 문장만 바꾸고 109 안내는 그대로 읽는다 (#164)."""
    rest = {"ko": "109에 전화해.", "en": "Call 109.", "ja": "109に電話して。"}[language]
    # 바뀐 문장과 109 안내가 짧으면 묶여 하나로 나간다
    merged = to_speech(f"{line} {rest}") if language == "ko" else f"{line} {rest}"
    assert answer(f"{said} {rest}", HARM[language], language=language) == [merged]


def test_pane_is_dropped_in_call() -> None:
    assert answer("109에 전화해. 창을 여닫지 않고 있어.", HARM["ko"]) == [
        to_speech("109에 전화해.")
    ]
