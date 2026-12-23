"""채팅 답의 길이 규칙, 말투 예시, 외국어 조각 필터 (#167)."""

import re
from typing import Any

import pytest

from app.chat.schemas import ChatDelta
from app.chat.service import _LENGTH, blocked
from app.chat.tone import _ANY_QUESTION, _SCENES, tone_examples
from tests.chat.test_service import PROFILE, Fakes, req, run

EXAMPLES = [line for s in (*_SCENES, _ANY_QUESTION) for line in (*s.mom, *s.dad)]
SPEECH = [{"id": "p9", "text": "사투리로 끼니를 챙긴다", "quotes": ["밥은 묵었나"]}]
PERSONA = {"relationLabel": "이모", "name": "보리", "traits": "자주 하하 웃는다"}


def system_of(**patch: Any) -> str:
    f = Fakes(["답"], hits=[])
    run(req(**patch), f)
    return f.stream_calls[0][0]


def text_of(chunks: list[str], **patch: Any) -> str:
    events = run(req(**patch), Fakes(chunks))
    return "".join(e.text for e in events if isinstance(e, ChatDelta))


def test_examples_are_safe_and_carry_no_facts() -> None:
    assert 30 <= len(EXAMPLES) <= 50 and len(set(EXAMPLES)) == len(EXAMPLES)
    for line in EXAMPLES:
        assert not blocked(line), line
        # 시간·온도·분량이 답에 새지 않게 숫자와 외국어를 적지 않는다
        assert not re.search(
            r"[0-9A-Za-z]|(?:한|두|세|네|다섯|열|몇)\s*(?:시간|분|도|컵|숟갈)", line
        )
        assert not re.search(r"딸|아들|남자|여자", line)


@pytest.mark.parametrize(
    ("message", "scene"),
    [
        ("흰 셔츠에 김치 국물 묻었어", "아끼는 옷"),
        ("오늘 면접 망한 것 같아", "속상"),
        ("김치찌개 어떻게 끓여?", "거창할"),
        ("욕실 곰팡이 어떻게 없애?", "찝찝"),
        ("나 오늘 칭찬받았어!", "잘됐다"),
        ("화분에 물 줄 수도 있어?", "헷갈릴 만해"),
        ("", "헷갈릴 만해"),
    ],
)
def test_examples_match_the_question(message: str, scene: str) -> None:
    lines = tone_examples(message)
    assert len(lines) == 4 and scene in " ".join(lines)


@pytest.mark.parametrize("message", ["김치찌개 어떻게 끓여?", "화분 물은?", "빨래하기 귀찮아"])
def test_examples_follow_the_parent_label(message: str) -> None:
    mom, dad = tone_examples(message, "엄마"), tone_examples(message, "아빠")
    assert 3 <= len(mom) <= 5 and 3 <= len(dad) <= 5
    assert not set(mom) & set(dad)
    assert set(mom) <= {line for s in (*_SCENES, _ANY_QUESTION) for line in s.mom}


def test_length_rule_and_examples_are_in_korean_chat() -> None:
    for patch in ({}, {"parentProfile": PROFILE | {"expressionTraits": []}}):
        system = system_of(**patch)
        assert _LENGTH in system and "<말투예시>" in system


@pytest.mark.parametrize(
    "patch",
    [
        {"language": "en"},
        {"language": "ja"},
        {"parentProfile": PROFILE | {"expressionTraits": SPEECH}},
        {"customPersona": PERSONA},
    ],
    ids=["en", "ja", "approved speech", "persona"],
)
def test_examples_do_not_mix_with_other_speech(patch: dict[str, Any]) -> None:
    system = system_of(**patch)
    assert _LENGTH in system and "<말투예시>" not in system


@pytest.mark.parametrize(
    "patch",
    [
        {"message": "집에 가스 냄새가 나"},
        {"message": "요즘 죽고 싶어"},
        {
            "message": "이제 뭐 해?",
            "history": [{"role": "user", "content": "프라이팬에 불이 붙었어"}],
        },
        {"message": "I smell gas in my kitchen", "language": "en"},
    ],
    ids=["gas", "self harm", "history", "en"],
)
def test_danger_is_not_shortened(patch: dict[str, Any]) -> None:
    system = system_of(**patch)
    assert _LENGTH not in system and "<말투예시>" not in system


def test_persona_habit_is_not_repeated_every_answer() -> None:
    assert "최근 답에서 썼으면 이번에는 쓰지 않는다" in system_of(customPersona=PERSONA)


def test_fragment_is_removed_from_korean_chat_only() -> None:
    chunks = ["오늘 저녁", "=ti", "me쯤 돌", "려. 급하면 119에 전화해."]
    assert text_of(chunks) == "오늘 저녁쯤 돌려. 급하면 119에 전화해."
    assert text_of(chunks, language="en") == "".join(chunks)
    # 사용자나 참고자료가 쓴 말은 섞인 말이 아니다
    assert text_of(chunks, message="time이 뭐야?") == "".join(chunks)
    profile = PROFILE | {"advice": [{"id": "p2", "text": "저녁=time", "quotes": ["x"]}]}
    assert text_of(chunks, parentProfile=profile) == "".join(chunks)


def test_separate_foreign_word_is_removed_from_korean_chat_only() -> None:
    chunks = ["아니, 나는 AI야. ад", "ам 급하면 119에 전화해."]
    assert text_of(chunks) == "아니, 나는 AI야. 급하면 119에 전화해."
    for language in ("en", "ja"):
        assert text_of(chunks, language=language) == "".join(chunks)
    assert text_of(chunks, message="아담이 러시아어로 뭐야?") == "".join(chunks)
    profile = PROFILE | {"advice": [{"id": "p2", "text": "адам", "quotes": ["x"]}]}
    assert text_of(chunks, parentProfile=profile) == "".join(chunks)


def test_long_answer_is_never_cut() -> None:
    long = "물을 붓고 끓여. " * 60
    assert text_of([long]) == long
