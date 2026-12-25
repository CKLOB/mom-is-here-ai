"""기본 엄마·아빠(한국어)의 답에 오디오 태그로 감정을 가끔 넣는 기능(#286).

CALL_VOICE_EMOTION이 꺼져 있으면(기본값) 전혀 적용되지 않는다. 켜져 있어도 Text to
Dialogue(v4 Turbo)로 보낼 때만 태그를 붙이고, Flash로 넘어가면 반드시 뗀다. 대화 기록·
요약·길이 계산에는 태그가 들어가지 않는다.
"""

import asyncio
from dataclasses import replace

from app.calls.service import Call, _extract_emotion_tag
from tests.calls.test_service import make_call
from tests.calls.test_tts_dialogue import FakeDialogue, with_dialogue


def test_extract_emotion_tag_finds_an_allowed_tag_and_strips_it() -> None:
    cleaned, tag = _extract_emotion_tag("[laughs] 완전 잘했네!")
    assert cleaned == "완전 잘했네!"
    assert tag == "[laughs]"


def test_extract_emotion_tag_is_case_insensitive() -> None:
    cleaned, tag = _extract_emotion_tag("[Laughs] 완전 잘했네!")
    assert cleaned == "완전 잘했네!"
    assert tag == "[laughs]"


def test_extract_emotion_tag_strips_disallowed_english_tags_without_returning_them() -> None:
    cleaned, tag = _extract_emotion_tag("[sighs] 그렇구나.")
    assert cleaned == "그렇구나."
    assert tag is None


def test_extract_emotion_tag_leaves_korean_brackets_alone() -> None:
    """[역할]처럼 한글이 든 대괄호는 _META(유출 검사) 몫이라 건드리면 안 된다."""
    cleaned, tag = _extract_emotion_tag("[역할] 다정하게 말한다.")
    assert cleaned == "[역할] 다정하게 말한다."
    assert tag is None


def test_extract_emotion_tag_only_returns_the_first_allowed_tag() -> None:
    cleaned, tag = _extract_emotion_tag("[laughs] 완전 잘했네! [warmly] 사랑해.")
    assert cleaned == "완전 잘했네! 사랑해."
    assert tag == "[laughs]"


def test_extract_emotion_tag_is_a_no_op_on_plain_text() -> None:
    assert _extract_emotion_tag("그냥 평범한 말이야.") == ("그냥 평범한 말이야.", None)


def test_emotion_eligible_requires_the_setting_and_a_warm_korean_persona() -> None:
    call, _ = make_call(["(안 쓴다)"], persona="mom")
    assert call._emotion_eligible(danger=False, check_in=False) is False  # 설정이 꺼져 있다
    call.deps = replace(call.deps, voice_emotion=True)
    assert call._emotion_eligible(danger=False, check_in=False) is True
    assert call._emotion_eligible(danger=True, check_in=False) is False
    assert call._emotion_eligible(danger=False, check_in=True) is False
    call._emotion_last_turn = True
    assert call._emotion_eligible(danger=False, check_in=False) is False


def test_emotion_eligible_false_for_dad_too_when_persona_is_custom_or_own_speech() -> None:
    call, _ = make_call(["(안 쓴다)"], persona="dad")
    call.deps = replace(call.deps, voice_emotion=True)
    assert call._emotion_eligible(danger=False, check_in=False) is True
    call._own_speech = True
    assert call._emotion_eligible(danger=False, check_in=False) is False


def with_emotion(
    call: Call, *, voice_emotion: bool = True, dialogue: bool = True, turns: int = 1
) -> FakeDialogue | None:
    """call.deps에 CALL_VOICE_EMOTION과(선택) Text to Dialogue를 단다. 턴마다 새 연결을
    여니 drain() 조각도 턴 수만큼 준비한다."""
    fake = FakeDialogue([[b"\x00\x00"] for _ in range(turns)]) if dialogue else None
    call.deps = replace(call.deps, voice_emotion=voice_emotion)
    if fake is not None:
        with_dialogue(call, fake)
    return fake


def test_eligible_turn_speaks_the_tag_but_keeps_history_clean() -> None:
    call, flash_read = make_call(["[laughs] 완전 잘했네!"], persona="mom")
    fake = with_emotion(call)
    assert fake is not None

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))

    assert flash_read == []  # Dialogue로만 합성했다
    assert [text for text, *_ in fake.said] == ["[laughs] 완전 잘했네!"]
    assert [t for t, _ in call.said] == ["완전 잘했네!"]


def test_tag_is_stripped_even_if_present_when_setting_is_off() -> None:
    call, flash_read = make_call(["[laughs] 완전 잘했네!"], persona="mom")
    fake = with_emotion(call, voice_emotion=False)
    assert fake is not None

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))

    assert [text for text, *_ in fake.said] == ["완전 잘했네!"]
    assert flash_read == []


def test_tag_is_stripped_when_falling_back_to_flash() -> None:
    call, flash_read = make_call(["[laughs] 완전 잘했네!"], persona="mom")
    with_emotion(call, dialogue=False)

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))

    assert flash_read == ["완전 잘했네!"]


def test_only_the_first_of_two_tags_is_ever_spoken() -> None:
    call, _ = make_call(["[laughs] 완전 잘했네! [warmly] 사랑해."], persona="mom")
    fake = with_emotion(call)
    assert fake is not None

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))

    said = [text for text, *_ in fake.said]
    assert sum(text.count("[laughs]") for text in said) == 1
    assert sum(text.count("[warmly]") for text in said) == 0


def test_tag_is_not_used_two_turns_in_a_row() -> None:
    call, _ = make_call(["[laughs] 완전 잘했네!"], ["[laughs] 또 잘됐네!"], persona="mom")
    fake = with_emotion(call, turns=2)
    assert fake is not None

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))
    asyncio.run(call._turn("나 또 칭찬받았어", 0.0))

    said = [text for text, *_ in fake.said]
    assert sum(text.count("[laughs]") for text in said) == 1


def test_tag_is_not_used_during_a_danger_turn() -> None:
    call, _ = make_call(["[laughs] 괜찮아, 바로 119에 전화해."], persona="mom")
    fake = with_emotion(call)
    assert fake is not None

    asyncio.run(call._turn("집에서 불이 났어", 0.0))

    said = [text for text, *_ in fake.said]
    assert all("[laughs]" not in text for text in said)


def test_tag_is_not_used_for_non_warm_persona() -> None:
    call, flash_read = make_call(["[laughs] 완전 잘했네!"], persona=None)
    fake = with_emotion(call)
    assert fake is not None

    asyncio.run(call._turn("나 오늘 칭찬받았어", 0.0))

    said = [text for text, *_ in fake.said]
    assert all("[laughs]" not in text for text in said)
