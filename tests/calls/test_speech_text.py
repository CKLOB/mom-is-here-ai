"""통화 TTS 직전 숫자 읽기 (#152 후속)."""

import pytest

from app.calls.speech_text import to_speech

TABLE = [
    ("2분 뒤에 와", "이 분 뒤에 와"),
    ("2시 30분에 전화해", "두 시 삼십 분에 전화해"),
    ("사과 2개만 먹어", "사과 두 개만 먹어"),
    ("약은 하루 2번 먹어", "약은 하루 두 번 먹어"),
    ("엘리베이터 타고 2층으로 가", "엘리베이터 타고 이 층으로 가"),
    ("친구 3명이랑 놀았어", "친구 세 명이랑 놀았어"),
    ("2~3분 정도 식혀", "이삼 분 정도 식혀"),
    ("용돈 5,000원 보냈어", "용돈 오천 원 보냈어"),
    ("물 500ml만 넣어", "물 오백 밀리리터만 넣어"),
    ("습도 50%가 적당해", "습도 오십 퍼센트가 적당해"),
    ("위급하면 바로 119에 전화해", "위급하면 바로 일일구에 전화해"),
    ("위험하면 112에 전화해", "위험하면 일일이에 전화해"),
    ("힘들면 109에 전화해", "힘들면 일공구에 전화해"),
    ("두 분만 끓여", "이 분만 끓여"),
]


@pytest.mark.parametrize(("text", "expected"), TABLE)
def test_table(text: str, expected: str) -> None:
    assert to_speech(text) == expected


def test_person_counting_two_minutes_word_is_untouched() -> None:
    """ "분"이 사람을 세는 말이면(부모님 두 분) 시간으로 잘못 바꾸지 않는다."""
    assert to_speech("부모님 두 분") == "부모님 두 분"
    assert to_speech("오늘 손님 두 분 오셨어") == "오늘 손님 두 분 오셨어"


def test_ambiguous_number_is_left_as_is() -> None:
    """단위가 없어 무엇을 세는지 모르면 바꾸지 않는다."""
    assert to_speech("번호가 2 맞아?") == "번호가 2 맞아?"


def test_idempotent() -> None:
    """이미 한국어로 읽은 문장은 다시 바꾸지 않는다."""
    once = to_speech("2분 뒤에 와")
    assert to_speech(once) == once
