"""통화 TTS 직전 숫자 읽기 (#152 후속)."""

import re

import pytest

from app.calls.speech_text import _NATIVE_COUNTER, _SINO_COUNTER, to_speech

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
    ("약은 500mg만 먹어", "약은 오백 밀리그램만 먹어"),
    ("5 km 걸었어", "오 킬로미터 걸었어"),
    ("2~3km 걸었어", "이삼 킬로미터 걸었어"),
    ("10mm 정도 잘라", "십 밀리미터 정도 잘라"),
    ("5m, 3g", "오 미터, 삼 그램"),
    ("5킬로미터 걸었어", "오 킬로미터 걸었어"),
    ("2~3킬로미터야", "이삼 킬로미터야"),
    ("300킬로칼로리야", "삼백 킬로칼로리야"),
    ("5킬로그램이야", "오 킬로그램이야"),
    ("5킬로그람이야", "오 킬로그람이야"),
    ("3킬로와트", "삼 킬로와트"),
    ("10킬로바이트", "십 킬로바이트"),
    ("10킬로헤르츠", "십 킬로헤르츠"),
    ("2킬로리터", "이 킬로리터"),
    ("5킬로만 빼", "오 킬로그램만 빼"),
    ("5킬로 쪘어", "오 킬로그램 쪘어"),
    ("5킬로와 3킬로", "오 킬로그램와 삼 킬로그램"),
    ("5킬로줄었어", "오 킬로그램줄었어"),
    ("5센티미터 잘라", "오 센티미터 잘라"),
    ("5센티만 잘라", "오 센티미터만 잘라"),
    ("5센티리터", "오 센티리터"),
    ("5밀리미터", "오 밀리미터"),
    ("5밀리그램", "오 밀리그램"),
    ("5밀리암페어", "오 밀리암페어"),
    ("습도 50%가 적당해", "습도 오십 퍼센트가 적당해"),
    ("위급하면 바로 119에 전화해", "위급하면 바로 일일구에 전화해"),
    ("위험하면 112에 전화해", "위험하면 일일이에 전화해"),
    ("힘들면 109에 전화해", "힘들면 일공구에 전화해"),
    ("두 분만 끓여", "이 분만 끓여"),
    ("1.5L만 넣어", "일 점 오 리터만 넣어"),
    ("0.5L만 넣어", "영 점 오 리터만 넣어"),
    ("물 1.5리터 넣어", "물 일 점 오 리터 넣어"),
    ("열이 37.5도면 쉬어", "열이 삼십칠 점 오 도면 쉬어"),
    ("112.5도", "백십이 점 오 도"),
    ("1인분만 줘", "일 인분만 줘"),
    ("3인분 줘", "삼 인분 줘"),
    ("12월 25일에 만나자", "십이 월 이십오 일에 만나자"),
    ("6월에 보자", "유월에 보자"),
    ("10월에 보자", "시월에 보자"),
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


def test_minute_far_from_person_word_still_converts() -> None:
    """앞말이 "이"·"계"·"있" 등으로 시작해도(계란, 이따가, 있다가) 숫자 바로 앞뒤가 아니면
    사람을 세는 말로 잘못 보지 않는다 (운영 확인 2026-12-23)."""
    assert to_speech("계란은 물이 끓기 시작한 뒤 6분쯤 삶으면 반숙이야.") == (
        "계란은 물이 끓기 시작한 뒤 육 분쯤 삶으면 반숙이야."
    )
    assert to_speech("이따가 2분 뒤에 전화해") == "이따가 이 분 뒤에 전화해"
    assert to_speech("있다가 3분만 기다려") == "있다가 삼 분만 기다려"
    assert to_speech("2분이 오셨어요") == "2분이 오셨어요"


def test_idempotent() -> None:
    """이미 한국어로 읽은 문장은 다시 바꾸지 않는다."""
    once = to_speech("2분 뒤에 와")
    assert to_speech(once) == once


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("9,999원", "구천구백구십구 원"),
        ("10000원이면 돼.", "만 원이면 돼."),
        ("10,001원", "만 일 원"),
        ("관리비가 15,000원이야.", "관리비가 만 오천 원이야."),
        ("110,000원", "십일만 원"),
        ("119,000원", "십일만 구천 원"),
        ("월세 500000원", "월세 오십만 원"),
        ("99,999,999원", "구천구백구십구만 구천구백구십구 원"),
        ("6월 6일", "유월 육 일"),
        ("10월 10일", "시월 십 일"),
        ("16월", "십육 월"),
        ("2시 05분", "두 시 오 분"),
        ("119, 112에 전화해", "일일구, 일일이에 전화해"),
    ],
)
def test_large_numbers_and_months(text: str, expected: str) -> None:
    assert to_speech(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "10~15분 끓여.",
        "10 ~ 15분 끓여.",
        "2~5분 끓여.",
        "2~3개 넣어.",
        "3-2-1초",
        "1588-1234번",
        "1588 1234번",
        "02-112-1234번",
        "010번",
        "1/2개",
        "-5도",
        "1,00원",
        "100000000원",
        "9" * 5000 + "원",
    ],
)
def test_number_that_cannot_be_read_whole_is_left_as_is(text: str) -> None:
    assert to_speech(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "5mL/kg",
        "500mAh",
        "3LED 조명",
        "2Lb",
        "120mmHg",
        "3min",
        "5mg/kg",
        "5 mg / kg",
        "60km/h",
        "5g/100ml",
        "30m²",
        "30m2",
    ],
)
def test_unknown_unit_is_left_as_is(text: str) -> None:
    """아는 단위로 시작해도 뒤에 다른 단위가 이어지면 앞부분만 읽지 않는다."""
    assert to_speech(text) == text


def test_every_counter_reads_numbers_up_to_100_million() -> None:
    """어떤 수와 단위도 예외를 내지 않고, 숫자가 일부만 남지 않는다."""
    # 단위 정규식의 갈래를 그대로 쓴다. "번(?!째)"의 뒤보기는 뗀다
    counters = re.sub(r"\(\?!.*?\)", "", f"{_SINO_COUNTER}|{_NATIVE_COUNTER}|분").split("|")
    edges = {10**k + d for k in range(9) for d in (-1, 0, 1)}
    numbers = sorted(n for n in edges | set(range(0, 10**8, 999_983)) if n <= 10**8)
    for counter in counters:
        for n in numbers:
            for text in (f"{n}{counter}", f"{n:,} {counter}"):
                spoken = to_speech(text)
                assert spoken == text or not re.search(r"\d", spoken), text
                assert (spoken == text) == (n == 10**8), text
