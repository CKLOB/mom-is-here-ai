import time

import pytest

from app.actions.orders import (
    is_clear,
    is_clear_order,
    only_changed,
    only_duty,
    only_reported,
    plain_change,
    says_no,
    yes_then,
)
from app.actions.slots import beside, heard


@pytest.mark.parametrize(
    "message",
    [
        "내일 3시에 치과 넣어줘",
        "장보기에서 두부 지워 주세요",
        "빨래 금요일로 미뤄",
        "우유 추가!",
        "치과 취소해",
        "빨래 완료해줘",
        "우유 샀으니까 체크해 줘",
        "오늘 친구 만났어. 내일 3시에 치과 넣어줘",
        "Add milk to my list",
        "牛乳を追加して",
        "歯医者の予定を消してください",
    ],
)
def test_words_that_clearly_order(message: str) -> None:
    assert is_clear_order(message)


@pytest.mark.parametrize(
    "message",
    [
        "오늘 친구 만났어",
        "우유 샀어",
        "우유 샀고 빨래도 했어",
        "발표 준비 다 완료했어",
        "예약 취소해도 돼?",
        "찌개에 두부 넣어 먹었어",
        "할 일이 너무 많아",
        "지금 카페에",
        "벌써 3시",
        "내일 날씨 알려줘",
        "엄마가 청소하라고 말해서 짜증나",
        "주말에 등산 갔다 왔어",
        "무는 샀고 배추는 아직",
        "i bought a new bed and it squeaks",
        "I added too much salt",
        "今日は友達に会った",
    ],
)
def test_talk_and_questions_are_not_clear_orders(message: str) -> None:
    assert not is_clear_order(message)


@pytest.mark.parametrize("word", ["ㅇㅇ ", "ㅇㅋ ", "응응 ", "하하 ", "취소 해 ", "haha "])
def test_repeated_small_talk_is_checked_quickly(word: str) -> None:
    started = time.process_time()

    assert not is_clear(word * 20 + "우유가 없네")

    assert time.process_time() - started < 0.2


@pytest.mark.parametrize(
    "word",
    ["음", "음, ", "응 ", "그냥 ", "그대로 놔 ", "바뀌", "아직 ", "not ", "i ", "十", "3시 ", "열 ",
     "아침 ", "at 7 in the ", "from 2 to ", "change my ", "a should be on ", "에", " ", "까지 ",
     "엄마 ", "엄마가 ", "언니가 사 오라 ", "사 오라고 ", "라 그래써", "라", "온대 ", "my ",
     "said ", "mom said ", "told me to ", "and add ", "母が", "てって", "って",
     "てって言われた", "母にてって言われたけど", "てって頼"],
)  # fmt: skip
def test_long_repeated_words_are_checked_quickly(word: str) -> None:
    text = (word * 2000)[:1980] + " 우유 3시"
    started = time.process_time()

    for check in (only_changed, only_duty, only_reported, plain_change, says_no, yes_then, heard):
        check(text)
    beside("3시", text)

    assert time.process_time() - started < 0.5
