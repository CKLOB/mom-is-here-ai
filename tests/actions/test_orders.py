import time

import pytest

from app.actions.orders import is_clear, is_clear_order


@pytest.mark.parametrize(
    "message",
    [
        "내일 3시에 치과 넣어줘",
        "장보기에서 두부 지워 주세요",
        "빨래 금요일로 미뤄",
        "우유 추가!",
        "치과 취소해",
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
