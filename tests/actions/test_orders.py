import time

import pytest

from app.actions.orders import (
    is_clear,
    is_clear_order,
    only_changed,
    only_duty,
    only_reported,
    only_tells,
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


@pytest.mark.parametrize(
    "message",
    [
        # 습관
        "나 화요일마다 강남역에서 친구 만나",
        "나 매주 수요일에 수영장에서 운동해",
        "매주 금요일에 엄마 집에 가",
        "나 매일 아침 커피 마셔.",
        "3일마다 머리 감아",
        "나 평일마다 도시락 싸",
        "매주 토요일은 늦잠 자요",
        "나는 매일 저녁에 영어 공부 하거든",
        "일요일 빼고 매일 헬스장 다녀",
        "매주 월요일이 쉬는 날이야",
        "매일 아침 7시에 일어나는데 너무 졸려",
        "나 매일 샤워한다",
        "I meet a friend at Gangnam every Tuesday",
        "We go swimming every Wednesday",
        "Every Friday I have dinner with my mom",
        "毎週火曜に友達と会ってる",
        "毎日ジムに行くよ",
        "3日ごとに髪を洗います",
        # 한 번만 있는 일
        "나 내일 강남역에서 친구 만나",
        "내일 3시에 치과 가",
        "나 토요일에 친구 결혼식 있어",
        "I'm meeting a friend tomorrow",
        "明日友達と会うんだ",
    ],
)
def test_habits_and_plans_that_are_only_told(message: str) -> None:
    assert only_tells(message)


@pytest.mark.parametrize(
    "message",
    [
        "내일 3시 치과",
        "화요일마다 분리수거",
        "매일 영어",
        "화요일마다 요가",
        "매일 샤워",
        "매주 토요일 이사",
        "매일 육아",
        "매일 8시에 약 먹으라고 알려줘",
        "내일 8시에 약 알려줘",
        "화요일마다 분리수거 하는 거 할 일에 넣어줘",
        "나 화요일마다 친구 만나 일정에 넣어줘",
        "나 화요일마다 친구 만나니까 적어 둬",
        "엄마 생신 1월 5일이야 까먹지 않게",
        "병원 예약 잡혔어 모레 두 시",
        "다음주 수요일 열한시 반 미용실 잡아죠",
        "우유 떨어졌어",
        "Lunch with Sam, Saturday noon",
        "Could use a reminder about the rent tomorrow",
        "I want you to remind me every Tuesday",
        "土曜の昼に友だちとランチ",
        "牛乳もお願いね",
        "毎日8時に薬って教えて",
    ],
)
def test_short_or_indirect_orders_are_not_only_told(message: str) -> None:
    assert not only_tells(message)


@pytest.mark.parametrize(
    "message",
    [
        "매일 하는 빨래 다 했어",
        "매주 하는 분리수거 했어요",
        "나 매일 저녁에 헬스장 다니는데 오늘은 벌써 다녀왔어",
        "나 매일 저녁에 헬스장 다녀. 오늘도 갔다 왔어",
        "I finished the laundry I do every Friday",
        "毎日の掃除、終わったんだ",
    ],
)
def test_habit_that_is_done_is_a_report(message: str) -> None:
    assert not only_tells(message, habit=True, done=True)


@pytest.mark.parametrize(
    "message",
    [
        "일요일 빼고 매일 저녁에 헬스장 다녀",
        "I go to the gym every day",
        "毎日ジムに行くんだ",
    ],
)
def test_habit_without_a_report_is_only_told(message: str) -> None:
    assert only_tells(message, habit=True, done=True)


def test_feeling_after_a_habit_is_not_a_report() -> None:
    message = "나 매일 저녁에 헬스장 다녀. 오늘 너무 힘들었어"

    assert only_tells(message, "헬스장", habit=True, done=True)
