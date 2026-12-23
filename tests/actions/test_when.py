from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from app.actions.when import Unclear, clock, clocks, day, every, later, span

# 수요일
NOW = datetime(2026, 12, 23, 10, 0, tzinfo=ZoneInfo("Asia/Seoul"))
TODAY = NOW.date()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("오늘", date(2026, 12, 23)),
        ("이따", date(2026, 12, 23)),
        ("내일", date(2026, 12, 24)),
        ("내일모레", date(2026, 12, 25)),
        ("모레", date(2026, 12, 25)),
        ("글피", date(2026, 12, 26)),
        ("어제", date(2026, 12, 22)),
        ("다음 주 화요일", date(2026, 12, 29)),
        ("담주 월요일", date(2026, 12, 28)),
        ("다다음주 금요일", date(2027, 1, 8)),
        ("이번 주 금요일", date(2026, 12, 25)),
        ("금요일", date(2026, 12, 25)),
        ("월요일", date(2026, 12, 28)),
        # 오늘이 수요일이면 "수요일에"는 다음 수요일이다. 오늘이면 오늘이라고 한다
        ("수요일", date(2026, 12, 30)),
        ("이번 주말", date(2026, 12, 26)),
        ("다음 주말", date(2027, 1, 2)),
        ("12월 25일", date(2026, 12, 25)),
        ("1월 5일", date(2027, 1, 5)),
        ("2027년 3월 2일", date(2027, 3, 2)),
        ("2027-03-02", date(2027, 3, 2)),
        ("25일", date(2026, 12, 25)),
        ("5일", date(2027, 1, 5)),
        ("다음 달 3일", date(2027, 1, 3)),
        ("사흘 뒤", date(2026, 12, 26)),
        ("이틀만", date(2026, 12, 25)),
        ("3일 뒤", date(2026, 12, 26)),
        ("일주일 뒤", date(2026, 12, 30)),
        ("2주 후", date(2027, 1, 6)),
        ("tomorrow", date(2026, 12, 24)),
        ("the day after tomorrow", date(2026, 12, 25)),
        ("tonight", date(2026, 12, 23)),
        ("next Tuesday", date(2026, 12, 29)),
        ("on Friday", date(2026, 12, 25)),
        ("this Friday", date(2026, 12, 25)),
        ("January 5th", date(2027, 1, 5)),
        ("5 January", date(2027, 1, 5)),
        ("in 3 days", date(2026, 12, 26)),
        ("in a week", date(2026, 12, 30)),
        ("明日", date(2026, 12, 24)),
        ("あさって", date(2026, 12, 25)),
        ("明後日", date(2026, 12, 25)),
        ("来週の火曜日", date(2026, 12, 29)),
        ("再来週の月曜", date(2027, 1, 4)),
        ("金曜日", date(2026, 12, 25)),
        ("1月5日", date(2027, 1, 5)),
        ("3日後", date(2026, 12, 26)),
    ],
)
def test_day_is_computed_from_now(text: str, expected: date) -> None:
    assert day(text, TODAY, "add") == expected


@pytest.mark.parametrize("text", ["크리스마스", "그날", "퇴근하고", "whenever", ""])
def test_text_without_a_known_day_is_none(text: str) -> None:
    assert day(text, TODAY, "add") is None


@pytest.mark.parametrize(
    "text",
    [
        "2월 30일",
        "32일",
        "다음 주",
        "이번 달",
        # 이미 지난 날. 추가할 날로 쓰지 않는다
        "이번 주 월요일",
        # 어느 날인지 하나로 정할 수 없다
        "내일이나 모레",
        "Saturday or Sunday",
    ],
)
def test_day_that_is_not_one_valid_day_is_unclear(text: str) -> None:
    # 모르는 말과 달리 모델이 고른 날짜도 쓰면 안 된다
    with pytest.raises(Unclear):
        day(text, TODAY, "add")


def test_day_to_find_may_be_today_or_past() -> None:
    assert day("수요일", TODAY, "find") == TODAY
    assert day("이번 주 월요일", TODAY, "find") == date(2026, 12, 21)
    assert day("12월 20일", TODAY, "find") == date(2026, 12, 20)
    assert day("20일", TODAY, "find") == date(2026, 12, 20)
    assert day("1월 5일", TODAY, "find") == date(2027, 1, 5)


def test_moving_by_weeks_keeps_the_weekday() -> None:
    assert day("다음 주", TODAY, "move") == date(2026, 12, 30)
    assert day("next week", TODAY, "move") == date(2026, 12, 30)
    assert day("来週", TODAY, "move") == date(2026, 12, 30)


def test_day_crosses_month_and_leap_year() -> None:
    assert day("내일", date(2028, 2, 28), "add") == date(2028, 2, 29)
    with pytest.raises(Unclear):
        day("다음 달 30일", date(2027, 1, 10), "add")
    assert day("다음 달 1일", date(2026, 12, 31), "add") == date(2027, 1, 1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 오전·오후가 없으면 1~6시는 오후, 7~11시는 오전, 12시는 낮이다
        ("3시", time(15)),
        ("세 시", time(15)),
        ("6시", time(18)),
        ("7시", time(7)),
        ("11시", time(11)),
        ("12시", time(12)),
        ("열두 시", time(12)),
        ("3시 반", time(15, 30)),
        ("세시 이십분", time(15, 20)),
        ("4시 5분", time(16, 5)),
        ("오전 3시", time(3)),
        ("새벽 5시", time(5)),
        ("아침 6시", time(6)),
        ("오후 7시", time(19)),
        ("저녁 7시", time(19)),
        ("밤 9시", time(21)),
        ("낮 12시", time(12)),
        ("낮 11시", time(11)),
        ("오전 12시", time(0)),
        ("15시", time(15)),
        ("15:20", time(15, 20)),
        ("9:30", time(9, 30)),
        ("정오", time(12)),
        ("3pm", time(15)),
        ("3 p.m.", time(15)),
        ("10:30 am", time(10, 30)),
        ("at 3", time(15)),
        ("3 o'clock", time(15)),
        ("half past three", time(15, 30)),
        ("7 in the evening", time(19)),
        ("noon", time(12)),
        ("12am", time(0)),
        ("午後3時", time(15)),
        ("三時", time(15)),
        ("朝7時半", time(7, 30)),
        ("夜8時", time(20)),
    ],
)
def test_clock(text: str, expected: time) -> None:
    assert clock(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "저녁에",
        "퇴근하고",
        "세 시간 뒤",
        "25시",
        "3시 70분",
        # 어느 날의 밤인지 갈린다
        "자정",
        "밤 12시",
        "밤 1시",
        "midnight",
        "3 people",
    ],
)
def test_clock_without_a_certain_time_is_none(text: str) -> None:
    assert clock(text) is None


def test_clock_uses_hint_only_without_its_own_marker() -> None:
    assert clock("7시", hint="저녁 약속") == time(19)
    assert clock("오전 7시", hint="저녁 약속") == time(7)
    # 7~11시는 모델이 문맥을 보고 고른 쪽을 따른다. 1~6시는 따르지 않는다
    assert clock("8시", guess="20:00") == time(20)
    assert clock("8시", guess="21:00") == time(8)
    assert clock("3시", guess="03:00") == time(15)


@pytest.mark.parametrize("text", ["30분 뒤", "30분 후에", "in 30 minutes", "30分後"])
def test_later(text: str) -> None:
    assert later(text, NOW) == NOW.replace(minute=30)


def test_later_hours_can_cross_midnight() -> None:
    night = NOW.replace(hour=23)

    assert later("두 시간 뒤", night) == datetime(2026, 12, 24, 1, 0, tzinfo=NOW.tzinfo)
    assert later("3시", NOW) is None
    assert later("3일 뒤", NOW) is None


def test_span() -> None:
    assert span("1시간 동안") == 60
    assert span("한 시간 반") == 90
    assert span("for 2 hours") == 120
    assert span("30分") == 30
    assert span("5시까지") is None


@pytest.mark.parametrize(
    ("text", "days"),
    [
        ("매일", 1), ("매주", 7), ("매주 월요일", 7), ("월요일마다", 7), ("격주", 14),
        ("3일마다", 3),
        ("사흘에 한 번", 3), ("이틀마다", 2), ("2주마다", 14), ("두 주에 한 번", 14),
        ("일주일마다", 7),
        ("every day", 1), ("every Monday", 7), ("every other week", 14), ("every 3 days", 3),
        ("every two weeks", 14), ("weekly", 7), ("毎日", 1), ("毎週", 7), ("3日ごと", 3),
        ("2週間ごと", 14), ("隔週", 14),
        ("매일 아침", 1), ("아침마다", 1), ("every morning", 1), ("every night", 1), ("毎朝", 1),
        ("毎晩", 1),
        ("매달", None), ("매월 5일", None), ("주말마다", None), ("평일마다", None), ("3일", None),
        ("월요일", None), ("every month", None), ("0일마다", None),
    ],
)  # fmt: skip
def test_repeat_days(text: str, days: int | None) -> None:
    assert every(text) == days


def test_repeat_count_is_not_a_date() -> None:
    for text in ("3일마다", "3日ごと", "하루 걸러", "every 3 days"):
        with pytest.raises(Unclear):
            day(text, date(2026, 12, 23), "add")
    assert day("내일부터 3일마다", date(2026, 12, 23), "add") == date(2026, 12, 24)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("내일 두 시 미팅 네 시 반으로 옮겨줘", ["두 시", "네 시 반"]),
        ("美容院を2時から5時に変更して", ["2時", "5時"]),
        ("change my haircut from 2 to 4", ["2", "4"]),
        ("push the 3pm call to 5:30", ["5:30", "3pm"]),
        ("두 시간 뒤에 시험 시작", []),
        ("move it to 4 people", []),
        ("call from 2 friends", []),
    ],
)
def test_clocks_in_a_sentence(text: str, found: list[str]) -> None:
    assert sorted(clocks(text)) == sorted(found)
