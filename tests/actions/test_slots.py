"""고치기 명령에서 지금 때와 새 때를 가르기 (#225). 초안은 실제 모델이 낸 오답의 모양이다."""

from typing import Any

import pytest

from app.actions.schemas import ActionCommand
from app.actions.service import plan
from tests.actions.test_plan import Model, req

UPDATE = {"kind": "UPDATE_EVENT", "title": "회의"}


def commands(message: str, draft: dict[str, Any], **patch: Any) -> list[ActionCommand]:
    """규칙이 거른 말도 판단 모델이 넘겼다고 본다."""
    return plan(req(message, **patch), Model(draft), lambda m: True).commands


def only(message: str, draft: dict[str, Any], **patch: Any) -> ActionCommand:
    [command] = commands(message, draft, **patch)
    return command


def when(message: str, draft: dict[str, Any], **patch: Any) -> tuple[Any, ...]:
    c = only(message, draft, **patch)
    return (c.date and str(c.date), c.time, c.new_date and str(c.new_date), c.new_time)


@pytest.mark.parametrize(
    ("message", "title", "date", "time", "expected"),
    [
        ("내일 치과 4시로 바꿔줘", "치과", "내일", "4시", ("2026-12-24", None, None, "16:00")),
        ("아니 4시로 바꿔줘", None, None, "4시", (None, None, None, "16:00")),
        (
            "내일 회의 시간 네 시로 좀 밀어 줘",
            "회의",
            "내일",
            "네 시",
            ("2026-12-24", None, None, "16:00"),
        ),
        (
            "金曜の会議五時にずらして",
            "会議",
            "金曜",
            "五時",
            ("2026-12-25", None, None, "17:00"),
        ),
        ("회의 금요일로 옮겨줘", "회의", "금요일", None, (None, None, "2026-12-25", None)),
        (
            "Move Friday's meeting to 4",
            "meeting",
            "Friday",
            "4",
            ("2026-12-25", None, None, "16:00"),
        ),
        ("move my dentist to friday", "dentist", "friday", None, (None, None, "2026-12-25", None)),
        # 날짜와 시각이 붙어 있으면 함께 옮긴다
        (
            "회의 금요일 4시로 옮겨줘",
            "회의",
            "금요일",
            "4시",
            (None, None, "2026-12-25", "16:00"),
        ),
        (
            "会議を金曜の五時に変更して",
            "会議",
            "金曜",
            "五時",
            (None, None, "2026-12-25", "17:00"),
        ),
        (
            "move the meeting to friday at 4",
            "meeting",
            "friday",
            "4",
            (None, None, "2026-12-25", "16:00"),
        ),
        (
            "오늘 저녁 약속 8시로 미뤄줘",
            "저녁 약속",
            "오늘",
            "저녁 8시",
            ("2026-12-23", None, None, "20:00"),
        ),
    ],
)
@pytest.mark.parametrize("slots", ["old", "new", "both"])
def test_one_spoken_time_goes_to_the_right_slot_wherever_the_model_put_it(
    message: str,
    title: str | None,
    date: str | None,
    time: str | None,
    expected: tuple[Any, ...],
    slots: str,
) -> None:
    draft: dict[str, Any] = {"kind": "UPDATE_EVENT", "title": title}
    if slots != "new":
        draft |= {"dateText": date, "timeText": time}
    if slots != "old":
        draft |= {"newDateText": date, "newTimeText": time}

    assert when(message, draft) == expected


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(
    ("message", "old", "new"),
    [
        ("오늘 3시 회의 4시로 바꿔줘", "3시", "4시"),
        ("회의 세 시에서 네 시로 바꿔줘", "세 시", "네 시"),
        ("회의 3시 말고 4시야", "3시", "4시"),
        ("Meeting is at 4 now, not 3", "3", "4"),
        ("Move the meeting from 3 to 4", "3", "4"),
        ("会議を三時から四時に変更して", "三時", "四時"),
        ("三時の会議を四時にして", "三時", "四時"),
    ],
)
def test_old_and_new_times_are_not_swapped(message: str, old: str, new: str, swapped: bool) -> None:
    pair = (
        {"timeText": new, "newTimeText": old} if swapped else {"timeText": old, "newTimeText": new}
    )

    _, at, _, new_at = when(message, UPDATE | {"title": None} | pair)

    assert (at, new_at) == ("15:00", "16:00")


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        # 어느 쪽인지 말에 없는데 모델이 두 칸에 다 넣었다
        ("회의 4시 변경", {"timeText": "4시", "newTimeText": "4시"}),
        # 새 때를 지난 대화에서 가져왔다
        ("그 회의 바꿔줘", {"newTimeText": "4시", "newDateText": "금요일"}),
        # 원래 시각을 몰라 계산할 수 없다
        ("회의 30분 뒤로 미뤄줘", {"newTimeText": "30분 뒤"}),
        ("회의 한 시간 미뤄줘", {"newTimeText": "한 시간"}),
    ],
)
def test_unclear_new_time_is_left_empty(message: str, draft: dict[str, Any]) -> None:
    history = [{"role": "user", "content": "금요일 4시에 뭐 있었지"}]

    assert when(message, UPDATE | draft, history=history)[2:] == (None, None)


@pytest.mark.parametrize(
    ("message", "title", "draft", "date", "new_date"),
    [
        ("오늘 빨래 내일로 넘겨줘", "빨래", {"dateText": "내일"}, None, "2026-12-24"),
        (
            "오늘 빨래 내일로 넘겨줘",
            "빨래",
            {"dateText": "내일", "newDateText": "오늘"},
            "2026-12-23",
            "2026-12-24",
        ),
        (
            "화분은 토요일에 돌볼게 그때로 넘겨 줘",
            "화분",
            {"dateText": "토요일", "newDateText": "그때"},
            None,
            "2026-12-26",
        ),
        ("점검 하루만 미루자", "점검", {"dateText": "하루만"}, None, "2026-12-24"),
    ],
)
def test_postponing_uses_the_same_rule(
    message: str, title: str, draft: dict[str, Any], date: str | None, new_date: str
) -> None:
    got = when(message, {"kind": "POSTPONE_TASK", "title": title} | draft)

    assert (got[0], got[2]) == (date, new_date)


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("30분 뒤에 가스 점검 할 일로 넣어줘", {"dateText": "30분 뒤"}),
        ("30분 뒤에 가스 점검 할 일로 넣어줘", {}),
        ("30분 뒤에 가스 점검 할 일로 넣어줘", {"timeText": "30분"}),
        ("Remind me about the 가스 점검 in 30 minutes", {}),
        ("30分後に가스 점검をリマインドして", {}),
    ],
)
def test_minutes_from_now_are_found_wherever_the_model_put_them(
    message: str, draft: dict[str, Any]
) -> None:
    got = when(message, {"kind": "ADD_TASK", "title": "가스 점검"} | draft)

    assert got[:2] == ("2026-12-23", "10:30")


def test_minutes_after_something_else_are_not_from_now() -> None:
    got = when("밥 먹고 30분 뒤에 약 먹기 할 일로 넣어줘", {"kind": "ADD_TASK", "title": "약 먹기"})

    assert got[:2] == (None, None)


@pytest.mark.parametrize(
    ("message", "repeat"),
    [
        ("매주 월요일 분리수거 할 일로 넣어줘", "매주 월요일"),
        ("매주 월요일 분리수거 할 일로 넣어줘", "매주"),
        ("월요일마다 분리수거 할 일로 넣어줘", "월요일마다"),
        ("Add 분리수거 to my tasks every Monday", "every Monday"),
        ("毎週月曜に분리수거をやることに追加して", "毎週月曜"),
    ],
)
def test_first_day_of_a_weekly_task(message: str, repeat: str) -> None:
    c = only(message, {"kind": "ADD_TASK", "title": "분리수거", "repeatText": repeat})

    assert (c.repeat_days, str(c.date)) == (7, "2026-12-28")


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("김치 냉장고에 넣어야 돼", {"kind": "ADD_TASK", "title": "김치 냉장고에 넣기"}),
        ("김치 냉장고에 넣어야 돼", {"kind": "ADD_PANTRY", "title": "김치"}),
        ("오늘 회의가 취소됐어", {"kind": "DELETE_EVENT", "title": "회의", "dateText": "오늘"}),
        ("The meeting got cancelled", {"kind": "DELETE_EVENT", "title": "meeting"}),
        ("掃除しなくちゃ", {"kind": "ADD_TASK", "title": "掃除"}),
    ],
)
def test_news_and_duties_are_not_orders_even_if_the_model_says_so(
    message: str, draft: dict[str, Any]
) -> None:
    assert commands(message, draft) == []


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("청소 좀 해야겠다 할일에 넣어줘", {"kind": "ADD_TASK", "title": "청소"}),
        ("샴푸 다 썼네 사야겠다 적어 둘래", {"kind": "ADD_SHOPPING", "title": "샴푸"}),
        ("내일 회식 취소됐다 달력에서 없애야지", {"kind": "DELETE_EVENT", "title": "회식"}),
        ("회의 취소됐으니까 지워줘", {"kind": "DELETE_EVENT", "title": "회의"}),
    ],
)
def test_news_with_an_order_is_an_order(message: str, draft: dict[str, Any]) -> None:
    assert only(message, draft).kind == draft["kind"]


def test_odd_text_from_the_model_does_not_break() -> None:
    draft = {"timeText": "3시(", "dateText": "[a-", "newTimeText": "4시", "newDateText": " "}

    assert when("회의 4시로 바꿔줘", UPDATE | draft)[3] == "16:00"
