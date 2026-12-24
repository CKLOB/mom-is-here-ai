"""고치기 명령에서 지금 때와 새 때를 가르기 (#225). 초안은 실제 모델이 낸 오답의 모양이다."""

from typing import Any

import pytest

from app.actions.schemas import ActionCommand
from app.actions.service import PlanDraft, plan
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
def test_weekday_of_a_weekly_task(message: str, repeat: str) -> None:
    c = only(message, {"kind": "ADD_TASK", "title": "분리수거", "repeatText": repeat})

    # 첫날은 시각까지 보고 server가 정한다 (#258)
    assert (c.weekdays, c.repeat_days, c.date) == (["MONDAY"], None, None)


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("김치 냉장고에 넣어야 돼", {"kind": "ADD_TASK", "title": "김치 냉장고에 넣기"}),
        ("김치 냉장고에 넣어야 돼", {"kind": "ADD_PANTRY", "title": "김치"}),
        ("오늘 회의가 취소됐어", {"kind": "DELETE_EVENT", "title": "회의", "dateText": "오늘"}),
        ("The meeting got cancelled", {"kind": "DELETE_EVENT", "title": "meeting"}),
        ("掃除しなくちゃ", {"kind": "ADD_TASK", "title": "掃除"}),
        (
            "나 화요일마다 강남역에서 친구 만나",
            {"kind": "ADD_TASK", "title": "친구 만나", "repeatText": "화요일마다"},
        ),
        ("나 내일 강남역에서 친구 만나", {"kind": "ADD_EVENT", "title": "친구 만나"}),
        ("나 매주 토요일에 장 봐", {"kind": "ADD_SHOPPING", "title": "장"}),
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


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        (
            "내일 요가 여섯시 반으로 늦춰줄래",
            {"title": "요가", "newDateText": "내일", "newTimeText": "여섯시 반"},
            ("2026-12-24", None, None, "18:30"),
        ),
        # 날짜에 "금요일 저녁"이 통째로 왔고 모델이 시각을 계산하지 않았다
        (
            "금요일 저녁 모임 9시로 미뤄줘",
            {"title": "모임", "dateText": "금요일 저녁", "newTimeText": "9시"},
            ("2026-12-25", None, None, "21:00"),
        ),
        # 모델이 새 시각을 빠뜨렸다
        (
            "金曜の会議五時にずらして",
            {"title": "会議", "newDateText": "金曜"},
            ("2026-12-25", None, None, "17:00"),
        ),
        (
            "push tomorrow's yoga to 6",
            {"title": "yoga", "newDateText": "tomorrow", "newTimeText": "6"},
            ("2026-12-24", None, None, "18:00"),
        ),
    ],
)
def test_postponing_to_a_time_is_an_event(
    message: str, draft: dict[str, Any], expected: tuple[Any, ...]
) -> None:
    draft = {"kind": "POSTPONE_TASK"} | draft

    assert only(message, draft).kind == "UPDATE_EVENT"
    assert when(message, draft) == expected


def test_postponing_to_a_day_is_left_to_the_server() -> None:
    draft = {"kind": "POSTPONE_TASK", "title": "상담", "newDateText": "1월 3일"}

    assert only("상담 1월 3일로 미뤄주세요", draft).kind == "POSTPONE_TASK"


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        ("매일 아침 여덟시에", {"repeatText": "매일 아침", "timeText": "여덟시"}, "08:00"),
        ("매일 아침 여덟시에", {"repeatText": "매일", "timeText": "여덟시"}, "08:00"),
        ("매일 여덟시에", {"repeatText": "매일", "timeText": "여덟시"}, "08:00"),
        ("매일 새벽 다섯 시에", {"repeatText": "매일 새벽", "timeText": "다섯 시"}, "05:00"),
        ("아침마다 여섯 시에", {"repeatText": "아침마다", "timeText": "여섯 시"}, "06:00"),
        ("오늘 오전 9시에", {"dateText": "오늘 오전", "timeText": "9시"}, "09:00"),
        ("매일 저녁 여덟시에", {"repeatText": "매일 저녁", "timeText": "여덟시"}, "20:00"),
        ("매일 밤 열 시에", {"repeatText": "매일 밤", "timeText": "열 시"}, "22:00"),
        ("내일 오후에 9시로", {"dateText": "내일 오후", "timeText": "9시"}, "21:00"),
        ("every morning at 6", {"repeatText": "every morning", "timeText": "6"}, "06:00"),
        ("at 8 every morning", {"repeatText": "every morning", "timeText": "8"}, "08:00"),
        ("at 8 in the morning", {"timeText": "8"}, "08:00"),
        ("every night at 9", {"repeatText": "every night", "timeText": "9"}, "21:00"),
        ("毎朝6時に", {"repeatText": "毎朝", "timeText": "6時"}, "06:00"),
        ("明日の夜9時に", {"dateText": "明日の夜", "timeText": "9時"}, "21:00"),
    ],
)
def test_part_of_day_is_kept_wherever_the_model_put_it(
    message: str, draft: dict[str, Any], expected: str
) -> None:
    """약 시간이 반나절 어긋나면 안 된다. 지금은 오전 10시다."""
    draft = {"kind": "ADD_TASK", "title": "약 먹기"} | draft

    assert only(f"{message} 약 먹기 할 일에 넣어줘", draft).time == expected


def test_part_of_day_of_something_else_does_not_move_the_time() -> None:
    moved = {"kind": "UPDATE_EVENT", "title": "회의", "newTimeText": "2시"}
    assert (
        only("내일 아침 회의 2시로 미뤄줘", moved | {"dateText": "내일 아침"}).new_time == "14:00"
    )
    # 새 날짜에 붙은 말이 지금 날짜의 것보다 먼저다
    both = {"dateText": "내일 아침", "newDateText": "금요일 저녁", "newTimeText": "7시"}
    message = "내일 아침 회의 금요일 저녁으로 미뤄줘 7시로"
    assert only(message, moved | both).new_time == "19:00"


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        (
            "美容院を2時から5時に変更して",
            {"title": "美容院", "newTimeText": "5時"},
            (None, "14:00", None, "17:00"),
        ),
        # 두 시각이 한 칸에 왔다
        (
            "美容院を2時から5時に変更して",
            {"title": "美容院", "newTimeText": "2時から5時", "newTime": "17:00"},
            (None, "14:00", None, "17:00"),
        ),
        (
            "내일 두 시 미팅 네 시로 옮겨줘",
            {"title": "미팅", "dateText": "내일", "newTimeText": "네 시"},
            ("2026-12-24", "14:00", None, "16:00"),
        ),
        (
            "Move my 3pm call to 5",
            {"title": "call", "newTimeText": "5"},
            (None, "15:00", None, "17:00"),
        ),
        (
            "세 시 상담 금요일로 옮겨줘",
            {"title": "상담", "newDateText": "금요일"},
            (None, "15:00", "2026-12-25", None),
        ),
        (
            "열한 시 회의 한 시로 바꿔줘",
            {"title": "회의", "timeText": "열한 시", "newTimeText": "한 시"},
            (None, "11:00", None, "13:00"),
        ),
        (
            "회의 금요일 저녁 9시로 옮겨줘",
            {"title": "회의", "newDateText": "금요일", "newTimeText": "9시"},
            (None, None, "2026-12-25", "21:00"),
        ),
    ],
)
def test_time_the_model_left_out_is_found(
    message: str, draft: dict[str, Any], expected: tuple[Any, ...]
) -> None:
    assert when(message, {"kind": "UPDATE_EVENT"} | draft) == expected


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        # 다른 일의 시각이다
        ("3시에 손님 오는데 회의 5시로 바꿔줘", {"newTimeText": "5시"}),
        ("3時に出かけるけど회의を5時に変えて", {"newTimeText": "5時"}),
        # 시작과 끝인지 지금과 새 시각인지 모른다
        ("회의 5시부터 7시까지로 바꿔줘", {"newTimeText": "5시"}),
    ],
)
def test_time_of_something_else_is_not_the_old_time(message: str, draft: dict[str, Any]) -> None:
    c = only(message, UPDATE | draft)

    assert (c.time, c.new_time) == (None, "17:00")


def test_times_are_not_mixed_between_commands() -> None:
    model = Model(
        {"kind": "DELETE_EVENT", "title": "회의", "timeText": "3시"},
        {"kind": "UPDATE_EVENT", "title": "치과", "newTimeText": "5시"},
    )

    _, moved = plan(req("3시 회의 지우고 치과 5시로 바꿔줘"), model).commands

    assert (moved.time, moved.new_time) == (None, "17:00")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("change my haircut from 2 to 4", ("haircut", None, "14:00", None, "16:00")),
        ("can you move my class from 3 to 5:30?", ("class", None, "15:00", None, "17:30")),
        ("book club should be on saturday instead", ("book club", None, None, "2026-12-26", None)),
        ("The dinner should be at 7 instead", ("dinner", None, None, None, "19:00")),
    ],
)  # fmt: skip
def test_plain_change_is_kept_when_the_model_finds_nothing(
    message: str, expected: tuple[Any, ...]
) -> None:
    [c] = plan(req(message), lambda s, p: PlanDraft(commands=[]), lambda m: True).commands

    got = (c.title, c.date, c.time, c.new_date and str(c.new_date), c.new_time)
    assert c.kind == "UPDATE_EVENT" and got == expected


@pytest.mark.parametrize(
    "message",
    [
        "I should be at home on saturday instead",
        "my friend moved from 2 to 4 cats",
        "dinner should be simple tonight",
        "should the meeting be on friday instead?",
        "how do i change a tire from start to end",
    ],
)
def test_other_talk_is_not_a_plain_change(message: str) -> None:
    nothing = PlanDraft(commands=[])

    assert plan(req(message), lambda s, p: nothing, lambda m: True).commands == []


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("my meeting got moved to four", {"title": "meeting", "newTimeText": "four"}),
        ("회의가 네 시로 바뀌었대", {"newTimeText": "네 시"}),
        ("회의 네 시로 바뀌었어", {"newTimeText": "네 시"}),
        ("회의 금요일로 미뤄졌어", {"kind": "POSTPONE_TASK", "newDateText": "금요일"}),
        ("나 회의 금요일로 옮겼어", {"newDateText": "금요일"}),
        ("会議が4時に変わったらしい", {"title": "会議", "newTimeText": "4時"}),
        ("歯医者は4時になったよ", {"title": "歯医者", "newTimeText": "4時"}),
        ("무는 샀고 배추는 아직", {"kind": "ADD_SHOPPING", "title": "배추"}),
        ("무는 샀고 배추는 못 샀어", {"kind": "ADD_SHOPPING", "title": "배추"}),
        ("I got milk but not the eggs yet", {"kind": "ADD_SHOPPING", "title": "eggs"}),
        ("大根は買ったけど白菜はまだ", {"kind": "ADD_SHOPPING", "title": "白菜"}),
    ],
)
def test_news_of_a_change_or_what_is_left_is_not_an_order(
    message: str, draft: dict[str, Any]
) -> None:
    assert commands(message, UPDATE | draft) == []


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("회의 시간 바뀌었어 다섯 시로", {"newTimeText": "다섯 시"}),
        ("내일 회의 시간 바뀌었어 11시로 고쳐 놔", {"newTimeText": "11시"}),
        ("My meeting got moved to four, please update it", {"title": "meeting"}),
        ("배추는 아직 못 샀으니까 장보기에 넣어줘", {"kind": "ADD_SHOPPING", "title": "배추"}),
    ],
)
def test_change_with_an_order_is_an_order(message: str, draft: dict[str, Any]) -> None:
    kind = draft.get("kind", "UPDATE_EVENT")

    assert only(message, UPDATE | draft).kind == kind


def test_two_pills_at_the_same_hour_keep_their_part_of_day() -> None:
    draft = {"kind": "ADD_TASK", "title": "약 먹기", "timeText": "8시"}
    model = Model(draft | {"repeatText": "매일 아침"}, draft | {"repeatText": "매일 저녁"})

    pills = plan(req("매일 아침 8시랑 저녁 8시에 약 먹기 넣어줘"), model).commands

    assert [c.time for c in pills] == ["08:00", "20:00"]


EGGS = {"kind": "ADD_SHOPPING", "title": "계란"}
CLEANED = {"kind": "COMPLETE_TASK", "title": "청소"}


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("언니가 계란 좀 사 오라 그래써", EGGS),
        ("언니가 계란 좀 사 오라 그랬어", EGGS),
        ("계란 좀 사오라 했어", EGGS),
        ("엄마가 계란 좀 사오라 해써", EGGS),
        ("동생이 계란 좀 사다 달래써", EGGS),
        ("동생이 계란 좀 사다 달래", EGGS),
        ("할머니가 계란 가져가라 하셔써", EGGS),
        ("할머니가 계란 가져가라고 하셨어", EGGS),
        ("남편이 계란 좀 사 오라던데", EGGS),
        ("엄마가 계란 사 오랬어", EGGS),
        ("동생이 '장보기에 계란 넣어줘'라고 하더라", EGGS),
        ("친구가 토요일에 보자 그래써", {"kind": "ADD_EVENT", "title": "친구"}),
        ("아빠가 내일 병원 예약하라 그러네", {"kind": "ADD_TASK", "title": "병원 예약"}),
        ("팀장님이 회의 세 시로 옮기라 그랬어", UPDATE | {"newTimeText": "세 시"}),
        ("친구가 약속 취소하래", {"kind": "DELETE_EVENT", "title": "약속"}),
        ("룸메가 청소 다 했대", CLEANED),
        ("동생이 청소 끝냈다고 했어", CLEANED),
        ("엄마가 계란 샀대", {"kind": "CHECK_SHOPPING", "title": "계란"}),
        ("my sister told me to get eggs", EGGS | {"title": "eggs"}),
        ("mom says buy more rice", EGGS | {"title": "rice"}),
        ("My sister said, add eggs to the list", EGGS | {"title": "eggs"}),
        ("My sister told me to cancel the trip", {"kind": "DELETE_EVENT", "title": "trip"}),
        ("My roommate said she cleaned the kitchen", CLEANED | {"title": "kitchen"}),
        ("姉に卵買ってきてって言われた", EGGS | {"title": "卵"}),
        ("母が牛乳買ってこいって", EGGS | {"title": "牛乳"}),
        ("弟が部屋を掃除したって言ってた", CLEANED | {"title": "掃除"}),
        ("母に卵買ってきてって言われたんだけど", EGGS | {"title": "卵"}),
        ("姉が卵買ってきてって言ってたからさ", EGGS | {"title": "卵"}),
        ("父に卵買ってきてって頼まれちゃって", EGGS | {"title": "卵"}),
        ("卵買ってきてって言われたので", EGGS | {"title": "卵"}),
        ("母に卵買ってきてって言われたけど牛乳も買ってきてって", EGGS | {"title": "牛乳"}),
        ("弟が部屋を掃除したって言ってたけど", CLEANED | {"title": "掃除"}),
    ],
)
def test_words_of_someone_else_are_not_an_order(message: str, draft: dict[str, Any]) -> None:
    assert commands(message, draft) == []
    # 확인을 기다릴 때는 규칙이 거르지 않아 모델까지 간다
    assert plan(req(message, pending="'우유' 지우기"), Model(draft)).commands == []


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("엄마가 우유 사 오래 장보기에 넣어줘", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("장보기에 우유 넣어줘 엄마가 사 오래", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("엄마 줄 우유 장보기에 넣어줘 언니가 사 오래", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("엄마가 우유 사 오라고 했어 장보기에 추가해줘", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("엄마 줄 우유 장보기에 넣어줘 오래 둘 거야", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("장보기에 우유 넣어줘 사 오라고 했어", {"kind": "ADD_SHOPPING", "title": "우유"}),
        ("언니가 못 온대 저녁 약속 취소해줘", {"kind": "DELETE_EVENT", "title": "저녁 약속"}),
        ("엄마가 청소하래서 청소 다 했어", CLEANED),
        ("언니가 계란 사 오라 그래서 계란 샀어", {"kind": "CHECK_SHOPPING", "title": "계란"}),
        ("내가 계란 넣으라고 했잖아", EGGS),
        ("계란 넣으라고 했잖아", EGGS),
        ("I said add eggs to the list", EGGS | {"title": "eggs"}),
        ("엄마 이불 빨래 다 했어", {"kind": "COMPLETE_TASK", "title": "이불 빨래"}),
        ("형광등 청소 다 했대", CLEANED),
        ("내일 9시에 약 먹으라고 말해 줘", {"kind": "ADD_TASK", "title": "약"}),
        ("Mom said we need milk, add it to my list", {"kind": "ADD_SHOPPING", "title": "milk"}),
        ("mom said we need milk add milk to my list", {"kind": "ADD_SHOPPING", "title": "milk"}),
        ("my sister told me to get eggs so put them on the list", EGGS | {"title": "eggs"}),
        ("母が牛乳買ってきてって リストに入れて", {"kind": "ADD_SHOPPING", "title": "牛乳"}),
        ("友達に薬飲んでって言って", {"kind": "ADD_TASK", "title": "薬"}),
        ("姉に言われた卵をリストに追加して", EGGS | {"title": "卵"}),
        # 통화 전사는 쉼표가 빠질 수 있다
        ("母にネギ買ってきてって言われたから買い物リストに入れて", EGGS | {"title": "ネギ"}),
        ("母に卵買ってきてって言われたので買い物リストに追加して", EGGS | {"title": "卵"}),
        (
            "友達が来られないって言ってるから土曜の約束消して",
            {"kind": "DELETE_EVENT", "title": "約束"},
        ),
        ("先生に薬飲んでって言われたからやることに入れて", {"kind": "ADD_TASK", "title": "薬"}),
        ("姉が卵買ってきてって言ってたからリストに入れといて", EGGS | {"title": "卵"}),
        ("父に電球買ってきてって言われたんで買い物リストに入れて", EGGS | {"title": "電球"}),
        ("母に牛乳買ってきてって頼まれたけどリストに入れといて", EGGS | {"title": "牛乳"}),
        ("姉に薬飲んでって言われてやることに追加して", {"kind": "ADD_TASK", "title": "薬"}),
        ("卵買ってきてって頼まれたからリストに入れて", EGGS | {"title": "卵"}),
        (
            "母に卵買ってきてって言われた、リストに入れて、牛乳も買ってきてって",
            EGGS | {"title": "卵"},
        ),
        ("母に掃除してって言われたから掃除したよ", CLEANED | {"title": "掃除"}),
    ],
)
def test_own_words_beside_someone_elses_are_kept(message: str, draft: dict[str, Any]) -> None:
    assert only(message, draft).kind == draft["kind"]


@pytest.mark.parametrize(
    ("message", "date"),
    [
        ("주말에 청소하고 왔어", "주말에"),
        # 모델이 날짜를 빠뜨려도 이번 말에서 찾는다
        ("주말에 청소하고 왔어", ""),
        ("월요일에 청소했어", "월요일"),
        ("어제 청소했어", "어제"),
        ("지난주에 청소했어", "지난주에"),
        ("지난주에 청소했어", ""),
        ("I did the 청소 on Monday", "Monday"),
        ("Did the 청소 over the weekend", "the weekend"),
        ("週末に청소したよ", "週末"),
        # 뒤의 시킨 말은 다른 일이다
        ("어제 청소했어 우유 추가해줘", "어제"),
    ],
)
def test_done_on_a_past_day_is_not_done_today(message: str, date: str) -> None:
    assert commands(message, CLEANED | {"dateText": date}) == []


def test_past_day_is_found_without_a_title() -> None:
    assert commands("어제 할 일 다 했어", {"kind": "COMPLETE_TASK", "all": True}) == []


@pytest.mark.parametrize(
    ("message", "date"),
    [
        ("청소 다 했어", ""),
        ("오늘 청소했어", "오늘"),
        ("어제 못 한 청소 다 했어", "어제"),
        ("내일 모임 청소 다 했어", "내일"),
        ("금요일 모임 청소 다 했어", "금요일"),
        ("이번 달 청소 다 했어", "이번 달"),
        ("어제 청소한 거 완료 처리해줘", "어제"),
    ],
)
def test_done_now_is_kept(message: str, date: str) -> None:
    assert only(message, CLEANED | {"dateText": date}).kind == "COMPLETE_TASK"


_DENTIST = [
    {"role": "user", "content": "내일 3시에 치과 넣어줘"},
    {"role": "assistant", "content": "내일 오후 3시에 치과 넣어 뒀어."},
]


@pytest.mark.parametrize(
    "text", ["4시", "4시로", "오늘 4시", "오늘", "2026-12-23", "치과", "아니 4시로 바꿔줘", ""]
)
@pytest.mark.parametrize("slot", ["date", "newDate"])
def test_date_that_was_not_said_is_dropped(slot: str, text: str) -> None:
    """날짜가 아닌 글자에 모델이 계산한 오늘이 붙으면 다른 날의 일정을 찾지 못한다 (#267)."""
    draft = UPDATE | {"title": "치과", "newTimeText": "4시"}
    draft |= {f"{slot}Text": text, slot: "2026-12-23"}

    assert when("아니 4시로 바꿔줘", draft, history=_DENTIST) == (None, None, None, "16:00")


@pytest.mark.parametrize(
    ("message", "text", "expected"),
    [
        ("아니 4시로 바꿔줘", "내일", "2026-12-24"),
        ("크리스마스 회식 4시로 바꿔줘", "크리스마스", "2026-12-25"),
        ("크리스마스에 있는 회식 4시로 바꿔줘", "크리스마스에", "2026-12-25"),
    ],
)
def test_date_that_was_said_is_kept(message: str, text: str, expected: str) -> None:
    draft = UPDATE | {"title": "회식", "dateText": text, "date": "2026-12-25", "newTimeText": "4시"}

    assert when(message, draft, history=_DENTIST)[0] == expected
