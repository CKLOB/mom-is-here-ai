"""말로 넣는 반복의 요일과 시각, 장소 (#258). 지금은 2026-12-23(수) 10:00이다."""

import time
from typing import Any

import pytest

from app.actions.said import place_said
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import CommandDraft, PlanDraft, Said, plan
from app.actions.when import new_weekdays, weekdays
from app.privacy import Mask
from evals.action_plan import NOW


def only(message: str, kind: str, title: str, /, **slots: str) -> dict[str, Any]:
    """모델이 말한 것(slots)을 이렇게 냈을 때 server에 보내는 값. 없는 값은 뺀다."""
    [command] = made(message, (kind, title, slots))
    out: dict[str, Any] = command.model_dump(mode="json", by_alias=True, exclude_none=True)
    return out


def made(
    message: str, *drafts: tuple[str, str, dict[str, str]], **patch: Any
) -> list[ActionCommand]:
    out = [
        CommandDraft.model_validate(
            {
                "kind": "UPDATE_EVENT" if kind == "UPDATE_TASK" else kind,
                "title": title,
                "said": [{"slot": k, "text": v} for k, v in slots.items()],
            }
        ).model_copy(update={"kind": kind})
        for kind, title, slots in drafts
    ]
    req = PlanRequest.model_validate({"message": message, "now": NOW} | patch)
    # 규칙이 넘기지 않은 말도 모델까지 간다
    return plan(
        req, lambda *_: PlanDraft(commands=out), lambda _: True, frozenset({"edit"})
    ).commands


TUE_THU = ["TUESDAY", "THURSDAY"]
WED_SAT = ["WEDNESDAY", "SATURDAY"]
MON_FRI = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY"]
MON_SAT = [*MON_FRI, "SATURDAY"]


@pytest.mark.parametrize(
    ("message", "days"),
    [
        ("매주 화요일 목요일", "화목"),
        ("매주 화요일이랑 목요일에", "화목"),
        ("매주 화요일하고 매주 목요일", "화목"),
        ("화요일 목요일마다", "화목"),
        ("매주 화, 목", "화목"),
        ("매주 화·목요일", "화목"),
        ("매주 월수금 8시", "월수금"),
        ("화목마다", "화목"),
        ("매주 월요일부터 금요일까지", "월화수목금"),
        ("매주 월~금", "월화수목금"),
        ("평일마다", "월화수목금"),
        ("주말마다", "토일"),
        ("월수금 저녁 7시마다", "월수금"),
        ("평일 아침마다", "월화수목금"),
        ("매주 주말", "토일"),
        ("매주 화요일 말고 목요일", "목"),
        ("매주 토요일 일 정리", "토"),
        ("일요일마다", "일"),
        ("every Tuesday and Thursday", "화목"),
        ("every Tuesday, Thursday, and Saturday", "화목토"),
        ("on Tuesdays and Thursdays", "화목"),
        ("every weekday", "월화수목금"),
        ("every week on Monday", "월"),
        ("毎週火曜と木曜", "화목"),
        ("毎週火・木曜日", "화목"),
        ("毎週土日", "토일"),
        # 빼고 말한 요일 (#267)
        ("일요일 빼고 매일", "월화수목금토"),
        ("일요일은 빼고 매일 저녁 8시", "월화수목금토"),
        ("일요일만 빼고 저녁 8시에 매일", "월화수목금토"),
        ("매일 저녁 8시에 일요일 빼고", "월화수목금토"),
        ("일요일을 제외한 매일", "월화수목금토"),
        ("수요일이랑 일요일 빼고 날마다", "월화목금토"),
        ("주말 빼고 매일", "월화수목금"),
        ("평일 빼고 매일", "토일"),
        ("평일만", "월화수목금"),
        ("평일에만 아침 7시", "월화수목금"),
        ("every day except Sunday", "월화수목금토"),
        ("daily except weekends", "월화수목금"),
        ("日曜以外毎日", "월화수목금토"),
        ("日曜日を除いて毎日", "월화수목금토"),
        # 뜻이 분명하지 않다
        ("이번 주 일요일 빼고 매일", ""),
        ("일요일 말고 매일", ""),
        ("매주 일요일 빼고", ""),
        ("공휴일 빼고 매일", ""),
        ("일요일이랑 공휴일 빼고 매일", ""),
        ("다음 주 평일만", ""),
        # 요일을 말하지 않았거나 매주가 아니다
        ("매주", ""),
        ("매일", ""),
        ("3일마다", ""),
        ("금요일부터 매주", ""),
        ("매주 수목원 가기", ""),
        ("매주 월 2회", ""),
        ("격주 화요일", ""),
        ("격주 화요일마다", ""),
        ("2주마다 화요일", ""),
        ("매달 첫째 주 화요일마다", ""),
        ("every other Tuesday", ""),
        ("the first Monday of every month", ""),
        ("隔週火曜", ""),
        ("다음 주 화요일", ""),
    ],
)
def test_weekdays_that_were_said(message: str, days: str) -> None:
    assert weekdays(message, message) == ["월화수목금토일".index(d) for d in days]


@pytest.mark.parametrize(
    "repeat", ["매주 화요일 목요일", "매주 화요일", "매주", "화요일 목요일", "매주 화요일 금요일"]
)
def test_weekdays_come_from_the_message_not_from_the_model(repeat: str) -> None:
    c = only(
        "매주 화요일 목요일 저녁 8시에 분리수거 넣어줘",
        "ADD_TASK",
        "분리수거",
        repeat=repeat,
        time="저녁 8시",
    )

    assert c == {
        "kind": "ADD_TASK",
        "title": "분리수거",
        "time": "20:00",
        "all": False,
        "weekdays": TUE_THU,
    }


def test_each_task_keeps_its_own_weekdays() -> None:
    trash, laundry = made(
        "매주 화요일 목요일 분리수거랑 토요일마다 빨래 넣어줘",
        ("ADD_TASK", "분리수거", {"repeat": "매주 화요일"}),
        ("ADD_TASK", "빨래", {"repeat": "토요일마다"}),
    )
    assert (trash.weekdays, laundry.weekdays) == (TUE_THU, ["SATURDAY"])

    first, second = made(
        "매주 화요일 8시랑 목요일 9시에 수영 넣어줘",
        ("ADD_TASK", "수영", {"repeat": "매주 화요일", "time": "8시"}),
        ("ADD_TASK", "수영", {"repeat": "매주 목요일", "time": "9시"}),
    )
    assert (first.weekdays, first.time) == (["TUESDAY"], "08:00")
    assert (second.weekdays, second.time) == (["THURSDAY"], "09:00")


_TWO = "매주 화요일엔 분리수거, 금요일엔 이불 빨래 할 일에 넣어줘"


@pytest.mark.parametrize("message", [_TWO, "분리수거는 매주 화요일, 이불 빨래는 금요일에 넣어줘"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("매주 화요일", "매주 금요일"),
        ("화요일", "금요일"),
        ("매주 화요일 금요일", "매주 화요일 금요일"),
        ("매주 화요일, 금요일", "매주 화요일, 금요일"),
        ("화요일 금요일", "화요일 금요일"),
        ("매주 화요일", "매주"),
        ("매주", "매주"),
    ],
)
def test_weekdays_of_two_tasks_are_not_mixed(message: str, first: str, second: str) -> None:
    trash, laundry = made(
        message,
        ("ADD_TASK", "분리수거", {"repeat": first}),
        ("ADD_TASK", "이불 빨래", {"repeat": second}),
    )

    assert (trash.weekdays, laundry.weekdays) == (["TUESDAY"], ["FRIDAY"])
    assert (trash.repeat_days, laundry.repeat_days) == (None, None)


@pytest.mark.parametrize(
    ("message", "tasks"),
    [
        (_TWO, [("분리수거", "매주 화요일엔", ["TUESDAY"]), ("이불 빨래", "금요일엔", ["FRIDAY"])]),
        (
            "매주 화요일엔 분리수거랑 설거지, 금요일엔 이불 빨래 할 일에 넣어줘",
            [
                ("분리수거", "매주 화요일 금요일", ["TUESDAY"]),
                ("설거지", "매주 화요일 금요일", ["TUESDAY"]),
                ("이불 빨래", "매주 화요일 금요일", ["FRIDAY"]),
            ],
        ),
        (
            "분리수거랑 설거지는 매주 화요일, 이불 빨래는 금요일에 넣어줘",
            [
                ("분리수거", "매주 화요일 금요일", ["TUESDAY"]),
                ("설거지", "매주 화요일 금요일", ["TUESDAY"]),
                ("이불 빨래", "매주 화요일 금요일", ["FRIDAY"]),
            ],
        ),
        (
            "매주 화요일 목요일엔 분리수거, 금요일엔 이불 빨래 할 일에 넣어줘",
            [
                ("분리수거", "매주 화요일 목요일 금요일", TUE_THU),
                ("이불 빨래", "매주 화요일 목요일 금요일", ["FRIDAY"]),
            ],
        ),
        (
            "일요일 빼고 매일 운동, 매주 금요일엔 이불 빨래 할 일에 넣어줘",
            [
                (
                    "운동",
                    "일요일 빼고 매일",
                    ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY"],
                ),
                ("이불 빨래", "매주 금요일", ["FRIDAY"]),
            ],
        ),
        (
            "매주 청소, 금요일에 이불 빨래 할 일에 넣어줘",
            [("청소", "매주", None), ("이불 빨래", None, None)],
        ),
        (
            "Add trash every Tuesday and laundry every Friday to my tasks",
            [
                ("trash", "every Tuesday and Friday", ["TUESDAY"]),
                ("laundry", "every Friday", ["FRIDAY"]),
            ],
        ),
        (
            "毎週火曜はゴミ出し、金曜は洗濯をやることに追加して",
            [("ゴミ出し", "毎週火曜", ["TUESDAY"]), ("洗濯", "金曜", ["FRIDAY"])],
        ),
    ],
)
def test_each_task_keeps_the_weekdays_beside_its_name(
    message: str, tasks: list[tuple[str, str | None, list[str] | None]]
) -> None:
    drafts = [
        ("ADD_TASK", title, {"repeat": repeat} if repeat else {}) for title, repeat, _ in tasks
    ]

    assert [c.weekdays for c in made(message, *drafts)] == [days for _, _, days in tasks]


def test_tasks_on_the_same_weekdays_keep_them() -> None:
    draft = {"repeat": "매주 화요일 목요일"}
    commands = made(
        "매주 화요일 목요일에 분리수거랑 이불 빨래 넣어줘",
        ("ADD_TASK", "분리수거", draft),
        ("ADD_TASK", "이불 빨래", draft),
    )

    assert [c.weekdays for c in commands] == [TUE_THU, TUE_THU]


def test_habit_told_before_an_order_is_not_added() -> None:
    habit = ("ADD_TASK", "친구 만나", {"repeat": "화요일마다", "location": "강남역에서"})
    order = ("ADD_EVENT", "치과", {"date": "내일", "time": "3시"})

    [c] = made("나 화요일마다 강남역에서 친구 만나. 내일 3시에 치과 넣어줘", habit, order)
    assert c.title == "치과"

    [c] = made("나 화요일마다 강남역에서 친구 만나. 할 일에 넣어줘", habit)
    assert c.weekdays == ["TUESDAY"]


@pytest.mark.parametrize(
    "kind",
    [
        "COMPLETE_TASK",
        "POSTPONE_TASK",
        "DELETE_TASK",
        "UPDATE_TASK",
        "DELETE_EVENT",
        "UPDATE_EVENT",
    ],
)
def test_habit_that_is_only_told_changes_nothing(kind: str) -> None:
    habit: tuple[str, str, dict[str, str]] = (kind, "헬스장 다녀", {})

    assert made("일요일 빼고 매일 저녁에 헬스장 다녀", habit) == []

    order = ("ADD_EVENT", "치과", {"date": "내일", "time": "3시"})
    commands = made("나 매일 저녁에 헬스장 다녀. 내일 3시에 치과 넣어줘", habit, order)
    assert [c.title for c in commands] == ["치과"]


@pytest.mark.parametrize("kind", ["CHECK_SHOPPING", "DELETE_SHOPPING", "DELETE_PANTRY"])
def test_food_that_is_bought_every_week_is_left_alone(kind: str) -> None:
    assert made("나 매주 토요일에 우유 사", (kind, "우유", {})) == []


@pytest.mark.parametrize(
    ("message", "title"),
    [
        ("빨래 다 했어", "빨래"),
        ("헬스장 다녀왔어", "헬스장"),
        ("분리수거 했어", "분리수거"),
        ("매일 하는 빨래 다 했어", "빨래"),
        ("나 매일 저녁에 헬스장 다녀. 오늘도 갔다 왔어", "헬스장"),
        ("I went to the gym", "gym"),
    ],
)
def test_task_that_is_done_is_completed(message: str, title: str) -> None:
    assert [c.title for c in made(message, ("COMPLETE_TASK", title, {}))] == [title]


def test_only_the_done_task_is_completed() -> None:
    commands = made(
        "나 매일 저녁에 헬스장 다녀. 빨래 다 했어",
        ("COMPLETE_TASK", "헬스장", {}),
        ("COMPLETE_TASK", "빨래", {}),
    )

    assert [c.title for c in commands] == ["빨래"]


def test_habit_told_as_an_answer_is_completed() -> None:
    history = [
        {"role": "user", "content": "할 일 완료로 해줘"},
        {"role": "assistant", "content": "어떤 거 말하는 거야?"},
    ]

    [c] = made("매일 하는 운동이야", ("COMPLETE_TASK", "운동", {}), history=history)

    assert (c.kind, c.title) == ("COMPLETE_TASK", "운동")


def test_plan_told_as_an_answer_is_added() -> None:
    draft = CommandDraft(kind="ADD_EVENT", title="미용실")
    asked = [
        {"role": "user", "content": "내일 미용실 일정 넣어줘"},
        {"role": "assistant", "content": "몇 시로 넣을까?"},
    ]

    def kinds(history: list[dict[str, str]]) -> list[str]:
        req = PlanRequest.model_validate(
            {"message": "미용실 내일 3시에 가", "now": NOW, "history": history}
        )
        out = plan(req, lambda *_: PlanDraft(commands=[draft]), lambda _: True)
        return [c.kind for c in out.commands]

    assert kinds(asked) == ["ADD_EVENT"]
    assert kinds([]) == []


@pytest.mark.parametrize(
    ("message", "repeat", "days", "every"),
    [
        ("매주 분리수거 넣어줘", "매주", None, 7),
        ("매일 분리수거 넣어줘", "매일", None, 1),
        ("3일마다 분리수거 넣어줘", "3일마다", None, 3),
        ("격주 화요일 분리수거 넣어줘", "격주 화요일", None, 14),
        ("매주 화요일 분리수거 넣어줘", "매주 화요일", ["TUESDAY"], None),
        # 모델이 지어낸 요일
        ("매주 분리수거 넣어줘", "매주 화요일", None, 7),
        ("분리수거 넣어줘", "매주 화요일", None, None),
        # 모델이 뺀 요일을 빠뜨렸다
        ("일요일 빼고 매일 분리수거 넣어줘", "매일", MON_SAT, None),
        ("일요일 빼고 매일 분리수거 넣어줘", "일요일 빼고", MON_SAT, None),
        # 다른 일의 매일이다
        ("매일 약 먹기랑 일요일 빼고 매일 분리수거 넣어줘", "매일", None, 1),
    ],
)
def test_repeat_is_weekdays_or_a_number_of_days(
    message: str, repeat: str, days: list[str] | None, every: int | None
) -> None:
    [c] = made(message, ("ADD_TASK", "분리수거", {"repeat": repeat}))

    assert (c.title, c.weekdays, c.repeat_days) == ("분리수거", days, every)


@pytest.mark.parametrize(
    ("message", "when", "first"),
    [
        # 첫날은 server가 시각까지 보고 정한다
        ("매주 화요일 목요일 분리수거 넣어줘", "화요일 목요일", None),
        ("매주 화요일 목요일 분리수거 넣어줘", "화요일", None),
        ("매주 화요일 목요일 분리수거 넣어줘", "매주 화요일", None),
        ("오늘부터 매주 화요일 목요일 분리수거 넣어줘", "오늘", None),
        ("1월 1일부터 매주 화요일 목요일 분리수거 넣어줘", "1월 1일", "2027-01-05"),
        ("다음 주부터 매주 화요일 목요일 분리수거 넣어줘", "다음 주", "2026-12-29"),
        ("다음 주 목요일부터 매주 화요일 목요일 분리수거 넣어줘", "다음 주 목요일", "2026-12-31"),
    ],
)
def test_first_day_is_sent_only_when_the_start_was_said(
    message: str, when: str, first: str | None
) -> None:
    c = only(message, "ADD_TASK", "분리수거", repeat="매주 화요일 목요일", date=when, time="8시")

    assert c.get("date") == first


@pytest.mark.parametrize(
    ("message", "title", "slots"),
    [
        ("매주 화요일 8시 수영 넣어줘", "수영", {"repeat": "매주 화요일", "time": "8시"}),
        ("매주 화요일 8시 수영 넣어줘", "매주 화요일 수영", {"time": "8시"}),
        ("매주 화요일 8시 수영 넣어줘", "매주 수영", {"date": "화요일", "time": "8시"}),
        ("매주 화요일 8시 수영 넣어줘", "수영", {"date": "매주 화요일", "time": "8시"}),
    ],
)
def test_repeating_event_is_a_task(message: str, title: str, slots: dict[str, str]) -> None:
    c = only(message, "ADD_EVENT", title, **slots)

    assert (c["kind"], c["title"], c["weekdays"], c["time"]) == (
        "ADD_TASK",
        "수영",
        ["TUESDAY"],
        "08:00",
    )


@pytest.mark.parametrize(
    ("message", "title"),
    [
        ("매달 1일 3시 회의 넣어줘", "매달 회의"),
        ("격주 화요일 3시 회의 넣어줘", "격주 회의"),
        ("내일 3시 매일유업 면접 넣어줘", "매일유업 면접"),
    ],
)
def test_event_that_cannot_repeat_stays_an_event(message: str, title: str) -> None:
    c = only(message, "ADD_EVENT", title, time="3시")

    assert (c["kind"], c["title"]) == ("ADD_EVENT", title)


@pytest.mark.parametrize(
    ("message", "title", "place", "expected"),
    [
        ("내일 3시에 강남역에서 민수 만나기 넣어줘", "민수 만나기", "강남역", "강남역"),
        ("내일 3시에 강남역에서 민수 만나기 넣어줘", "민수 만나기", "강남역에서", "강남역"),
        ("내일 3시에 강남역에서 민수 만나기 넣어줘", "강남역에서 민수 만나기", "강남역", "강남역"),
        ("내일 3시에 강남역에서 민수 만나기 넣어줘", "강남역 민수 만나기", "강남역", "강남역"),
        (
            "내일 3시에 강남역 2번 출구에서 민수 만나기 넣어줘",
            "민수 만나기",
            "강남역 2번 출구",
            "강남역 2번 출구",
        ),
        ("내일 3시에 민수 만나기 넣어줘 장소는 강남역", "민수 만나기", "강남역", "강남역"),
        ("Add meet Minsu at the library tomorrow at 3", "meet Minsu", "the library", "library"),
        ("明日3時に江南駅でミンスと会うのを予定に入れて", "ミンスと会う", "江南駅", "江南駅"),
        ("내일 3시에 엄마 집에서 저녁 먹는 일정 잡아줘", "저녁 먹기", "엄마 집에서", "엄마 집"),
        ("내일 3시에 집에서 회의 넣어줘", "회의", "집에서", "집"),
    ],
)
def test_place_of_an_event(message: str, title: str, place: str, expected: str) -> None:
    c = only(message, "ADD_EVENT", title, date="내일", time="3시", location=place)

    assert c["location"] == expected
    assert c["title"] == title.replace("강남역에서 ", "").replace("강남역 ", "")


@pytest.mark.parametrize(
    ("message", "title", "place", "kept"),
    [
        # 하지 않은 말
        ("내일 3시에 민수 만나기 넣어줘", "민수 만나기", "강남역", "민수 만나기"),
        # 장소인지 분명하지 않다. 말한 낱말을 잃지 않게 이름에 둔다
        ("내일 3시에 구민센터 수영 넣어줘", "수영", "구민센터", "구민센터 수영"),
        ("내일 3시에 구민센터 수영 넣어줘", "구민센터 수영", "구민센터", "구민센터 수영"),
        ("내일 3시에 회사에서 온 택배 받기 넣어줘", "택배 받기", "회사", "회사에서 온 택배 받기"),
        ("내일 7시에 집에서 가까운 식당 예약 넣어줘", "식당 예약", "집", "집에서 가까운 식당 예약"),
        ("내일 3시에 서울에서 부산까지 운전 넣어줘", "부산까지 운전", "서울", None),
        ("내일 3시에서 4시로 회의 넣어줘", "회의", "3시", "회의"),
        # 이름이 장소뿐이다
        ("내일 3시에 강남역에서 넣어줘", "강남역", "강남역", "강남역"),
    ],
)
def test_unclear_place_stays_in_the_title(
    message: str, title: str, place: str, kept: str | None
) -> None:
    c = only(message, "ADD_EVENT", title, date="내일", time="3시", location=place)

    assert "location" not in c
    assert c["title"] == kept or kept is None and "서울에서" in c["title"]


@pytest.mark.parametrize(
    ("message", "title", "expected"),
    [
        # 모델이 장소를 이름에만 두었다 (#267)
        ("엄마 집에서 저녁 먹는 일정", "엄마 집에서 저녁 먹는 일정", ("저녁 먹는 일정", "엄마 집")),
        ("강남역 2번 출구에서 회의", "강남역 2번 출구에서 회의", ("회의", "강남역 2번 출구")),
        # 장소인지, 어디까지가 장소인지 분명하지 않으면 이름에 둔다
        ("회사에서 온 택배 찾기", "회사에서 온 택배 찾기", None),
        ("쿠팡에서 주문한 책 받기", "쿠팡에서 주문한 책 받기", None),
        ("마트에서 파는 김치 사기", "마트에서 파는 김치 사기", None),
        ("회사에서 할 발표 준비", "회사에서 할 발표 준비", None),
        ("집에서 가까운 식당 예약", "집에서 가까운 식당 예약", None),
        ("서울에서 부산까지 운전", "서울에서 부산까지 운전", None),
        ("민수랑 강남역에서 밥 먹기", "민수랑 강남역에서 밥 먹기", None),
        ("민수 강남역에서 만나기", "민수 강남역에서 만나기", None),
        ("스타벅스 회의", "스타벅스 회의", None),
    ],
)
def test_place_that_was_left_in_the_title(
    message: str, title: str, expected: tuple[str, str] | None
) -> None:
    c = only(f"내일 3시에 {message} 넣어줘", "ADD_EVENT", title, date="내일", time="3시")

    assert (c["title"], c.get("location")) == (expected or (title, None))


def test_place_of_a_task_is_sent_only_when_it_repeats() -> None:
    slots = {"location": "1층 수거장", "time": "8시"}
    weekly = only(
        "매주 화요일 8시에 1층 수거장에서 분리수거 넣어줘",
        "ADD_TASK",
        "분리수거",
        repeat="매주 화요일",
        **slots,
    )
    assert (weekly["title"], weekly["location"]) == ("분리수거", "1층 수거장")

    once = only("내일 세탁소에서 옷 찾기 할 일에 넣어줘", "ADD_TASK", "옷 찾기", location="세탁소")
    assert "location" not in once and once["title"] == "세탁소에서 옷 찾기"


def test_place_of_an_earlier_event_is_not_reused() -> None:
    history = [{"role": "user", "content": "내일 3시에 강남역에서 민수 만나기 넣어줘"}]
    draft = ("ADD_EVENT", "치과", {"date": "모레", "time": "4시", "location": "강남역"})

    [c] = made("모레 4시에 치과 넣어줘", draft, history=history)

    assert (c.title, c.location) == ("치과", None)


def test_long_place_is_not_sent() -> None:
    place = "가" * 101
    c = only(f"내일 3시에 {place}에서 회의 넣어줘", "ADD_EVENT", "회의", location=place)

    assert len(c.get("location", "")) <= 100


@pytest.mark.parametrize(
    ("message", "slots", "expected"),
    [
        ("분리수거 9시로 바꿔줘", {"newTime": "9시"}, ("09:00", None)),
        ("분리수거 9시로 바꿔줘", {"time": "9시"}, ("09:00", None)),
        ("분리수거 저녁 9시로 옮겨줘", {"newTime": "저녁 9시"}, ("21:00", None)),
        ("분리수거 8시 말고 9시로 바꿔줘", {"time": "8시", "newTime": "9시"}, ("09:00", None)),
        # "매주 화요일"은 어느 할 일인지 말한 것이다. 요일 반복을 7일마다로 바꾸지 않는다
        (
            "매주 화요일 분리수거 9시로 바꿔줘",
            {"repeat": "매주 화요일", "newTime": "9시"},
            ("09:00", None),
        ),
        ("분리수거 매일 9시로 바꿔줘", {"repeat": "매일", "newTime": "9시"}, ("09:00", 1)),
        ("분리수거 매주로 바꿔줘", {"repeat": "매주"}, (None, 7)),
        ("분리수거 바꿔줘", {"newTime": "9시"}, (None, None)),
    ],
)
def test_new_time_of_a_repeating_task(
    message: str, slots: dict[str, str], expected: tuple[str | None, int | None]
) -> None:
    [c] = made(message, ("UPDATE_TASK", "분리수거", slots))

    assert (c.kind, c.new_time, c.repeat_days) == ("UPDATE_TASK", *expected)


@pytest.mark.parametrize(
    ("message", "slots", "expected"),
    [
        ("분리수거 수요일 토요일로 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("분리수거 매주 수요일 토요일로 바꿔줘", {"repeat": "매주 수요일 토요일"}, WED_SAT),
        # 모델이 요일을 빠뜨리거나 다른 칸에 넣었다
        ("분리수거 매주 수요일 토요일로 바꿔줘", {"repeat": "매주"}, WED_SAT),
        ("분리수거 수요일 토요일로 바꿔줘", {"repeat": "수요일"}, WED_SAT),
        ("분리수거 수요일 토요일로 바꿔줘", {"newDate": "수요일 토요일"}, WED_SAT),
        ("분리수거 요일을 수요일이랑 토요일로 바꿔줘", {"repeat": "수요일이랑 토요일"}, WED_SAT),
        ("분리수거 수요일 토요일에 하는 걸로 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("분리수거 수요일 토요일만 하게 바꿔줘", {"repeat": "수요일 토요일만"}, WED_SAT),
        # 앞의 요일은 어느 할 일인지 말한 것이다
        ("매주 화요일 분리수거 수요일 토요일로 바꿔줘", {"repeat": "매주 화요일"}, WED_SAT),
        ("화목 말고 수요일 토요일로 분리수거 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("분리수거 수요일로 바꿔줘", {"repeat": "수요일"}, ["WEDNESDAY"]),
        ("우유 추가하고 분리수거 수요일 토요일로 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("빨래하고 분리수거도 수요일 토요일로 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("분리수거 매일 말고 수요일 토요일로 바꿔줘", {"repeat": "수요일 토요일"}, WED_SAT),
        ("분리수거 화요일 말고 매주 수요일로 바꿔줘", {"repeat": "매주 수요일"}, ["WEDNESDAY"]),
        ("분리수거 평일로 바꿔줘", {"repeat": "평일"}, MON_FRI),
        ("분리수거 평일만 하는 걸로 바꿔줘", {"repeat": "평일만"}, MON_FRI),
        ("분리수거 일요일 빼고 매일로 바꿔줘", {"repeat": "일요일 빼고 매일"}, MON_SAT),
        ("분리수거 일요일 빼고 매일 하게 바꿔줘", {"repeat": "매일"}, MON_SAT),
        ("Change trash to Wednesday and Saturday", {"repeat": "Wednesday and Saturday"}, WED_SAT),
        ("Change trash to every Wednesday and Saturday", {"repeat": "every Wednesday"}, WED_SAT),
        ("分別を水曜と土曜に変えて", {"repeat": "水曜と土曜"}, WED_SAT),
    ],
)
def test_new_weekdays_of_a_repeating_task(
    message: str, slots: dict[str, str], expected: list[str]
) -> None:
    title = next(t for t in ("분리수거", "trash", "分別") if t in message)
    [c] = made(message, ("UPDATE_TASK", title, slots))

    assert (c.kind, c.title, c.weekdays, c.repeat_days) == ("UPDATE_TASK", title, expected, None)
    assert c.new_time is None


@pytest.mark.parametrize(
    ("message", "repeat"),
    [
        # 지금 요일을 몰라 바꾼 뒤의 요일 전체를 알 수 없다
        ("분리수거 토요일도 추가해줘", "토요일"),
        ("분리수거 매주 토요일도 하게 바꿔줘", "매주 토요일"),
        ("분리수거 매주 토요일도 하게 바꿔줘", "매주"),
        ("분리수거 토요일은 빼줘", "토요일"),
        ("분리수거 수요일은 빼는 걸로 바꿔줘", "수요일"),
        ("분리수거 수요일 토요일은 빼는 걸로 바꿔줘", "수요일 토요일"),
        ("분리수거 토요일에도 하게 바꿔줘", "토요일"),
        ("분리수거 토요일로 하루 더 추가해서 바꿔줘", "토요일"),
        ("분리수거 매주 수요일 토요일로 추가하게 바꿔줘", "매주 수요일 토요일"),
        ("Change trash to Saturday too", "Saturday"),
        ("분리수거 요일 하나 더 늘려서 토요일로 바꿔줘", "토요일"),
        ("분리수거 수요일 빼고 토요일 일요일로 바꿔줘", "토요일 일요일"),
        ("분리수거 월요일 말고 화요일 목요일로 바꿔줘", "화요일 목요일"),
        ("분리수거 월요일 대신 화요일 목요일로 바꿔줘", "화요일 목요일"),
        ("分別を土曜にも変えて", "土曜"),
        ("분리수거 토요일로 추가해줘", "토요일"),
        ("분리수거 화요일 말고 목요일로 바꿔줘", "목요일"),
        ("분리수거 화요일을 목요일로 바꿔줘", "목요일"),
        ("Move trash from Tuesday to Thursday", "Thursday"),
        ("Add Saturday to trash", "Saturday"),
        # 날짜이거나 둘 가운데 하나다
        ("분리수거 다음 주 수요일로 바꿔줘", "수요일"),
        ("분리수거 수요일이나 토요일로 바꿔줘", "수요일이나 토요일"),
        # 바꿀 요일이 아니다
        ("수요일 토요일 분리수거 이름 바꿔줘", "수요일 토요일"),
    ],
)
def test_unclear_new_weekdays_are_left_out(message: str, repeat: str) -> None:
    commands = made(message, ("UPDATE_TASK", "분리수거", {"repeat": repeat}))

    assert [c for c in commands if c.weekdays or c.repeat_days] == []


@pytest.mark.parametrize("answer", ["토요일", "매주 토요일", "토요일로", "토요일도"])
def test_one_day_after_asking_to_add_it_is_not_every_day(answer: str) -> None:
    """추가하려던 요일만 다시 말한 것일 수 있다. 그것만 보내면 나머지 요일이 사라진다."""
    history = [
        {"role": "user", "content": "분리수거 토요일도 추가하게 바꿔줘"},
        {"role": "assistant", "content": "그거 어떻게 바꿔 줄까?"},
    ]

    [c] = made(answer, ("UPDATE_TASK", "분리수거", {"repeat": "토요일"}), history=history)

    assert (c.weekdays, c.repeat_days) == (None, None)


def test_one_day_that_the_model_read_as_a_date_is_not_weekly() -> None:
    [c] = made("분리수거 수요일로 바꿔줘", ("UPDATE_TASK", "분리수거", {"newDate": "수요일"}))

    assert c.weekdays is None


@pytest.mark.parametrize(
    ("message", "slots", "expected"),
    [
        (
            "분리수거 수요일 토요일 저녁 9시로 바꿔줘",
            {"repeat": "수요일 토요일", "newTime": "저녁 9시"},
            (WED_SAT, "21:00", None),
        ),
        # 수요일에 하는 것의 시각만 바꾸라는 말일 수 있다
        (
            "분리수거 매주 수요일 9시로 바꿔줘",
            {"repeat": "매주 수요일", "newTime": "9시"},
            (None, "09:00", None),
        ),
        (
            "분리수거 수요일 9시로 바꿔줘",
            {"repeat": "수요일", "newTime": "9시"},
            (None, "09:00", None),
        ),
        (
            "매주 화요일 목요일 분리수거 9시로 바꿔줘",
            {"repeat": "매주 화요일 목요일", "newTime": "9시"},
            (None, "09:00", None),
        ),
        (
            "분리수거를 재활용으로 바꾸고 수요일 토요일로 바꿔줘",
            {"repeat": "수요일 토요일", "newTitle": "재활용"},
            (WED_SAT, None, "재활용"),
        ),
    ],
)
def test_new_weekdays_with_other_changes(
    message: str, slots: dict[str, str], expected: tuple[list[str] | None, str | None, str | None]
) -> None:
    [c] = made(message, ("UPDATE_TASK", "분리수거", slots))

    assert (c.weekdays, c.new_time, c.new_title) == expected


def test_each_changed_task_keeps_its_own_weekdays() -> None:
    trash, laundry = made(
        "분리수거는 수요일 토요일로 바꾸고 빨래는 화요일 금요일로 바꿔줘",
        ("UPDATE_TASK", "분리수거", {"repeat": "수요일 토요일"}),
        ("UPDATE_TASK", "빨래", {"repeat": "화요일 금요일"}),
    )

    assert (trash.weekdays, laundry.weekdays) == (WED_SAT, ["TUESDAY", "FRIDAY"])


@pytest.mark.parametrize("answer", ["수요일 토요일", "수요일 토요일로", "매주 수요일 토요일"])
def test_new_weekdays_can_be_the_answer_to_a_question(answer: str) -> None:
    history = [
        {"role": "user", "content": "분리수거 토요일도 추가하게 바꿔줘"},
        {"role": "assistant", "content": "그거 어떻게 바꿔 줄까?"},
    ]

    [c] = made(answer, ("UPDATE_TASK", "분리수거", {"repeat": "수요일 토요일"}), history=history)

    assert c.weekdays == WED_SAT


@pytest.mark.parametrize(
    "piece",
    [
        *("화요일 ", " ", "매주 ", "화", "every tuesday, ", "火", "주말 "),
        *("일요일 빼고 ", "매일 저녁 ", "수요일로 ", "to tuesday "),
    ],
)
def test_long_messages_are_read_quickly(piece: str) -> None:
    message = (piece * 2000)[:2000]
    started = time.perf_counter()

    weekdays(message, message)

    new_weekdays(message, message)
    place_said("강남역", message)

    assert time.perf_counter() - started < 1


def test_masked_address_comes_back_as_the_place() -> None:
    """밖으로 나가는 글에서 가린 주소는 되돌아온 값으로 장소가 된다 (#257)."""
    place = "서울시 강남구 테헤란로 12"
    mask = Mask()

    def llm(system: str, prompt: str) -> PlanDraft:
        hidden = mask.hide(prompt)
        assert place not in hidden and "[주소1]에서" in hidden
        said = [Said(slot="time", text="3시"), Said(slot="location", text="[주소1]")]
        draft = CommandDraft(kind="ADD_EVENT", title="[주소1]에서 민수 만나기", said=said)
        return mask.show_in(PlanDraft(commands=[draft]))

    message = f"내일 3시에 {place}에서 민수 만나기 넣어줘"
    [c] = plan(PlanRequest.model_validate({"message": message, "now": NOW}), llm).commands

    assert (c.title, c.location) == ("민수 만나기", place)


@pytest.mark.parametrize(
    ("answer", "slot"), [("9시로", "newTime"), ("9시", "time"), ("저녁 9시", "time")]
)
def test_new_time_can_be_the_answer_to_a_question(answer: str, slot: str) -> None:
    history = [
        {"role": "user", "content": "분리수거 할 일 바꿔줘"},
        {"role": "assistant", "content": "그거 어떻게 바꿔 줄까?"},
    ]

    [c] = made(
        answer, ("UPDATE_TASK", "분리수거", {slot: answer.removesuffix("로")}), history=history
    )

    assert c.new_time == ("21:00" if "저녁" in answer else "09:00")
