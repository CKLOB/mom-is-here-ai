"""말로 넣는 반복의 요일과 시각, 장소 (#258). 지금은 2026-12-23(수) 10:00이다."""

import time
from typing import Any

import pytest

from app.actions.said import place_said
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import CommandDraft, PlanDraft, Said, plan
from app.actions.when import weekdays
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
    commands = plan(req, lambda *_: PlanDraft(commands=out), groups=frozenset({"edit"})).commands
    return commands


TUE_THU = ["TUESDAY", "THURSDAY"]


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


@pytest.mark.parametrize("piece", ["화요일 ", " ", "매주 ", "화", "every tuesday, ", "火", "주말 "])
def test_long_messages_are_read_quickly(piece: str) -> None:
    message = (piece * 2000)[:2000]
    started = time.perf_counter()

    weekdays(message, message)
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
