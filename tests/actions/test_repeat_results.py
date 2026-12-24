"""반복의 요일, 시각, 장소가 든 결과를 말하는 답 (#258). 2026-12-23은 수요일이다."""

from datetime import datetime

import pytest

from app.actions.results import ActionResult, agrees, fixed_answer
from app.calls.act import readable, tells
from app.calls.speech_text import to_speech

NOW = datetime.fromisoformat("2026-12-23T10:00:00+09:00")


def done(text: str, kind: str = "ADD_TASK") -> ActionResult:
    return ActionResult(kind=kind, status="DONE", text=text)


TWICE = done(
    "'분리수거' 할 일을 추가했어요. 매주 화요일, 목요일 20:00에 반복하고 다음 예정일은 12월 "
    "24일이에요."
)
WEEKLY = done("'분리수거' 할 일을 추가했어요. 매주 화요일 20:30, 다음은 29일.")
DAILY = done("'약' 할 일을 추가했어요. 매일 20:00에 반복하고 다음 예정일은 12월 23일이에요.")
WEEKDAYS = done("'약' 할 일을 추가했어요. 매주 월·화·수·목·금요일 08:00에 반복해요.")
PLACE = done(
    "'분리수거' 할 일을 추가했어요. 매주 화요일, 목요일 20:00에 '1층 수거장'에서 하고 다음은 "
    "12월 24일이에요."
)
MEET = done("'민수 만나기'(12월 24일 15:00~16:00, 장소: 강남역) 일정을 추가했어요.", "ADD_EVENT")
CHANGED = done("'분리수거' 할 일을 바꿨어요. 매주 화요일, 목요일 21:00에 반복해요.", "UPDATE_TASK")


@pytest.mark.parametrize(
    ("result", "answer"),
    [
        (TWICE, "매주 화요일이랑 목요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일 목요일 저녁 여덟 시에 분리수거 하는 걸로 추가했어."),
        (TWICE, "분리수거 매주 화, 목 저녁 8시로 넣어 뒀어. 다음은 12월 24일이야."),
        (TWICE, "매주 화요일이랑 목요일 오후 8시에 분리수거 넣어 뒀어. 내일부터 하면 돼."),
        (WEEKLY, "매주 화요일 저녁 8시 반에 분리수거 넣어 뒀어."),
        (DAILY, "매일 저녁 8시에 약 먹는 걸로 넣어 뒀어."),
        (WEEKDAYS, "평일마다 아침 8시에 약 먹는 걸로 추가했어."),
        (PLACE, "매주 화요일 목요일 저녁 8시에 1층 수거장에서 분리수거 하는 걸로 넣어 뒀어."),
        (MEET, "내일 오후 3시에 강남역에서 민수 만나기 넣어 뒀어."),
        (CHANGED, "분리수거 매주 화요일이랑 목요일 저녁 9시로 바꿔 뒀어."),
    ],
)
def test_right_answers_are_kept(result: ActionResult, answer: str) -> None:
    assert agrees(answer, [result], NOW.date())
    assert tells(answer, [result], NOW)


@pytest.mark.parametrize(
    ("result", "answer"),
    [
        (TWICE, "매주 수요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일이랑 금요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일이랑 목요일 저녁 9시에 분리수거 넣어 뒀어."),
        (WEEKLY, "매주 월요일 저녁 8시 반에 분리수거 넣어 뒀어."),
        (WEEKDAYS, "주말마다 아침 8시에 약 먹는 걸로 추가했어."),
    ],
)
def test_wrong_days_and_times_are_not_kept(result: ActionResult, answer: str) -> None:
    assert not agrees(answer, [result], NOW.date())


@pytest.mark.parametrize(
    ("result", "answer"),
    [
        (TWICE, "분리수거 넣어 뒀어."),
        (DAILY, "저녁 8시에 약 먹는 걸로 넣어 뒀어."),
        (TWICE, "매주 화요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일이랑 목요일 8시에 분리수거 넣어 뒀어."),
        (PLACE, "매주 화요일 목요일 저녁 8시에 분리수거 넣어 뒀어."),
        (MEET, "내일 오후 3시에 민수 만나기 넣어 뒀어."),
    ],
)
def test_calls_say_every_day_time_and_place(result: ActionResult, answer: str) -> None:
    assert not tells(answer, [result], NOW)


def test_fixed_sentence_is_read_aloud() -> None:
    assert to_speech(readable(fixed_answer([TWICE], "ko"))) == (
        "'분리수거' 할 일을 추가했어요. 매주 화요일, 목요일 저녁 여덟 시에 반복하고 다음 예정일은 "
        "십이 월 이십사 일이에요."
    )
