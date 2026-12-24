"""반복의 요일, 시각, 장소가 든 결과를 말하는 답 (#258). 2026-12-23은 수요일이다."""

from datetime import datetime

import pytest

from app.actions.results import ActionResult, agrees, fixed_answer
from app.calls.act import readable, tells
from app.calls.speech_text import to_speech

NOW = datetime.fromisoformat("2026-12-23T10:00:00+09:00")


def done(text: str, kind: str = "ADD_TASK") -> ActionResult:
    return ActionResult(kind=kind, status="DONE", text=text)


# server의 글 그대로다 (CKLOB/mom-is-here-server#320, ActionSupport.kt)
_ADDED = "'분리수거' 할 일을 추가했어요."
_NEXT = "반복하고 다음 예정일은 12월 24일이에요."
TWICE = done(f"{_ADDED} 매주 화요일, 목요일 20:00에 {_NEXT}")
PLACE = done(f"{_ADDED} 매주 화요일, 목요일 20:00에 {_NEXT} 장소: 1층 수거장")
DAILY = done(f"{_ADDED} 매일 20:00에 {_NEXT}")
THIRD = done(f"{_ADDED} 3일마다 {_NEXT}")
WEEKDAYS = done(f"{_ADDED} 매주 월요일, 화요일, 수요일, 목요일, 금요일에 {_NEXT}")
MON_SAT = done(f"{_ADDED} 매주 월요일, 화요일, 수요일, 목요일, 금요일, 토요일에 {_NEXT}")
MARKET = done(f"{_ADDED} 매주 목요일에 {_NEXT} 장소: 토요일 시장(오후 3시, 2층)")
FAIR = done(f"{_ADDED} 매주 목요일에 {_NEXT} 장소: 토요일 시장")
MEET = done("'민수 만나기'(12월 24일 15:00~16:00) 일정을 추가했어요. 장소: 강남역", "ADD_EVENT")
EXIT = done(
    "'민수 만나기'(12월 24일 15:00~16:00) 일정을 추가했어요. 장소: 강남역(2호선), 3번 출구",
    "ADD_EVENT",
)
CHANGED = done("'분리수거' 할 일을 고쳤어요. 바뀐 값: 반복 시각 21:30", "UPDATE_TASK")
# 바뀐 요일 (#267). server의 글 그대로다 (CKLOB/mom-is-here-server#324)
NEW_DAYS = done(
    "'분리수거' 할 일을 고쳤어요. 바뀐 값: 매주 수요일, 토요일 반복, 다음 예정일 12월 23일",
    "UPDATE_TASK",
)
NEW_ALL = done(
    "'분리수거' 할 일을 고쳤어요. 바뀐 값: 이름 '재활용', 매주 금요일 반복, 반복 시각 21:30, 다음 "
    "예정일 12월 25일",
    "UPDATE_TASK",
)
RENAMED = done(
    "'분리수거' 할 일을 고쳤어요. 바뀐 값: 이름 '재활용', 매일 반복, 반복 시각 21:30, 다음 예정일 "
    "12월 24일",
    "UPDATE_TASK",
)


@pytest.mark.parametrize(
    ("result", "answer"),
    [
        (TWICE, "매주 화요일이랑 목요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일 목요일 저녁 여덟 시에 분리수거 하는 걸로 추가했어."),
        (TWICE, "분리수거 매주 화, 목 저녁 8시로 넣어 뒀어. 다음은 12월 24일이야."),
        (TWICE, "매주 화요일이랑 목요일 오후 8시에 분리수거 넣어 뒀어. 내일부터 하면 돼."),
        (DAILY, "매일 저녁 8시에 분리수거 하는 걸로 넣어 뒀어."),
        (DAILY, "분리수거 매일 저녁 8시로 추가했어. 내일부터야."),
        (THIRD, "분리수거 3일마다 하는 걸로 넣어 뒀어."),
        (NEW_DAYS, "분리수거 매주 수요일이랑 토요일로 바꿔 뒀어."),
        (NEW_DAYS, "분리수거 매주 수요일이랑 토요일에 하는 걸로 바꿔 뒀어. 다음은 12월 23일이야."),
        (NEW_ALL, "분리수거를 재활용으로 바꾸고 매주 금요일 저녁 9시 반으로 고쳐 뒀어."),
        (WEEKDAYS, "평일만 분리수거 하는 걸로 추가했어."),
        (MON_SAT, "일요일 빼고 매일 분리수거 하는 걸로 추가했어."),
        (WEEKDAYS, "평일마다 분리수거 하는 걸로 추가했어."),
        (WEEKDAYS, "월요일부터 금요일까지 매주 분리수거 하는 걸로 추가했어."),
        (MARKET, "매주 목요일에 토요일 시장(오후 3시, 2층)에서 분리수거 하는 걸로 추가했어."),
        (PLACE, "매주 화요일 목요일 저녁 8시에 1층 수거장에서 분리수거 하는 걸로 넣어 뒀어."),
        (FAIR, "매주 목요일에 토요일 시장에서 분리수거 하는 걸로 추가했어."),
        (MEET, "내일 오후 3시에 강남역에서 민수 만나기 넣어 뒀어."),
        (MEET, "12월 24일 오후 3시부터 4시까지 강남역에서 민수 만나기 일정 추가했어."),
        (EXIT, "내일 오후 3시에 강남역(2호선), 3번 출구에서 민수 만나기 넣어 뒀어."),
        (CHANGED, "분리수거 저녁 9시 반으로 바꿔 뒀어."),
        (CHANGED, "분리수거 반복 시각을 오후 9시 30분으로 고쳤어."),
        (RENAMED, "분리수거를 재활용으로 이름 바꾸고 매일 저녁 9시 반으로 고쳤어."),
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
        (PLACE, "매주 화요일이랑 목요일 저녁 8시에 2층 수거장에서 분리수거 하게 넣어 뒀어."),
        (DAILY, "매일 저녁 7시에 분리수거 넣어 뒀어."),
        (WEEKDAYS, "주말마다 분리수거 하는 걸로 추가했어."),
        (TWICE, "일요일 빼고 매일 분리수거 넣어 뒀어."),
        (NEW_DAYS, "분리수거 매주 화요일이랑 토요일로 바꿔 뒀어."),
        (NEW_DAYS, "분리수거 평일만 하는 걸로 바꿔 뒀어."),
        (NEW_DAYS, "분리수거 매일 하는 걸로 바꿔 뒀어."),
        (NEW_ALL, "재활용 매주 금요일 저녁 8시로 바꿔 뒀어."),
        (CHANGED, "분리수거 저녁 10시로 바꿔 뒀어."),
        (MEET, "모레 오후 3시에 강남역에서 민수 만나기 넣어 뒀어."),
    ],
)
def test_wrong_days_and_times_are_not_kept(result: ActionResult, answer: str) -> None:
    assert not agrees(answer, [result], NOW.date())


@pytest.mark.parametrize(
    ("result", "answer"),
    [
        (TWICE, "분리수거 넣어 뒀어."),
        (DAILY, "저녁 8시에 분리수거 넣어 뒀어."),
        (THIRD, "분리수거 넣어 뒀어."),
        (CHANGED, "분리수거 바꿔 뒀어."),
        (NEW_DAYS, "분리수거 바꿔 뒀어."),
        (NEW_DAYS, "분리수거 매주 수요일로 바꿔 뒀어."),
        (NEW_ALL, "분리수거를 재활용으로 바꾸고 매주 금요일로 고쳐 뒀어."),
        (CHANGED, "분리수거 9시 반으로 바꿔 뒀어."),
        (EXIT, "내일 오후 3시에 강남역에서 민수 만나기 넣어 뒀어."),
        (TWICE, "매주 화요일 저녁 8시에 분리수거 넣어 뒀어."),
        (TWICE, "매주 화요일이랑 목요일 8시에 분리수거 넣어 뒀어."),
        (PLACE, "매주 화요일 목요일 저녁 8시에 분리수거 넣어 뒀어."),
        (MEET, "내일 오후 3시에 민수 만나기 넣어 뒀어."),
    ],
)
def test_calls_say_every_day_time_and_place(result: ActionResult, answer: str) -> None:
    assert not tells(answer, [result], NOW)


@pytest.mark.parametrize(
    ("result", "spoken"),
    [
        (
            PLACE,
            "'분리수거' 할 일을 추가했어요. 매주 화요일, 목요일 저녁 여덟 시에 반복하고 다음 "
            "예정일은 십이 월 이십사 일이에요. 장소: 일 층 수거장.",
        ),
        (
            DAILY,
            "'분리수거' 할 일을 추가했어요. 매일 저녁 여덟 시에 반복하고 다음 예정일은 십이 월 "
            "이십사 일이에요.",
        ),
        (CHANGED, "'분리수거' 할 일을 고쳤어요. 바뀐 값: 반복 시각 저녁 아홉 시 삼십 분."),
        (
            NEW_DAYS,
            "'분리수거' 할 일을 고쳤어요. 바뀐 값: 매주 수요일, 토요일 반복, 다음 예정일 십이 월 "
            "이십삼 일.",
        ),
        (
            NEW_ALL,
            "'분리수거' 할 일을 고쳤어요. 바뀐 값: 이름 '재활용', 매주 금요일 반복, 반복 시각 저녁 "
            "아홉 시 삼십 분, 다음 예정일 십이 월 이십오 일.",
        ),
        (
            MEET,
            "'민수 만나기'(십이 월 이십사 일 오후 세 시부터 오후 네 시까지) 일정을 추가했어요. "
            "장소: 강남역.",
        ),
    ],
)
def test_fixed_sentence_is_read_aloud(result: ActionResult, spoken: str) -> None:
    assert to_speech(readable(fixed_answer([result], "ko"))) == spoken


def test_chat_keeps_the_fixed_sentence_of_the_server() -> None:
    assert fixed_answer([PLACE], "ko") == f"{PLACE.text}."
