import datetime as dt
from typing import Literal

from pydantic import AwareDatetime, Field

from app.actions.results import ActionKind
from app.chat.schemas import ChatTurn
from app.language import LanguageModel
from app.schemas import CamelModel

# java.time.DayOfWeek의 이름. 월요일부터다
Weekday = Literal["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]
DeviceApp = Literal["MAP_ROUTE", "MAP_SEARCH", "TAXI", "TRAIN", "VIDEO", "SHOPPING"]


class ActionIngredient(CamelModel):
    name: str
    quantity: str | None = Field(default=None, description="말한 분량 그대로 (예: 반 모)")


def _unsaid(value: object) -> bool:
    return value is None


class DeviceTrain(CamelModel):
    from_: str | None = Field(default=None, alias="from", exclude_if=_unsaid)
    to: str | None = Field(default=None, exclude_if=_unsaid)
    date: dt.date | None = Field(default=None, exclude_if=_unsaid)
    time: str | None = Field(default=None, exclude_if=_unsaid, description="HH:mm")
    people: int | None = Field(default=None, exclude_if=_unsaid)


class DeviceItem(CamelModel):
    name: str
    quantity: int | None = Field(default=None, exclude_if=_unsaid)
    options: list[str] | None = Field(default=None, exclude_if=_unsaid)


class ActionDevice(CamelModel):
    """폰이 실행하는 명령의 값 (#238). 말하지 않은 값은 없다. 전화번호를 담는 값은 없다."""

    name: str | None = Field(
        default=None, exclude_if=_unsaid, description="문자나 전화를 받을 사람을 부른 말"
    )
    body: str | None = Field(
        default=None,
        exclude_if=_unsaid,
        description="보낼 문자나 AI가 전화로 전할 말. 사용자가 한 말로만 되어 있다",
    )
    app: DeviceApp | None = Field(default=None, exclude_if=_unsaid, description="OPEN_APP이 열 앱")
    destination: str | None = Field(default=None, exclude_if=_unsaid)
    query: str | None = Field(default=None, exclude_if=_unsaid)
    train: DeviceTrain | None = Field(default=None, exclude_if=_unsaid)
    store: str | None = Field(default=None, exclude_if=_unsaid)
    items: list[DeviceItem] | None = Field(default=None, exclude_if=_unsaid)
    am_pm_unclear: bool | None = Field(
        default=None,
        exclude_if=_unsaid,
        description="알람 시각이 오전인지 오후인지 말하지 않았으면 true",
    )


class ActionCommand(CamelModel):
    """사용자가 시킨 일 하나. AI는 id를 모르고 이름과 날짜만 말한다. 대상은 server가 찾는다."""

    kind: ActionKind = Field(description="CONFIRM·CANCEL·UNDO는 앞 결과에 대한 말이다")
    title: str | None = Field(
        default=None, description="일이나 물건의 이름. null이면 말하지 않았거나 all이다"
    )
    date: dt.date | None = Field(
        default=None, description="추가할 날. 고치거나 지울 때는 대상을 찾는 날"
    )
    time: str | None = Field(
        default=None,
        description=(
            "HH:mm. date와 쓰임이 같다. UPDATE_EVENT에서는 지금 시작 시각이고, 반복하는 "
            "ADD_TASK에서는 반복할 시각이다"
        ),
    )
    end_time: str | None = Field(
        default=None, description="HH:mm. ADD_EVENT의 끝 시각, UPDATE_EVENT의 새 끝 시각"
    )
    new_title: str | None = Field(default=None, description="고칠 이름")
    new_date: dt.date | None = Field(default=None, description="옮기거나 미룰 날")
    new_time: str | None = Field(
        default=None,
        description="옮기거나 미룰 시각. HH:mm. UPDATE_TASK에서는 반복의 새 시각이다",
    )
    quantity: str | None = Field(default=None, description="말한 수량 그대로 (예: 2개, 한 판)")
    repeat_days: int | None = Field(
        default=None,
        description=(
            "며칠마다 반복하는지. ADD_TASK와 UPDATE_TASK에서 반복을 말했을 때만 있다 (매주는 7). "
            "weekdays가 있으면 없다"
        ),
    )
    weekdays: list[Weekday] | None = Field(
        default=None,
        exclude_if=_unsaid,
        description=(
            "매주 반복하는 요일. 월요일부터 차례대로다. ADD_TASK에서 요일을 말한 반복이면 있다. "
            "이때 date는 언제부터인지 따로 말했을 때만 있고 이 요일 가운데 하나다. "
            "UPDATE_TASK에서는 바꾼 뒤의 요일 전체다. 일부만 더하거나 빼는 말이면 없다"
        ),
    )
    location: str | None = Field(
        default=None,
        max_length=100,
        exclude_if=_unsaid,
        description=(
            "사용자가 말한 장소. ADD_EVENT와 반복하는 ADD_TASK에서 말했을 때만 있고 title에는 없다"
        ),
    )
    all: bool = Field(default=False, description="여러 개를 한 번에 뜻하는지")
    # ACTION_GROUPS로 켠 묶음만 쓴다. 말하지 않았으면 응답에서 뺀다
    body: str | None = Field(
        default=None,
        exclude_if=_unsaid,
        description=(
            "올리거나 보낼 글. 사용자가 한 말로만 되어 있다. CHECK_GUIDE_ITEM에서는 표시할 항목이다"
        ),
    )
    person: str | None = Field(
        default=None, exclude_if=_unsaid, description="받을 사람을 부른 말 (예: 엄마)"
    )
    amount: int | None = Field(default=None, exclude_if=_unsaid, description="매달 내는 금액(원)")
    day_of_month: int | None = Field(
        default=None, exclude_if=_unsaid, description="매달 내는 날. 1~31이고 말일은 31이다"
    )
    ingredients: list[ActionIngredient] | None = Field(
        default=None, exclude_if=_unsaid, description="가족 레시피의 재료 전체"
    )
    steps: list[str] | None = Field(
        default=None, exclude_if=_unsaid, description="가족 레시피의 만드는 순서 전체"
    )
    device: ActionDevice | None = Field(
        default=None,
        exclude_if=_unsaid,
        description="폰이 실행하는 명령의 값. deviceCapabilities를 보냈을 때만 있다",
    )


class PlanRequest(LanguageModel):
    message: str = Field(min_length=1, max_length=2000, description="이번 사용자 메시지")
    history: list[ChatTurn] = Field(
        default=[],
        max_length=20,
        description=(
            "최근 대화. 오래된 것부터. '그거' 같은 말을 풀 때와, 빠진 것을 되물은 답이나 "
            "'계란도'처럼 이어진 말을 앞 요청과 합칠 때만 마지막 6개를 쓴다"
        ),
    )
    now: AwareDatetime = Field(description="지금 (시간대 포함). 날짜는 한국 시각으로 센다")
    pending: str | None = Field(
        default=None,
        max_length=1000,
        description="확인을 기다리는 일의 글. 없으면 '응'은 명령이 아니다",
    )
    can_undo: bool = Field(default=False, description="방금 한 일을 되돌릴 수 있는지")
    device_capabilities: list[str] | None = Field(
        default=None,
        description=(
            "폰이 할 수 있다고 앱이 알린 일. 없으면 폰이 실행하는 명령을 만들지 않는다. 빈 "
            "목록이거나 목록에 없는 일이어도 명령은 만들고, 할 수 있는지는 server가 정한다"
        ),
    )


class PlanResponse(CamelModel):
    commands: list[ActionCommand] = Field(
        max_length=5, description="말한 차례대로. 시킨 일이 없으면 빈 목록"
    )
    truncated: bool = Field(
        default=False,
        description=(
            "시킨 일이 5개를 넘어 뒤의 것을 뺐는지. `/v1/chat`의 `actionsTruncated`로 그대로 "
            "넘기면 답변이 나머지는 하지 못했다고 말한다"
        ),
    )
