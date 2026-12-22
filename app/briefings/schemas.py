import datetime as dt
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from app.language import LanguageModel
from app.schemas import CamelModel
from app.style import StyleId

ItemKind = Literal["supplies", "chore", "conflict", "outing"]


class CalendarEvent(CamelModel):
    title: str = Field(min_length=1, max_length=100, description="일정 제목")
    start: AwareDatetime = Field(description="시작 시각 (시간대 포함)")
    end: AwareDatetime | None = Field(
        default=None, description="종료 시각. 없으면 시작 시각만 쓴다"
    )
    location: str | None = Field(default=None, max_length=100, description="장소")

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.end is not None and self.end < self.start:
            raise ValueError("end는 start보다 빠를 수 없습니다")
        return self


class Weather(CamelModel):
    condition: Literal["clear", "cloudy", "rain", "snow"] = Field(description="대표 날씨")
    precipitation_chance: int | None = Field(default=None, ge=0, le=100, description="강수확률(%)")
    temp_min: float | None = Field(default=None, ge=-60, le=60, description="최저기온(℃)")
    temp_max: float | None = Field(default=None, ge=-60, le=60, description="최고기온(℃)")


class PendingTask(CamelModel):
    task_type: str = Field(min_length=1, max_length=50, description="작업 종류 (예: 세탁)")
    next_due_on: dt.date | None = Field(
        default=None, description="예정일. /v1/patterns 응답의 nextDueOn을 그대로 넣는다"
    )


class BriefingRequest(LanguageModel):
    date: dt.date = Field(description="브리핑 날짜")
    events: list[CalendarEvent] | None = Field(
        default=None, max_length=50, description="오늘 일정. null이면 캘린더 미연동"
    )
    weather: Weather | None = Field(default=None, description="선택 지역 날씨. null이면 미연동")
    tasks: list[PendingTask] = Field(
        default_factory=list, max_length=100, description="미완료·밀린 작업"
    )
    style: StyleId = Field(description="안내 스타일 (AI-02)")


class BriefingItem(CamelModel):
    id: str = Field(description="항목 키. 같은 입력이면 같다. 수락·제외 기록에 쓴다")
    kind: ItemKind = Field(
        description="supplies: 준비물, chore: 집안일, conflict: 일정 충돌, outing: 외출 준비"
    )
    title: str = Field(description="할 일")
    reason: str = Field(description="추천 근거")
    priority: Literal[1, 2, 3] = Field(description="1: 높음, 2: 보통, 3: 낮음")
    source: Literal["rule", "ai"] = Field(description="rule: 규칙 판단, ai: AI 제안")


class BriefingResponse(CamelModel):
    summary: str = Field(description="선택한 스타일로 쓴 한두 문장 요약")
    items: list[BriefingItem] = Field(description="우선순위 순. 중복은 제거된다")
