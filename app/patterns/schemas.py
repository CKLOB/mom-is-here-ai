from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True)


class TaskHistory(_Camel):
    task_type: str = Field(min_length=1, max_length=50, description="작업 종류 (예: 세탁)")
    user_interval_days: int | None = Field(
        default=None,
        ge=1,
        le=366,
        description="사용자가 설정한 주기(일). 있으면 이력보다 우선한다.",
    )
    completed_on: list[date] = Field(
        default_factory=list, max_length=1000, description="완료 날짜 이력. 순서와 중복은 상관없다."
    )


class PatternRequest(_Camel):
    tasks: list[TaskHistory] = Field(max_length=100)


class TaskPattern(_Camel):
    task_type: str
    interval_days: int | None = Field(description="반복 주기(일). 추정할 근거가 없으면 null")
    next_due_on: date | None = Field(description="다음 예정일. 주기나 최근 완료일이 없으면 null")
    kind: Literal["observed", "estimated"] = Field(
        description="observed: 사용자 설정이거나 규칙적인 이력이 충분함. estimated: 그 밖의 추정"
    )
    basis: Literal["user_set", "history", "none"] = Field(
        description="user_set: 사용자 설정 주기, history: 완료 이력의 간격 중앙값, none: 근거 없음"
    )
    confidence: float = Field(ge=0, le=1, description="0~1. 간격 수가 많고 고를수록 높다")
    sample_size: int = Field(ge=0, description="계산에 쓴 완료 간격 수")


class PatternResponse(_Camel):
    patterns: list[TaskPattern]
