from typing import Literal

from pydantic import Field

from app.language import LanguageModel
from app.schemas import CamelModel
from app.style import StyleId


class NagSituation(CamelModel):
    task: str = Field(min_length=1, max_length=100, description="할 일 (예: 분리수거)")
    overdue_days: int = Field(default=0, ge=0, le=365, description="예정일에서 지난 일수")
    context: str | None = Field(
        default=None, max_length=500, description="추가 상황 (예: 오늘 밤이 수거일)"
    )


class NagRequest(LanguageModel):
    situation: NagSituation
    style: StyleId = Field(description="안내 스타일 (AI-02)")
    intensity: Literal[1, 2, 3] = Field(description="1: 가볍게, 2: 분명하게, 3: 단호하게")


class NagResponse(CamelModel):
    text: str = Field(description="알림에 바로 쓸 요청 언어 문구")
