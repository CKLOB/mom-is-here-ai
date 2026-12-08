from typing import Literal

from pydantic import Field

from app.knowledge.sources import Category
from app.schemas import CamelModel
from app.style import StyleId


class ChatTurn(CamelModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(CamelModel):
    message: str = Field(min_length=1, max_length=2000, description="이번 사용자 메시지")
    history: list[ChatTurn] = Field(
        default=[], max_length=20, description="최근 대화. 오래된 것부터. server가 고른다"
    )
    style: StyleId = Field(description="안내 스타일 (AI-02)")


class ChatDelta(CamelModel):
    """SSE `delta` 이벤트. 답변 텍스트 조각이다. 이어 붙이면 답변 전체가 된다."""

    text: str


class ChatSource(CamelModel):
    id: str = Field(description="공통 지식 청크 id")
    title: str
    category: Category
    source_name: str
    source_url: str


class TaskCandidate(CamelModel):
    # 구조화 출력 스키마로도 쓰므로 길이 제약을 두지 않는다. 길이는 프롬프트로 정한다
    title: str = Field(description="작업 이름 (예: 수건 삶기)")
    due_hint: str | None = Field(
        default=None,
        description=(
            "답변에 나온 시점 표현 그대로 (예: 오늘 저녁, 이번 주말). 날짜 계산은 server가 한다"
        ),
    )


class ChatDone(CamelModel):
    """SSE `done` 이벤트. 스트림의 마지막 이벤트다."""

    sources: list[ChatSource] = Field(description="답변 근거로 넘긴 공통 지식 청크")
    task_candidates: list[TaskCandidate] = Field(description="사용자가 작업으로 등록할 만한 일")
