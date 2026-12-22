from pydantic import Field

from app.chat.schemas import ChatSource, TaskCandidate
from app.language import LanguageModel
from app.schemas import CamelModel
from app.style import StyleId


class GuideRequest(LanguageModel):
    question: str = Field(
        min_length=1,
        max_length=500,
        description="생활 질문이나 예정 작업 (예: 첫 이사 준비, 욕실 곰팡이 청소)",
    )
    environment: str | None = Field(
        default=None, max_length=500, description="사용자 환경 (예: 원룸, 드럼 세탁기, 반려묘)"
    )
    experience: str | None = Field(
        default=None, max_length=500, description="관련 경험 (예: 처음 해 봄, 지난번에 얼룩이 남음)"
    )
    style: StyleId = Field(description="안내 스타일 (AI-02)")


class GuideDone(CamelModel):
    """SSE `done` 이벤트. 스트림으로 보낸 가이드를 구조화한 결과다. 스트림의 마지막 이벤트다."""

    supplies: list[str] = Field(description="준비물")
    steps: list[str] = Field(description="단계별 안내. 순서대로")
    checklist: list[str] = Field(description="마친 뒤 확인할 항목")
    sources: list[ChatSource] = Field(description="가이드 근거로 넘긴 공통 지식 청크")
    task_candidates: list[TaskCandidate] = Field(description="사용자가 작업으로 등록할 만한 일")
