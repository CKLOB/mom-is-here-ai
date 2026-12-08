from typing import Literal

from pydantic import Field

from app.schemas import CamelModel

Topic = Literal["lifestyle", "advice", "expression"]


class InterviewTurn(CamelModel):
    question: str = Field(min_length=1, max_length=500, description="AI가 부모에게 한 질문")
    answer: str = Field(min_length=1, max_length=2000, description="부모의 답변 원문")


class InterviewNextRequest(CamelModel):
    turns: list[InterviewTurn] = Field(
        default_factory=list, max_length=30, description="지금까지의 인터뷰 기록 (시간순)"
    )


class InterviewNextResponse(CamelModel):
    finished: bool = Field(description="세 주제를 충분히 다뤄 인터뷰를 마쳐도 되면 true")
    question: str | None = Field(default=None, description="부모에게 할 다음 질문. 끝났으면 null")
    topic: Topic | None = Field(
        default=None, description="질문 주제: 생활 방식, 조언, 표현. 끝났으면 null"
    )


class ProfileDraftRequest(CamelModel):
    turns: list[InterviewTurn] = Field(
        min_length=1, max_length=30, description="전체 인터뷰 기록 (시간순)"
    )


class ProfileItem(CamelModel):
    text: str = Field(description="부모가 검토할 항목 요약")
    quotes: list[str] = Field(description="근거가 된 부모 답변 원문 인용. 1개 이상")


class ProfileDraft(CamelModel):
    lifestyle_tips: list[ProfileItem] = Field(description="생활 방식·생활 팁")
    advice: list[ProfileItem] = Field(description="자주 하는 조언")
    expression_traits: list[ProfileItem] = Field(description="말투·표현 특징")
