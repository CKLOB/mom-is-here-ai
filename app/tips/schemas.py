from typing import Literal

from pydantic import Field

from app.language import LanguageModel
from app.schemas import CamelModel
from app.tips.pii import PiiType

Reliability = Literal["verified", "needs_check", "risky"]
SafetyTopic = Literal["gas", "electricity", "chemicals", "food"]


class TipReviewRequest(LanguageModel):
    title: str = Field(min_length=1, max_length=100, description="노하우 제목")
    body: str = Field(min_length=1, max_length=5000, description="노하우 본문")


class PiiFinding(CamelModel):
    type: PiiType = Field(
        description="rrn: 주민등록번호, phone: 전화번호, email: 이메일, "
        "account: 계좌번호, address: 번지·동호수·도로명 주소"
    )
    field: Literal["title", "body"] = Field(description="발견한 필드")
    start: int = Field(description="필드 원문에서 시작 위치 (유니코드 코드 포인트 기준, 포함)")
    end: int = Field(description="필드 원문에서 끝 위치 (유니코드 코드 포인트 기준, 제외)")


class TipReviewResponse(CamelModel):
    pii_findings: list[PiiFinding] = Field(description="개인정보 위치. 필드별 글 순서")
    masked_title: str = Field(description="개인정보를 [전화번호] 같은 이름으로 가린 제목")
    masked_body: str = Field(description="개인정보를 가린 본문")
    reliability: Reliability = Field(
        description="verified: 확인된 상식, needs_check: 확인 필요, risky: 위험 가능(안전 관련)"
    )
    reliability_reason: str = Field(description="신뢰성 판단 근거 한 문장 (AI)")
    safety_topics: list[SafetyTopic] = Field(
        description="안전 관련 주제. gas: 가스, electricity: 전기, chemicals: 화학제품 혼합, "
        "food: 식품 안전. 하나라도 있으면 publish를 권고하지 않는다"
    )
    recommendation: Literal["publish", "needs_review", "reject"] = Field(
        description="권고일 뿐이다. 게시·반려는 server와 운영자가 정한다"
    )
    reasons: list[str] = Field(description="권고 근거 (운영자용)")
