from datetime import date

from pydantic import Field

from app.knowledge.sources import Category
from app.schemas import CamelModel


class KnowledgeSearchRequest(CamelModel):
    query: str = Field(min_length=1, max_length=500, description="검색할 생활 질문")
    category: Category | None = Field(default=None, description="이 카테고리 안에서만 찾는다")
    limit: int = Field(default=5, ge=1, le=20, description="돌려받을 최대 청크 수")


class KnowledgeHit(CamelModel):
    id: str = Field(description="청크 id. `<원본 파일 이름>#<순번>`")
    title: str
    category: Category
    content: str
    source_name: str
    source_url: str
    checked_at: date = Field(description="출처 내용을 마지막으로 확인한 날짜")
    score: float = Field(description="코사인 유사도. 클수록 질문과 가깝다")


class KnowledgeSearchResponse(CamelModel):
    results: list[KnowledgeHit]
