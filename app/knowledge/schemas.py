from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from app.knowledge.sources import Category
from app.schemas import CamelModel


class KnowledgeSearchRequest(CamelModel):
    query: str = Field(min_length=1, max_length=500, description="검색할 생활 질문")
    category: Category | None = Field(
        default=None,
        description=(
            "공통 지식을 이 카테고리 안에서만 찾는다. 가족 지식은 카테고리가 없어 걸러지지 않는다"
        ),
    )
    limit: int = Field(default=5, ge=1, le=20, description="돌려받을 최대 결과 수")
    family_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "주면 이 가족의 지식을 공통 지식과 함께 찾아 앞에 둔다. "
            "없으면 가족 지식은 돌려주지 않는다"
        ),
    )


class KnowledgeHit(CamelModel):
    origin: Literal["common"] = Field(default="common", description="공통 지식")
    id: str = Field(description="청크 id. `<원본 파일 이름>#<순번>`")
    title: str
    category: Category
    content: str
    source_name: str
    source_url: str
    checked_at: date = Field(description="출처 내용을 마지막으로 확인한 날짜")
    score: float = Field(description="코사인 유사도. 클수록 질문과 가깝다")


class Ingredient(CamelModel):
    name: str = Field(min_length=1, max_length=100)
    amount: str | None = Field(default=None, max_length=50, description="예: `2큰술`")


class FamilyTip(CamelModel):
    kind: Literal["tip"]
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=5000)


class FamilyRecipe(CamelModel):
    kind: Literal["recipe"]
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=5000, description="레시피 소개나 요령")
    ingredients: list[Ingredient] = Field(min_length=1, max_length=100)
    steps: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        min_length=1, max_length=100, description="조리 단계. 순서대로"
    )


FamilyItem = Annotated[FamilyTip | FamilyRecipe, Field(discriminator="kind")]


class FamilyKnowledgeHit(CamelModel):
    origin: Literal["family"] = Field(default="family", description="가족이 승인한 지식")
    id: str = Field(description="server가 준 가족 지식 itemId")
    kind: Literal["tip", "recipe"]
    title: str
    content: str
    ingredients: list[Ingredient] = Field(description="레시피 재료. 팁이면 빈 목록")
    steps: list[str] = Field(description="레시피 조리 단계. 팁이면 빈 목록")
    score: float = Field(description="코사인 유사도. 클수록 질문과 가깝다")


SearchHit = Annotated[KnowledgeHit | FamilyKnowledgeHit, Field(discriminator="origin")]


class KnowledgeSearchResponse(CamelModel):
    results: list[SearchHit] = Field(
        description="가족 지식이 먼저, 그다음 공통 지식. 각각 가까운 순"
    )


class AnswerStructureRequest(CamelModel):
    question: str = Field(min_length=1, max_length=2000, description="부모에게 보낸 질문")
    answer: str = Field(min_length=1, max_length=5000, description="부모가 쓴 답변 원문")
