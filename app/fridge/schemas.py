from typing import Annotated, Literal

from pydantic import Field

from app.language import LanguageModel
from app.schemas import CamelModel
from app.shopping.schemas import Amount


class IngredientCandidate(CamelModel):
    name: str = Field(description="사진에서 추정한 식재료 이름")
    quantity: float | None = Field(
        description="사진으로 짐작한 대략의 수량. 보장하지 않으며 모르면 null"
    )
    unit: str | None = Field(description="수량 단위 (예: 개, 모, 봉지). 없으면 null")
    uncertain: bool = Field(
        description="가려지거나 흐려 확실하지 않은 후보. 사용자가 확인해야 한다"
    )


class FridgeResponse(CamelModel):
    ingredients: list[IngredientCandidate] = Field(
        description="사용자가 확인·수정할 재료 후보. 신선도·소비기한·섭취 안전은 판정하지 않는다"
    )


class FamilyRecipe(CamelModel):
    title: str = Field(min_length=1, max_length=100, description="가족 레시피 이름")
    ingredients: list[Amount] = Field(min_length=1, max_length=100)
    steps: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(
        min_length=1, max_length=50, description="조리 단계 (순서대로)"
    )


class RecipeRequest(LanguageModel):
    ingredients: list[Amount] = Field(
        min_length=1,
        max_length=100,
        description="사용자가 확인·수정한 보유 재료. 사진 인식 없이 직접 입력해도 된다",
    )
    family_recipes: list[FamilyRecipe] = Field(
        default_factory=list, max_length=20, description="server가 넘기는 승인된 가족 레시피"
    )


class Dish(CamelModel):
    name: str = Field(description="요리 이름")
    source: Literal["family", "common"] = Field(
        description="family: 가족 레시피 그대로, common: AI가 제안한 일반 요리"
    )
    ingredients: list[Amount] = Field(
        description="필요한 재료 전체. name과 함께 /v1/shopping-lists의 recipes 항목이 된다"
    )
    missing_ingredients: list[Amount] = Field(description="보유 재료에 없는 재료")
    steps: list[str] = Field(description="조리 단계 (순서대로)")


class RecipeResponse(CamelModel):
    dishes: list[Dish] = Field(description="가족 레시피가 먼저 온다")


# --- LLM 구조화 출력. 제약 없이 받고 서비스에서 정리한다 ---


class IngredientDraft(CamelModel):
    name: str
    quantity: float | None
    unit: str | None
    uncertain: bool


class FridgeDraft(CamelModel):
    ingredients: list[IngredientDraft]


class AmountDraft(CamelModel):
    name: str
    quantity: float | None
    unit: str | None


class DishDraft(CamelModel):
    family_recipe: int | None = Field(description="가족 레시피 번호. 일반 요리면 null")
    name: str
    ingredients: list[AmountDraft]
    missing_ingredients: list[AmountDraft]
    steps: list[str]


class RecipeDraft(CamelModel):
    dishes: list[DishDraft]
