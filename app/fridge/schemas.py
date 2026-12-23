from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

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
    cook_minutes: int | None = Field(
        default=None,
        ge=1,
        le=1440,
        description="가족이 적은 조리 시간. 단위는 분입니다. 있으면 AI가 어림한 값 대신 씁니다. "
        "없으면 AI가 단계를 보고 어림합니다",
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
    max_cook_minutes: int | None = Field(
        default=None,
        ge=5,
        le=1440,
        description="최대 조리 시간(분). 넣으면 cookMinutes가 이 값 이하인 요리만 준다. "
        "가족 레시피도 같고, 시간을 어림하지 못한 요리는 뺀다. 맞는 요리가 적으면 적은 대로 준다",
    )
    exclude_titles: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list,
        max_length=50,
        description="추천에서 뺄 요리 이름 (예: 최근에 추천한 요리). 앞 100자만 쓰고 띄어쓰기·"
        "문장부호·대소문자는 무시하고 비교한다. 가족 레시피도 뺀다",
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
    cook_minutes: int | None = Field(
        default=None,
        description="손질부터 완성까지 걸리는 시간. 단위는 분입니다. AI가 어림해 5분 단위로 올린 "
        "값이라 '약 N분'으로 보여 줍니다. 가족 레시피에 가족이 적은 시간이 있으면 그 값을 그대로 "
        "줍니다. 모르면 null입니다",
    )
    used_ingredients: list[str] | None = Field(
        default=None,
        description="이 요리에 쓰는 보유 재료입니다. 요청에 적힌 이름 그대로이고 같은 이름은 한 "
        "번만 나옵니다. 어떤 재료를 썼는지 모르면 null입니다",
    )


class RecipeResponse(CamelModel):
    dishes: list[Dish] = Field(
        description="가족 레시피가 먼저 온다. 조건에 맞는 요리가 없으면 빈 목록이다"
    )
    not_food_ingredients: list[str] = Field(
        default_factory=list,
        description="보유 재료 가운데 음식 재료가 아닌 것입니다. 요청에 적힌 이름 그대로이고 어떤 "
        "요리에도 쓰지 않습니다. 보유 재료가 모두 여기에 있으면 dishes는 빈 목록입니다",
    )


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


def _number_or_none(value: object) -> object:
    return value if type(value) in (int, float) else None


def _numbers_or_none(value: object) -> object:
    """번호만 남긴다. 번호가 하나도 없는 답(재료 이름을 적은 경우 등)은 모르는 것으로 본다."""
    if not isinstance(value, list):
        return None
    numbers = [int(n) for n in value if type(n) in (int, str) and str(n).isdecimal()]
    return numbers if numbers or not value else None


# 스키마를 강제하지 못하는 모델이 빼먹거나 이름으로 답해도 추천 전체를 버리지 않는다
_Numbers = Annotated[list[int] | None, BeforeValidator(_numbers_or_none)]


class DishDraft(CamelModel):
    family_recipe: int | None = Field(description="가족 레시피 번호. 일반 요리면 null")
    name: str
    ingredients: list[AmountDraft]
    used: _Numbers = Field(default=None, description="이 요리에 쓰는 보유 재료의 번호")
    missing_ingredients: list[AmountDraft]
    steps: list[str]
    # 스키마를 강제하지 못하는 모델이 빼먹거나 "15분"처럼 적어도 추천 전체를 버리지 않는다
    cook_minutes: Annotated[float | None, BeforeValidator(_number_or_none)] = Field(
        default=None, description="손질부터 완성까지 대략의 시간(분, 숫자만). 모르면 null"
    )


class RecipeDraft(CamelModel):
    not_food: _Numbers = Field(
        default=None, description="음식 재료가 아닌 보유 재료의 번호. 없으면 빈 목록"
    )
    dishes: list[DishDraft]
