from pydantic import Field

from app.schemas import CamelModel


class Amount(CamelModel):
    name: str = Field(min_length=1, max_length=100, description="재료·물품 이름 (예: 양파)")
    quantity: float | None = Field(
        default=None,
        gt=0,
        le=1_000_000,
        description="수량. 없으면 양을 정하지 않은 것(예: 소금 약간)",
    )
    unit: str | None = Field(
        default=None,
        max_length=20,
        description="단위. g·kg·mg, ml·L·cc, 개는 환산하고 그 밖의 단위는 같은 단위끼리만 더한다",
    )


class Recipe(CamelModel):
    name: str = Field(min_length=1, max_length=100, description="레시피 이름")
    ingredients: list[Amount] = Field(min_length=1, max_length=100)


class ShoppingListRequest(CamelModel):
    recipes: list[Recipe] = Field(min_length=1, max_length=20)
    pantry: list[Amount] = Field(
        default_factory=list,
        max_length=500,
        description="사용자가 확인한 보유 물품. 수량이 없으면 충분히 있다고 본다",
    )


class ShoppingItem(CamelModel):
    name: str = Field(description="레시피에 처음 나온 이름")
    quantity: float | None = Field(description="더 사야 할 양. 레시피에 양이 없으면 null")
    unit: str | None = Field(description="g·kg·ml·L·개 또는 레시피의 단위 그대로. 없으면 null")
    recipes: list[str] = Field(description="이 재료가 필요한 레시피 이름")
    unit_conflict: bool = Field(
        description="같은 재료가 서로 환산할 수 없는 단위로 나와 부족 여부를 확정하지 못함. "
        "사용자 확인이 필요하다"
    )


class ShoppingListResponse(CamelModel):
    items: list[ShoppingItem]
