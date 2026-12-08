from fastapi import APIRouter, Depends

from app.auth import require_service_token
from app.shopping.schemas import ShoppingListRequest, ShoppingListResponse
from app.shopping.service import build_shopping_list

router = APIRouter(
    prefix="/shopping-lists", tags=["shopping-lists"], dependencies=[Depends(require_service_token)]
)


@router.post("", summary="레시피와 보유 물품으로 부족한 장보기 목록 생성")
def create_shopping_list(body: ShoppingListRequest) -> ShoppingListResponse:
    return ShoppingListResponse(items=build_shopping_list(body))
