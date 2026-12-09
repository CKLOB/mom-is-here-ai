from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from app import llm
from app.auth import require_service_token
from app.config import SettingsDep
from app.errors import ProblemError
from app.fridge.schemas import (
    FridgeDraft,
    FridgeResponse,
    RecipeDraft,
    RecipeRequest,
    RecipeResponse,
)
from app.fridge.service import (
    MAX_BODY_BYTES,
    parse_image_form,
    recognize_ingredients,
    recommend_dishes,
)

_auth = [Depends(require_service_token)]
router = APIRouter(prefix="/fridge", tags=["fridge"], dependencies=_auth)
recipes_router = APIRouter(prefix="/recipes", tags=["recipes"], dependencies=_auth)

# ponytail: 사진·긴 레시피를 Sonnet으로 처리하므로 기본 10초보다 넉넉히 둔다
_TIMEOUT_SECONDS = 30.0

# UploadFile은 1MB를 넘으면 디스크 임시 파일에 쓰므로 본문을 직접 메모리로 읽는다
_IMAGE_FORM = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["image"],
                    "properties": {
                        "image": {
                            "type": "string",
                            "format": "binary",
                            "description": "냉장고 사진 (JPEG·PNG·GIF·WebP, 5MB 이하). "
                            "분석 뒤 버리고 저장하지 않는다",
                        }
                    },
                }
            }
        },
    }
}


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise ProblemError(413, "INVALID_INPUT", "사진은 5MB 이하여야 합니다.")
    return bytes(body)


@router.post("", summary="냉장고 사진에서 식재료 후보 추정", openapi_extra=_IMAGE_FORM)
async def recognize(request: Request, settings: SettingsDep) -> FridgeResponse:
    image = parse_image_form(request.headers.get("content-type", ""), await _read_body(request))

    def call(system: str, prompt: str) -> FridgeDraft | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=FridgeDraft,
            image=image,
            timeout=_TIMEOUT_SECONDS,
        )

    return await run_in_threadpool(recognize_ingredients, call)


@recipes_router.post("", summary="확인된 재료로 요리·부족 재료·조리 단계 추천")
def recommend(body: RecipeRequest, settings: SettingsDep) -> RecipeResponse:
    def call(system: str, prompt: str) -> RecipeDraft | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=RecipeDraft,
            max_tokens=4096,
            timeout=_TIMEOUT_SECONDS,
        )

    return recommend_dishes(body, call)
