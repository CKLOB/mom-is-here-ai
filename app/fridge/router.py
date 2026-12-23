import logging

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from app import llm
from app.auth import require_service_token
from app.config import Settings, SettingsDep
from app.fridge.schemas import (
    FridgeDraft,
    FridgeResponse,
    RecipeDraft,
    RecipeRequest,
    RecipeResponse,
)
from app.fridge.service import (
    MAX_IMAGE_BYTES,
    parse_image_form,
    recognize_ingredients,
    recommend_dishes,
)
from app.image_metadata import strip_metadata
from app.language import FORM_PROPERTY, Language
from app.llm import Image
from app.upload import read_body

logger = logging.getLogger(__name__)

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
                        },
                        "language": FORM_PROPERTY,
                    },
                }
            }
        },
    }
}


@router.post("", summary="냉장고 사진에서 식재료 후보 추정", openapi_extra=_IMAGE_FORM)
async def recognize(request: Request, settings: SettingsDep) -> FridgeResponse:
    image, language = parse_image_form(
        request.headers.get("content-type", ""),
        await read_body(request, label="사진", max_bytes=MAX_IMAGE_BYTES),
    )
    return await run_in_threadpool(recognize_photo, image, language, settings)


def recognize_photo(image: Image, language: Language, settings: Settings) -> FridgeResponse:
    """VISION_MODEL이 있으면 메타데이터를 지운 사진을 보낸다. 넘어간 지금 모델도 그 사진을 본다."""
    vision_model = settings.vision_model
    if vision_model:
        try:
            image = image[0], strip_metadata(*image)
        except ValueError:  # 위치가 남았을 수 있는 사진은 새로 보내는 곳에 주지 않는다
            logger.warning("사진의 메타데이터를 지울 수 없어 지금 모델이 본다")
            vision_model = ""

    def call(system: str, prompt: str) -> FridgeDraft | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=FridgeDraft,
            image=image,
            timeout=_TIMEOUT_SECONDS,
            gateway_model=vision_model,
        )

    return recognize_ingredients(call, language)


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
