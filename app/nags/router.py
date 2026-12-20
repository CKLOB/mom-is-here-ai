from fastapi import APIRouter, Depends

from app import llm
from app.auth import require_service_token
from app.config import SettingsDep
from app.nags.schemas import NagRequest, NagResponse
from app.nags.service import generate_nag

router = APIRouter(prefix="/nags", tags=["nags"], dependencies=[Depends(require_service_token)])


@router.post("", summary="잔소리 알림 문구 생성")
def create_nag(body: NagRequest, settings: SettingsDep) -> NagResponse:
    def call(system: str, prompt: str) -> str:
        return llm.complete(settings, model=settings.light_model, system=system, prompt=prompt)

    return NagResponse(text=generate_nag(body, call))
