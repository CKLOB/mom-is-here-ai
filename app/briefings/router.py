from fastapi import APIRouter, Depends

from app import llm
from app.auth import require_service_token
from app.briefings.schemas import BriefingRequest, BriefingResponse
from app.briefings.service import OUTPUT_SCHEMA, build_briefing
from app.config import SettingsDep

router = APIRouter(
    prefix="/briefings", tags=["briefings"], dependencies=[Depends(require_service_token)]
)


@router.post("", summary="하루 생활 브리핑 생성")
def create_briefing(body: BriefingRequest, settings: SettingsDep) -> BriefingResponse:
    def call(system: str, prompt: str) -> str:
        return llm.complete(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output_schema=OUTPUT_SCHEMA,
        )

    return build_briefing(body, call)
