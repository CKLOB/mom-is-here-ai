from fastapi import APIRouter, Depends

from app import llm
from app.auth import require_service_token
from app.config import SettingsDep
from app.tips.moderation import ModerationJudgement, moderate_tip
from app.tips.schemas import (
    TipModerationRequest,
    TipModerationResponse,
    TipReviewRequest,
    TipReviewResponse,
)
from app.tips.service import TipJudgement, review_tip

router = APIRouter(prefix="/tips", tags=["tips"], dependencies=[Depends(require_service_token)])


@router.post("/review", summary="공유 노하우 게시 전 검토 보조")
def create_review(body: TipReviewRequest, settings: SettingsDep) -> TipReviewResponse:
    def call(system: str, prompt: str) -> TipJudgement | None:
        return llm.complete_json(
            settings, model=settings.light_model, system=system, prompt=prompt, output=TipJudgement
        )

    return review_tip(body, call)


@router.post("/moderation", summary="공유 팁 자동 게시 판정")
def create_moderation(body: TipModerationRequest, settings: SettingsDep) -> TipModerationResponse:
    def call(system: str, prompt: str) -> ModerationJudgement | None:
        return llm.complete_json(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output=ModerationJudgement,
        )

    return moderate_tip(body, call)
