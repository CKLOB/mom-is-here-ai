from fastapi import APIRouter, Depends

from app import llm
from app.auth import require_service_token
from app.clone.schemas import (
    InterviewNextRequest,
    InterviewNextResponse,
    ProfileDraft,
    ProfileDraftRequest,
)
from app.clone.service import draft_profile, next_question
from app.config import SettingsDep

router = APIRouter(prefix="/clone", tags=["clone"], dependencies=[Depends(require_service_token)])

# ponytail: 긴 인터뷰 기록을 Sonnet으로 처리하므로 기본 10초보다 넉넉히 둔다
_TIMEOUT_SECONDS = 30.0


@router.post("/interview/next", summary="부모 인터뷰 다음 질문 생성")
def interview_next(body: InterviewNextRequest, settings: SettingsDep) -> InterviewNextResponse:
    def call(system: str, prompt: str) -> InterviewNextResponse | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=InterviewNextResponse,
            gateway_model=settings.clone_model,
            timeout=_TIMEOUT_SECONDS,
        )

    return next_question(body.turns, call)


@router.post("/profile-draft", summary="인터뷰 기록으로 부모 프로필 초안 생성")
def profile_draft(body: ProfileDraftRequest, settings: SettingsDep) -> ProfileDraft:
    def call(system: str, prompt: str) -> ProfileDraft | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=ProfileDraft,
            gateway_model=settings.clone_model,
            max_tokens=4096,
            timeout=_TIMEOUT_SECONDS,
        )

    return draft_profile(body.turns, call)
