from fastapi import APIRouter, Depends

from app import llm
from app.actions.schemas import PlanRequest, PlanResponse
from app.actions.service import Llm, PlanDraft, plan
from app.auth import require_service_token
from app.config import Settings, SettingsDep

router = APIRouter(
    prefix="/actions", tags=["actions"], dependencies=[Depends(require_service_token)]
)

# 답변을 만들기 전에 기다리는 시간이라 다른 작업(10초)보다 짧게 둔다. OpenGateway는 절반만 기다린다
_PLAN_SECONDS = 5.0


def plan_llm(settings: Settings) -> Llm:
    """명령을 고르는 모델 호출. 통화와 evals/action_plan.py도 같은 경로를 쓴다."""

    def call(system: str, prompt: str) -> PlanDraft | None:
        return llm.complete_json(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output=PlanDraft,
            timeout=_PLAN_SECONDS,
        )

    return call


@router.post(
    "/plan",
    summary="말을 앱 명령으로 바꾸기",
    description=(
        "이번 메시지에서 사용자가 분명히 시킨 일만 명령으로 돌려준다. 실행은 server가 한다. 시킨 "
        "일이 없으면 `commands`가 빈 목록이다. 오류로 답하면 아무것도 하지 않은 것으로 다룬다."
    ),
)
def create_plan(body: PlanRequest, settings: SettingsDep) -> PlanResponse:
    return PlanResponse(commands=plan(body, plan_llm(settings)))
