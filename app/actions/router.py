from fastapi import APIRouter, Depends

from app.actions.schemas import PlanRequest, PlanResponse
from app.actions.service import make_plan
from app.auth import require_service_token
from app.config import SettingsDep

router = APIRouter(
    prefix="/actions", tags=["actions"], dependencies=[Depends(require_service_token)]
)


@router.post(
    "/plan",
    summary="말을 앱 명령으로 바꾸기",
    description=(
        "이번 메시지에서 사용자가 분명히 시킨 일만 명령으로 돌려준다. 실행은 server가 한다. 시킨 "
        "일이 없으면 `commands`가 빈 목록이다. 오류로 답하면 아무것도 하지 않은 것으로 다룬다."
    ),
)
def create_plan(body: PlanRequest, settings: SettingsDep) -> PlanResponse:
    return make_plan(settings, body)
