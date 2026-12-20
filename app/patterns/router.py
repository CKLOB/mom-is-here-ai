from fastapi import APIRouter, Depends

from app.auth import require_service_token
from app.patterns.schemas import PatternRequest, PatternResponse
from app.patterns.service import estimate_pattern

router = APIRouter(
    prefix="/patterns", tags=["patterns"], dependencies=[Depends(require_service_token)]
)


@router.post("", summary="반복 패턴 추정")
def estimate_patterns(body: PatternRequest) -> PatternResponse:
    return PatternResponse(patterns=[estimate_pattern(t) for t in body.tasks])
