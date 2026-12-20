from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/health", tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"]


@router.get("", summary="상태 확인")
def get_health() -> HealthResponse:
    return HealthResponse(status="ok")
