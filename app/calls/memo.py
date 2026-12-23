"""끝난 통화의 요약과 정한 일을 server가 가져갈 때까지 메모리에 잠시 둔다 (ADR 0008).

티켓 `keepMemo`가 켜진 통화만 남긴다. 디스크와 로그에는 쓰지 않는다.
경로를 `/v1/calls` 아래에 두지 않는다: 운영 프록시가 그 아래를 앱에 공개한다.
"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Header
from pydantic import Field

from app.auth import require_service_token
from app.errors import ProblemError
from app.life import MemoryFact
from app.schemas import CamelModel

# server는 1분마다 가져간다. server가 잠시 내려가 있어도 잃지 않을 만큼만 둔다
KEEP_SECONDS = 60 * 60


class CallMemo(CamelModel):
    """통화 요약과 정한 일. 남길 것이 없으면(말이 없었거나 위급한 말이 있었으면) 비어 있다."""

    summary: str
    decisions: list[str]
    memories: list[MemoryFact] = Field(
        default=[],
        exclude_if=lambda v: not v,
        description="티켓 remember가 true이고 남길 사실이 있을 때만 있다",
    )
    family_item_ids: list[str] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "이 통화의 답변 프롬프트에 넣은 가족 팁·레시피의 itemId. 실제로 말했는지는 가리지 "
            "않는다. 없으면 빈 목록이고, 남길 요약이 없으면 필드가 없다. server가 통화를 시작할 때 "
            "넘긴 이력과 생활 정보의 근거는 들어 있지 않다"
        ),
    )


# ponytail: 프로세스 메모리라 AI 서비스가 재시작하면 아직 가져가지 않은 요약은 사라진다. 인스턴스를
# 늘리면 UsedTickets와 함께 공유 저장소로 옮긴다
_memos: dict[str, tuple[str, CallMemo]] = {}


def keep(sid: str, user_id: str, memo: CallMemo) -> None:
    _memos[sid] = (user_id, memo)
    asyncio.get_running_loop().call_later(KEEP_SECONDS, _memos.pop, sid, None)


router = APIRouter(
    prefix="/call-summaries", tags=["calls"], dependencies=[Depends(require_service_token)]
)


@router.get("/{sid}", summary="끝난 통화의 요약과 정한 일 가져오기")
def get_call_summary(sid: str, x_user_id: Annotated[str, Header()]) -> CallMemo:
    """통화 중이거나, 요약을 만드는 중이거나, 남기지 않은 통화면 404다. 이유는 구분하지 않는다."""
    user_id, memo = _memos.get(sid, ("", None))
    if memo is None or user_id != x_user_id:
        raise ProblemError(404, "NOT_FOUND", "통화 요약이 없습니다.")
    return memo
