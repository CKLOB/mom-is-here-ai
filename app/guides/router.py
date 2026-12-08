from collections.abc import Iterator

from anthropic.types import MessageParam
from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse

from app import llm
from app.auth import require_service_token
from app.chat.router import RetrieverDep
from app.chat.schemas import ChatDelta
from app.config import SettingsDep
from app.errors import Problem
from app.guides import service
from app.guides.schemas import GuideDone, GuideRequest
from app.sse import sse_events

router = APIRouter(prefix="/guides", tags=["guides"], dependencies=[Depends(require_service_token)])

# 가이드 전체를 구조화하므로 작업 후보 추출보다 출력이 길다
_STRUCTURE_TIMEOUT_SECONDS = 30.0


@router.post(
    "",
    response_class=EventSourceResponse,
    summary="맞춤형 생활 가이드 (SSE)",
    description=(
        "`text/event-stream`으로 답한다. 이벤트 이름과 data 스키마:\n\n"
        "- `delta`: `ChatDelta`. 가이드 텍스트 조각. 0개 이상\n"
        "- `done`: `GuideDone`. 준비물·단계·체크리스트·근거·작업 후보. 성공하면 마지막에 한 번. "
        "구조화에 실패하면 준비물·단계·체크리스트·작업 후보는 빈 목록이다\n"
        "- `error`: `Problem`. 스트림 도중 실패. 이 이벤트 뒤 스트림이 닫힌다. "
        "그때까지 받은 `delta`는 버린다\n\n"
        "인증·입력 오류처럼 스트림을 열기 전 실패는 `application/problem+json`으로 답한다."
    ),
)
def create_guide(
    body: GuideRequest, request: Request, settings: SettingsDep, retrieve: RetrieverDep
) -> Iterator[ChatDelta | GuideDone | Problem]:
    def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
        return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

    def structure(system: str, prompt: str) -> service.GuidePlan | None:
        return llm.complete_json(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output=service.GuidePlan,
            timeout=_STRUCTURE_TIMEOUT_SECONDS,
        )

    yield from sse_events(service.guide(body, retrieve, stream, structure), ChatDelta, request)
