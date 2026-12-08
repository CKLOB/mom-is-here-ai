import logging
from collections.abc import Iterator
from typing import Annotated, Any

from anthropic.types import MessageParam
from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

from app import llm
from app.auth import require_service_token
from app.chat import service
from app.chat.schemas import ChatDelta, ChatDone, ChatRequest
from app.config import SettingsDep
from app.db import ConnDep
from app.errors import Problem, ProblemError
from app.knowledge import service as knowledge
from app.knowledge.embedding import EmbedderDep
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"], dependencies=[Depends(require_service_token)])


def get_retriever(conn: ConnDep, embed: EmbedderDep, settings: SettingsDep) -> service.Retrieve:
    def retrieve(query: str) -> list[KnowledgeHit]:
        # 검색 질의 한도(500자)에 맞춘다. 대화 메시지는 2000자까지 받는다
        req = KnowledgeSearchRequest(query=query[:500])
        return knowledge.search(conn, req, embed, settings.embedding_model)

    return retrieve


RetrieverDep = Annotated[service.Retrieve, Depends(get_retriever)]


def _event(name: str, data: BaseModel) -> Any:
    # ServerSentEvent는 반환 주석 검사를 거치지 않는다. 주석은 openapi itemSchema 문서용이다
    return ServerSentEvent(event=name, data=data.model_dump(mode="json", by_alias=True))


@router.post(
    "",
    response_class=EventSourceResponse,
    summary="기본 엄빠 AI 대화 (SSE)",
    description=(
        "`text/event-stream`으로 답한다. 이벤트 이름과 data 스키마:\n\n"
        "- `delta`: `ChatDelta`. 답변 텍스트 조각. 0개 이상\n"
        "- `done`: `ChatDone`. 근거와 작업 후보. 성공하면 마지막에 한 번\n"
        "- `error`: `Problem`. 스트림 도중 실패. 이 이벤트 뒤 스트림이 닫힌다. "
        "그때까지 받은 `delta`는 버린다\n\n"
        "인증·입력 오류처럼 스트림을 열기 전 실패는 `application/problem+json`으로 답한다."
    ),
)
def create_chat(
    body: ChatRequest, request: Request, settings: SettingsDep, retrieve: RetrieverDep
) -> Iterator[ChatDelta | ChatDone | Problem]:
    def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
        return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

    def extract(system: str, prompt: str) -> service.TaskList | None:
        return llm.complete_json(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output=service.TaskList,
        )

    def extract_with_profile(system: str, prompt: str) -> service.ProfileTaskList | None:
        return llm.complete_json(
            settings,
            model=settings.light_model,
            system=system,
            prompt=prompt,
            output=service.ProfileTaskList,
        )

    try:
        for event in service.chat(body, retrieve, stream, extract, extract_with_profile):
            yield _event("delta" if isinstance(event, ChatDelta) else "done", event)
    except ProblemError as e:
        yield _event("error", Problem.of(e, request))
    except Exception:
        logger.exception("대화 스트림 처리 중 예외")
        error = ProblemError(500, "INTERNAL_ERROR", "서버 내부 오류가 발생했습니다.")
        yield _event("error", Problem.of(error, request))
