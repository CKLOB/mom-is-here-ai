from collections.abc import Callable, Iterator
from typing import Annotated

from anthropic.types import MessageParam
from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse

from app import llm, web_search
from app.auth import require_service_token
from app.chat import service
from app.chat.crisis import in_danger, with_crisis_line
from app.chat.schemas import ChatDelta, ChatDone, ChatRequest
from app.config import SettingsDep
from app.db import ConnDep
from app.errors import Problem
from app.knowledge import service as knowledge
from app.knowledge.embedding import EmbedderDep
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest, SearchHit
from app.sse import sse_events

router = APIRouter(prefix="/chat", tags=["chat"], dependencies=[Depends(require_service_token)])


def get_retriever(conn: ConnDep, embed: EmbedderDep, settings: SettingsDep) -> service.Retrieve:
    def retrieve(query: str) -> list[KnowledgeHit]:
        # 검색 질의 한도(500자)에 맞춘다. 대화 메시지는 2000자까지 받는다
        req = KnowledgeSearchRequest(query=query[:500])
        return knowledge.search(conn, req, embed, settings.embedding_model)

    return retrieve


RetrieverDep = Annotated[service.Retrieve, Depends(get_retriever)]

# (질문, familyId) -> 가족 지식과 공통 지식
FamilyRetrieve = Callable[[str, str | None], list[SearchHit]]


def get_family_retriever(
    conn: ConnDep, embed: EmbedderDep, settings: SettingsDep
) -> FamilyRetrieve:
    def retrieve(query: str, family_id: str | None) -> list[SearchHit]:
        # ponytail: search_with_family는 가족 지식을 앞에 두고 limit에서 자른다. 하한 미달 가족
        # 지식이 공통 지식을 밀어내지 않게 최대치로 받고 서비스가 거른다. 가족 지식이 20건을 넘어
        # 공통 지식이 밀려나면 가족·공통 limit을 나눈다
        limit = 20 if family_id else 5
        req = KnowledgeSearchRequest(query=query[:500], family_id=family_id, limit=limit)
        return knowledge.search_with_family(conn, req, embed, settings.embedding_model)

    return retrieve


FamilyRetrieverDep = Annotated[FamilyRetrieve, Depends(get_family_retriever)]


@router.post(
    "",
    response_class=EventSourceResponse,
    summary="기본 엄빠 AI 대화 (SSE)",
    description=(
        "`text/event-stream`으로 답한다. 이벤트 이름과 data 스키마:\n\n"
        "- `delta`: `ChatDelta`. 답변 텍스트 조각. 0개 이상\n"
        "- `done`: `ChatDone`. 근거, 작업 후보, 부모 질문 전달 제안. 성공하면 마지막에 한 번\n"
        "- `error`: `Problem`. 스트림 도중 실패. 이 이벤트 뒤 스트림이 닫힌다. "
        "그때까지 받은 `delta`는 버린다\n\n"
        "대화에 위험 신호(자해·폭력·가스·화재·응급 등)가 있으면 답변이 실패해도 `error` 대신 긴급 "
        "번호 고정 안내를 `delta`로 보내고 `done`으로 끝낸다. 이때 `done`의 목록은 비어 있다. "
        "이미 보낸 `delta`에 필요한 번호가 있었으면 안내를 더하지 않는다\n\n"
        "인증·입력 오류처럼 스트림을 열기 전 실패는 `application/problem+json`으로 답한다."
    ),
)
def create_chat(
    body: ChatRequest, request: Request, settings: SettingsDep, retrieve: FamilyRetrieverDep
) -> Iterator[ChatDelta | ChatDone | Problem]:
    def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
        return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

    def extract(
        system: str, prompt: str, output: type[service.TaskList]
    ) -> service.TaskList | None:
        return llm.complete_json(
            settings, model=settings.light_model, system=system, prompt=prompt, output=output
        )

    def scoped(query: str) -> list[SearchHit]:
        return retrieve(query, body.family_id)

    if body.remember and in_danger(body):
        # 위급한 말이 있는 대화에서는 통화처럼 아무것도 남기지 않는다
        body = body.model_copy(update={"remember": False})
    events = service.chat(
        body,
        scoped,
        stream,
        extract,
        knowledge_min_score=settings.knowledge_min_score,
        family_min_score=settings.family_min_score,
        # ponytail: 요청에는 앱을 바꿀 수 있는지가 없어 통화와 같은 설정으로 본다. server가 채팅만
        # 끄는 일이 생기면 요청에 canAct를 더한다
        can_change=bool(settings.server_base_url and settings.ai_action_token),
        action_groups=settings.action_groups,
        web=web_search.web_search(settings) if body.can_search and not in_danger(body) else None,
    )
    yield from sse_events(with_crisis_line(body, events), ChatDelta, request)
