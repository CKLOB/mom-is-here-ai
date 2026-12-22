import time
from collections.abc import AsyncIterator, Mapping
from typing import Annotated

import httpx
import psycopg
from anthropic.types import MessageParam
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app import llm
from app.calls import service, ticket
from app.chat.router import get_family_retriever
from app.config import SettingsDep
from app.errors import ProblemError
from app.knowledge.embedding import get_embedder
from app.knowledge.schemas import SearchHit
from app.voice import service as voice

router = APIRouter(tags=["calls"])

_used = ticket.UsedTickets()

# 통화 답변은 길게 늘어지지 않게 짧게 자른다. 통화 전용 프롬프트(CALL_CORE)도 "한두 문장,
# 길어도 세 문장"을 요구한다
_CALL_MAX_TOKENS = 300


async def get_call_deps(settings: SettingsDep) -> AsyncIterator[service.CallDeps]:
    # 티켓 검사 전에 실행되므로 여기서는 네트워크·DB 연결을 열지 않는다
    embed = get_embedder(settings)

    def retrieve(query: str, family_id: str | None) -> list[SearchHit]:
        # 통화 동안 DB 연결을 잡아 두지 않고 턴마다 연다
        with psycopg.connect(settings.database_url.get_secret_value()) as conn:
            return get_family_retriever(conn, embed, settings)(query, family_id)

    async with httpx.AsyncClient(timeout=voice.TIMEOUT_SECONDS) as http:

        def speak(
            text: str, voice_id: str | None, voice_settings: Mapping[str, float] | None
        ) -> AsyncIterator[bytes]:
            return voice.stream_speech(http, settings, text, voice_id, voice_settings)

        def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
            return llm.astream(
                settings,
                model=settings.main_model,
                system=system,
                messages=messages,
                max_tokens=_CALL_MAX_TOKENS,
            )

        def summarize(system: str, prompt: str) -> service.CallSummary | None:
            return llm.complete_json(
                settings,
                model=settings.light_model,
                system=system,
                prompt=prompt,
                output=service.CallSummary,
            )

        yield service.CallDeps(
            transcribe=lambda audio: voice.transcribe_stream(settings, audio),
            speak=speak,
            reply=reply,
            retrieve=retrieve,
            summarize=summarize,
            persona_voices={
                "mom": settings.call_mom_voice_id,
                "dad": settings.call_dad_voice_id,
            },
            knowledge_min_score=settings.knowledge_min_score,
        )


CallDepsDep = Annotated[service.CallDeps, Depends(get_call_deps)]


def _admit(authorization: str, secret: bytes | None) -> ticket.CallTicket:
    if not secret or not authorization.startswith("Bearer "):
        raise ProblemError(401, "UNAUTHORIZED", "통화 티켓이 없습니다.")
    now = time.time()
    claims = ticket.verify(authorization.removeprefix("Bearer "), secret, now)
    if not _used.claim(claims.jti, exp=claims.exp, now=now):
        raise ProblemError(401, "UNAUTHORIZED", "이미 사용한 통화 티켓입니다.")
    return claims


@router.websocket("/calls")
async def call(ws: WebSocket, settings: SettingsDep, deps: CallDepsDep) -> None:
    """AI-06 실시간 통화. 메시지 규약은 docs/api/calls-websocket.md."""
    await ws.accept()
    secret = settings.call_ticket_secret
    try:
        claims = _admit(
            ws.headers.get("authorization", ""),
            secret.get_secret_value().encode() if secret else None,
        )
        ctx = await service.receive_context(ws, claims)
    except ProblemError as e:
        await service.close_with_error(ws, e)
        return
    except WebSocketDisconnect:
        return
    await service.run_call(ws, ctx, claims, deps, settings.call_max_seconds)
