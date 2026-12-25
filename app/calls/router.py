import time
from collections.abc import AsyncIterator, Mapping
from functools import partial
from typing import Annotated

import httpx
import psycopg
from anthropic.types import MessageParam
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app import llm, web_search
from app.actions.groups import can_change_rule, with_device
from app.actions.service import make_plan
from app.calls import service, ticket, turn_end
from app.calls.act import open_results, open_server
from app.calls.lookup import open_lookup
from app.chat.router import get_family_retriever
from app.config import Settings, SettingsDep
from app.errors import ProblemError
from app.knowledge.embedding import get_embedder
from app.knowledge.schemas import SearchHit
from app.language import Language
from app.voice import service as voice
from app.voice.dialogue import DialogueSession, dialogue_model

router = APIRouter(tags=["calls"])

_used = ticket.UsedTickets()

# 답의 길이는 프롬프트(SHORT_TURN_RULE)가 정한다. 이 값은 모델이 답에 섞는 추론까지 담는
# 상한이다. 300일 때 운영 모델은 추론이 한도를 다 써서 위험 질문 22번 중 10번을 답하지 못했다
_CALL_MAX_TOKENS = 1500

# service.CACHEABLE_FIXED_TEXTS(고정 문장)의 합성 결과. 프로세스가 떠 있는 동안 유지하고
# 앱이 재시작되면 비운다. 키가 고정 집합 안에서만 생기므로 끝없이 늘어나지 않는다.
# 음성 ID와 voice_settings가 다르면 다른 키라 예전 목소리가 섞이지 않는다
_VoiceCacheKey = tuple[str, str | None, Language, tuple[tuple[str, float], ...] | None]
_voice_cache: dict[_VoiceCacheKey, bytes] = {}


def _cache_key(
    text: str, voice_id: str | None, language: Language, voice_settings: Mapping[str, float] | None
) -> _VoiceCacheKey:
    settings_key = tuple(sorted(voice_settings.items())) if voice_settings else None
    return (text, voice_id, language, settings_key)


async def _speak_with_cache(
    http: httpx.AsyncClient,
    settings: Settings,
    text: str,
    voice_id: str | None,
    language: Language,
    voice_settings: Mapping[str, float] | None,
) -> AsyncIterator[bytes]:
    """고정 문장(CACHEABLE_FIXED_TEXTS)이면 처음 한 번만 합성하고 다음부터는 캐싱된 오디오를
    그대로 낸다. 그 밖의 텍스트(LLM 답변·인사말 등)는 캐싱하지 않고 바로 합성한다.
    """
    if text not in service.CACHEABLE_FIXED_TEXTS:
        async for pcm in voice.stream_speech(
            http, settings, text, voice_id, language, voice_settings
        ):
            yield pcm
        return
    key = _cache_key(text, voice_id, language, voice_settings)
    if (cached := _voice_cache.get(key)) is not None:
        yield cached
        return
    chunks = []
    async for pcm in voice.stream_speech(http, settings, text, voice_id, language, voice_settings):
        chunks.append(pcm)
        yield pcm
    _voice_cache[key] = b"".join(chunks)


async def get_call_deps(settings: SettingsDep) -> AsyncIterator[service.CallDeps]:
    # 티켓 검사 전에 실행되므로 여기서는 네트워크·DB 연결을 열지 않는다
    embed = get_embedder(settings)

    def retrieve(query: str, family_id: str | None) -> list[SearchHit]:
        # 통화 동안 DB 연결을 잡아 두지 않고 턴마다 연다
        with psycopg.connect(settings.database_url.get_secret_value()) as conn:
            return get_family_retriever(conn, embed, settings)(query, family_id)

    # 답변 재생과 사용자 발화 사이에도 TTS 연결이 남게 httpx 기본값 5초보다 길게 둔다. 서버가 먼저
    # 닫은 연결은 httpcore가 꺼내기 전에 걸러 낸다
    limits = httpx.Limits(keepalive_expiry=60)
    async with (
        httpx.AsyncClient(timeout=voice.TIMEOUT_SECONDS, limits=limits) as http,
        turn_end.open_judge(settings) as judge,
        open_server(settings) as act,
        open_results(settings) as read_result,
        open_lookup(settings) as look_up,
    ):
        stt_settings = settings
        if judge:
            stt_settings = settings.model_copy(
                update={"call_stt_silence_secs": service.TURN_END_STT_SILENCE_SECONDS}
            )

        def speak(
            text: str,
            voice_id: str | None,
            language: Language,
            voice_settings: Mapping[str, float] | None,
        ) -> AsyncIterator[bytes]:
            return _speak_with_cache(http, settings, text, voice_id, language, voice_settings)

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

        def summarize_memo(
            system: str, prompt: str, output: type[service.CallMemoDraft]
        ) -> service.CallMemoDraft | None:
            return llm.complete_json(
                settings,
                model=settings.light_model,
                system=system,
                prompt=prompt,
                output=output,
            )

        async def open_dialogue(voice_id: str | None) -> DialogueSession:
            return await DialogueSession.open(settings, voice_id)

        yield service.CallDeps(
            transcribe=lambda audio, language: voice.transcribe_stream(
                stt_settings, audio, language
            ),
            speak=speak,
            reply=reply,
            retrieve=retrieve,
            summarize=summarize,
            summarize_memo=summarize_memo,
            persona_voices={
                "mom": settings.call_mom_voice_id,
                "dad": settings.call_dad_voice_id,
            },
            persona_voice_fallbacks={
                "mom": settings.call_mom_voice_id_fallback,
                "dad": settings.call_dad_voice_id_fallback,
            },
            knowledge_min_score=settings.knowledge_min_score,
            family_min_score=settings.family_min_score,
            finished=judge.finished if judge else None,
            cuts_in=judge.cuts_in if judge else None,
            plan=partial(make_plan, settings) if act else None,
            act=act,
            read_result=read_result,
            can_change=can_change_rule(settings.action_groups),
            can_change_on_phone=can_change_rule(with_device(settings.action_groups)),
            look_up=look_up,
            web=web_search.web_search(settings),
            barge_in=settings.call_barge_in,
            voice_emotion=settings.call_voice_emotion,
            # AI Hub의 동시 실행 자리(기본 1개)는 모든 사용자가 나눠 쓴다. 버릴 수 있는 답으로 막지
            # 않는다
            early=settings.call_early_answer
            and (settings.llm_provider != "ai_hub" or bool(settings.reply_model)),
            # CALL_TTS_MODEL이 Flash뿐이면 주지 않는다 - 그러면 Call은 시도조차 하지 않는다 (#273)
            open_dialogue=open_dialogue if dialogue_model(settings) else None,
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
