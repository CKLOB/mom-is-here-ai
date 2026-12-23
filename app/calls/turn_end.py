"""사용자의 말이 끝났는지 jev-omni(OpenGateway)에 묻는다 (#129).

방금 한 말만 보낸다. 지난 대화, 이름, 식별자는 보내지 않는다. 전사와 키는 로그에 남기지 않는다.
측정과 요청 형식의 출처, 켜는 법: docs/bench/turn-end-detection.md
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

# 지금까지 한 말 → 끝났으면 True. 실패해도 예외 없이 False다
Finished = Callable[[str], Awaitable[bool]]

URL = "https://apis.opengateway.ai/v1/decisions"
MODEL = "sionic-ai/jev-omni"

# 문턱값은 이 문구로 잰 값이다. 문구를 바꾸면 evals.turn_end로 다시 잰다
INSTRUCTIONS = (
    "A user on a phone call with an AI assistant has just paused. `user_so_far` is the live "
    "speech transcript of the user's current turn, in Korean, English, or Japanese. Punctuation "
    "comes from speech recognition and may be missing or wrong. `assistant_said`, if present, is "
    "what the assistant said right before. Has the user finished this turn, so that the "
    "assistant should reply now?"
)
TRUE = "The utterance is complete as a reply, question, request, or statement in this context"
FALSE = "The user is hesitating, listing, correcting themselves, or stopped mid-sentence"

# 판단을 기다리는 상한. 넘으면 덜 끝난 것으로 본다
_WAIT_SECONDS = 0.4
# 기다리기를 그만둔 요청도 여기까지는 둔다. 중간에 끊으면 연결이 닫혀 다음 판단도 늦어진다
_REQUEST_SECONDS = 3.0


def decision(state: Mapping[str, str]) -> dict[str, Any]:
    question = {
        "type": "noul",
        "instructions": INSTRUCTIONS,
        "criteria": {"true": TRUE, "false": FALSE},
    }
    return {"state": dict(state), "questions": {"finished": question}}


def read_probability(payload: Any) -> float:
    """응답에서 말이 끝났을 확률을 꺼낸다. 형식이 다르면 예외다."""
    noul = payload["answers"]["finished"]["noul"]
    if isinstance(noul, bool) or not isinstance(noul, int | float) or not 0 <= noul <= 1:
        raise ValueError("noul이 0~1 숫자가 아닙니다")
    return float(noul)


async def _ask(http: httpx.AsyncClient, key: str, text: str) -> float | str:
    """확률. 실패하면 오류 종류다. 오류 메시지에는 키나 본문이 섞일 수 있어 종류만 남긴다."""
    try:
        response = await http.post(
            URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": MODEL, **decision({"user_so_far": text})},
        )
        response.raise_for_status()
        return read_probability(response.json())
    except httpx.HTTPStatusError as e:
        return f"HTTP {e.response.status_code}"
    except Exception as e:  # noqa: BLE001 - 판단이 실패해도 통화는 이어진다
        return type(e).__name__


@asynccontextmanager
async def open_judge(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[Finished | None]:
    """통화 하나가 쓰는 판단 함수. 꺼져 있거나 키가 없으면 None이다."""
    secret = settings.opengateway_api_key
    if not settings.call_turn_end or not secret:
        yield None
        return
    key = secret.get_secret_value()
    requests: set[asyncio.Task[float | str]] = set()
    # 판단은 몇십 초에 한 번이라 httpx 기본값(5초)으로는 매번 새 연결이 된다
    limits = httpx.Limits(keepalive_expiry=None)
    async with httpx.AsyncClient(
        timeout=_REQUEST_SECONDS, limits=limits, transport=transport
    ) as http:

        async def finished(text: str) -> bool:
            started = time.perf_counter()
            request = asyncio.create_task(_ask(http, key, text))
            requests.add(request)
            request.add_done_callback(requests.discard)
            # 시간이 넘거나 이 판단이 취소돼도 요청은 취소하지 않는다
            await asyncio.wait({request}, timeout=_WAIT_SECONDS)
            result = request.result() if request.done() else "timeout"
            ms = round((time.perf_counter() - started) * 1000)
            if isinstance(result, str):
                logger.warning("말 끝 판단 실패 %dms %s", ms, result)
                return False
            verdict = result >= settings.call_turn_end_threshold
            logger.info("말 끝 판단 %dms p=%.3f finished=%s", ms, result, verdict)
            return verdict

        try:
            yield finished
        finally:
            for request in (left := list(requests)):
                request.cancel()
            await asyncio.gather(*left, return_exceptions=True)
