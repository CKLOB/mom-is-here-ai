"""사용자의 말이 끝났는지(#129), AI의 말을 가로채려는 말인지(#219) jev-omni(OpenGateway)에 묻는다.

방금 한 말만 보낸다. 지난 대화, 이름, 식별자는 보내지 않는다. 전사와 키는 로그에 남기지 않는다.
측정과 요청 형식의 출처, 켜는 법: docs/bench/turn-end-detection.md, docs/bench/barge-in.md
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, NamedTuple

import httpx

from app.config import Settings
from app.privacy import redact

logger = logging.getLogger(__name__)

# 지금까지 한 말 → 끝났으면 True. 실패해도 예외 없이 False다
Finished = Callable[[str], Awaitable[bool]]
# AI가 말하는 중에 한 말 → 가로채려는 말이면 True. 늦거나 실패하면 예외 없이 None이다
CutsIn = Callable[[str], Awaitable[bool | None]]


class Judge(NamedTuple):
    """통화 하나가 쓰는 판단 함수들. 연결을 함께 쓴다."""

    finished: Finished
    cuts_in: CutsIn


class Question(NamedTuple):
    name: str
    instructions: str
    true: str
    false: str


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
FINISHED = Question("finished", INSTRUCTIONS, TRUE, FALSE)

# 문구를 바꾸면 evals.barge_in으로 다시 잰다
CUTS_IN = Question(
    "cuts_in",
    "An AI assistant is talking on a phone call and the user's microphone picked up speech over "
    "it. `user_so_far` is the live speech transcript of that speech, in Korean, English, or "
    "Japanese. It may stop mid-sentence because the user is still talking, and punctuation may be "
    "missing or wrong. Is the user taking the turn from the assistant, so that the assistant "
    "should stop talking and listen?",
    "The user is asking, correcting, objecting, requesting, or bringing up something for the "
    "assistant to respond to, even if the sentence is not finished yet",
    "The user is only reacting while listening, talking to themselves, or talking to someone "
    "else nearby",
)
# 가로챘다고 볼 최소 확률. 올리면 덜 멈추고, 놓친 말은 AI의 말이 끝난 뒤 답한다. 놓치는 것보다
# 잘못 멈추는 것을 더 줄이려고 0.6에서 올렸다 (#236)
# 지어낸 말로 골랐다. 실제 전사로는 재지 않았다 (docs/bench/barge-in.md, 2026-12-23)
CUT_IN_THRESHOLD = 0.8

# 판단을 기다리는 상한. 넘으면 덜 끝난 것으로 본다
_WAIT_SECONDS = 0.4
# 끼어든 말의 판단을 기다리는 상한. 넘으면 규칙대로 멈춘다. 같은 모델의 말 끝 판단은 p95가
# 143ms였다 (#108)
CUT_IN_WAIT_SECONDS = 0.25
# 기다리기를 그만둔 요청도 여기까지는 둔다. 중간에 끊으면 연결이 닫혀 다음 판단도 늦어진다
_REQUEST_SECONDS = 3.0


def decision(state: Mapping[str, str], question: Question = FINISHED) -> dict[str, Any]:
    asked = {
        "type": "noul",
        "instructions": question.instructions,
        "criteria": {"true": question.true, "false": question.false},
    }
    return {"state": dict(state), "questions": {question.name: asked}}


def read_probability(payload: Any, question: Question = FINISHED) -> float:
    """응답에서 질문이 맞을 확률을 꺼낸다. 형식이 다르면 예외다."""
    noul = payload["answers"][question.name]["noul"]
    if isinstance(noul, bool) or not isinstance(noul, int | float) or not 0 <= noul <= 1:
        raise ValueError("noul이 0~1 숫자가 아닙니다")
    return float(noul)


def _post(key: str, text: str, question: Question) -> dict[str, Any]:
    return {
        "url": URL,
        "headers": {"Authorization": f"Bearer {key}"},
        "json": {"model": MODEL, **decision({"user_so_far": redact(text)}, question)},
    }


def _read(response: httpx.Response, question: Question) -> float:
    response.raise_for_status()
    return read_probability(response.json(), question)


def _reason(e: Exception) -> str:
    """오류 종류. 오류 메시지에는 키나 본문이 섞일 수 있어 종류만 남긴다."""
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTP {e.response.status_code}"
    return type(e).__name__


async def _ask(http: httpx.AsyncClient, key: str, text: str, question: Question) -> float | str:
    """확률. 실패하면 오류 종류다."""
    try:
        return _read(await http.post(**_post(key, text, question)), question)
    except Exception as e:  # noqa: BLE001 - 판단이 실패해도 통화는 이어진다
        return _reason(e)


def ask(http: httpx.Client, key: str, text: str, question: Question, timeout: float) -> float | str:
    """_ask의 동기판. 통화 밖에서 쓴다 (app.actions.judge)."""
    try:
        return _read(http.post(**_post(key, text, question), timeout=timeout), question)
    except Exception as e:  # noqa: BLE001 - 판단이 실패하면 부르는 쪽의 규칙대로 한다
        return _reason(e)


@asynccontextmanager
async def open_judge(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[Judge | None]:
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

        async def judge(
            text: str, question: Question, label: str, wait: float, threshold: float
        ) -> bool | None:
            started = time.perf_counter()
            request = asyncio.create_task(_ask(http, key, text, question))
            requests.add(request)
            request.add_done_callback(requests.discard)
            # 시간이 넘거나 이 판단이 취소돼도 요청은 취소하지 않는다
            await asyncio.wait({request}, timeout=wait)
            result = request.result() if request.done() else "timeout"
            ms = round((time.perf_counter() - started) * 1000)
            if isinstance(result, str):
                logger.warning("%s 판단 실패 %dms %s", label, ms, result)
                return None
            verdict = result >= threshold
            logger.info("%s 판단 %dms p=%.3f %s=%s", label, ms, result, question.name, verdict)
            return verdict

        async def finished(text: str) -> bool:
            threshold = settings.call_turn_end_threshold
            return bool(await judge(text, FINISHED, "말 끝", _WAIT_SECONDS, threshold))

        async def cuts_in(text: str) -> bool | None:
            return await judge(text, CUTS_IN, "끼어들기", CUT_IN_WAIT_SECONDS, CUT_IN_THRESHOLD)

        try:
            yield Judge(finished, cuts_in)
        finally:
            for request in (left := list(requests)):
                request.cancel()
            await asyncio.gather(*left, return_exceptions=True)
