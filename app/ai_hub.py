"""AI Hub's verified OpenAI-compatible chat and embedding subset.

gateway=True면 OpenGateway로 보낸다(#140, #168). 형식 차이는 _request와 _strict_format에만 둔다.
"""

import asyncio
import base64
import json
import logging
import re
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from contextlib import aclosing, asynccontextmanager, closing, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import ProblemError

request_id: ContextVar[str] = ContextVar("ai_request_id", default="")
logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False

# 통화 턴 사이(답변 재생 + 사용자 발화)에도 연결이 남게 httpx 기본값 5초보다 길게 둔다.
# 서버가 먼저 닫은 연결은 httpcore가 꺼내기 전에 걸러 낸다
_LIMITS = httpx.Limits(max_keepalive_connections=20, keepalive_expiry=60)
# [DONE] 뒤 본문 끝을 기다리는 상한. 끝까지 읽어야 연결이 풀로 돌아간다
_DRAIN_SECONDS = 0.1
# 재사용한 연결을 서버가 그 순간 닫았을 때 나는 오류
_DROPPED = (httpx.NetworkError, httpx.RemoteProtocolError)
_CONNECT_EVENT = "connection.connect_tcp.started"
_OPENGATEWAY_URL = "https://apis.opengateway.ai/v1/chat/completions"


class ReusingClient(httpx.Client):
    """재사용한 연결이 끊겨 있으면 한 번만 다시 보낸다.

    새로 연 연결의 실패와 타임아웃은 그대로 올린다.
    """

    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        opened = False

        def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal opened
            opened = opened or event == _CONNECT_EVENT

        request.extensions = {**request.extensions, "trace": trace}
        try:
            return super().send(request, **kwargs)
        except _DROPPED:
            if opened:
                raise
            return super().send(request, **kwargs)


class ReusingAsyncClient(httpx.AsyncClient):
    """ReusingClient의 비동기판."""

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        opened = False

        async def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal opened
            opened = opened or event == _CONNECT_EVENT

        request.extensions = {**request.extensions, "trace": trace}
        try:
            return await super().send(request, **kwargs)
        except _DROPPED:
            if opened:
                raise
            return await super().send(request, **kwargs)


# 앱 lifespan 동안만 있다. 동기 클라이언트는 여러 스레드가 함께 쓰고(httpx가 스레드 안전),
# 비동기 클라이언트는 lifespan과 요청이 도는 이벤트 루프 하나에서만 쓴다
_shared: httpx.Client | None = None
_shared_async: httpx.AsyncClient | None = None


@asynccontextmanager
async def shared_clients() -> AsyncIterator[None]:
    """앱이 떠 있는 동안 AI Hub 연결을 재사용하고 종료 때 닫는다."""
    global _shared, _shared_async
    with ReusingClient(limits=_LIMITS) as client:
        async with ReusingAsyncClient(limits=_LIMITS) as async_client:
            _shared, _shared_async = client, async_client
            try:
                yield
            finally:
                _shared = _shared_async = None


@contextmanager
def http_client() -> Iterator[httpx.Client]:
    """공유 클라이언트. 앱 밖(스크립트·평가)에서는 호출마다 열고 닫는다.

    타임아웃은 요청마다 준다.
    """
    if _shared is not None:
        yield _shared
        return
    with httpx.Client() as client:
        yield client


@asynccontextmanager
async def _async_http_client() -> AsyncIterator[httpx.AsyncClient]:
    if _shared_async is not None:
        yield _shared_async
        return
    async with httpx.AsyncClient() as client:
        yield client


def _quota(response: httpx.Response) -> bool:
    return response.status_code == 429 and any(
        word in response.text.lower() for word in ("quota", "credit", "daily", "limit_exceeded")
    )


def _post(
    client: httpx.Client, request: dict[str, Any], timeout: float, gateway: bool
) -> httpx.Response:
    for attempt in range(2):
        started = time.monotonic()
        response = client.post(**request, timeout=timeout)
        logger.info(
            "%s chat status=%s model=%s duration_ms=%d request_id=%s upstream_request_id=%s",
            _name(gateway),
            response.status_code,
            request["json"]["model"],
            int((time.monotonic() - started) * 1000),
            request_id.get(),
            response.headers.get("x-request-id", ""),
        )
        if response.status_code == 429 and not _quota(response) and attempt == 0:
            time.sleep(0.5)
            continue
        response.raise_for_status()
        return response
    raise AssertionError("unreachable")


@lru_cache
def _concurrency_slot(limit: int) -> threading.BoundedSemaphore:
    # 크기별로 세마포어를 하나씩 캐싱한다. 운영은 같은 설정값을 쓰므로 사실상 전역 하나다
    return threading.BoundedSemaphore(limit)


@contextmanager
def _slot(settings: Settings) -> Iterator[None]:
    slot = _concurrency_slot(settings.ai_hub_max_concurrency)
    if not slot.acquire(timeout=5):
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "LLM concurrency limit", retryable=True)
    try:
        yield
    finally:
        slot.release()


@asynccontextmanager
async def _aslot(settings: Settings) -> AsyncIterator[None]:
    slot = _concurrency_slot(settings.ai_hub_max_concurrency)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    while not slot.acquire(blocking=False):
        if loop.time() >= deadline:
            raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "LLM concurrency limit", retryable=True)
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        slot.release()


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.ai_hub_api_key:
        raise ValueError("AI_HUB_API_KEY is required")
    return {"Authorization": f"Bearer {settings.ai_hub_api_key.get_secret_value()}"}


def _url(settings: Settings) -> str:
    return f"{settings.ai_hub_base_url.rstrip('/')}/chat/completions"


def _body(
    model: str, system: str, messages: list[dict[str, Any]], max_tokens: int
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
    }


def _request(
    settings: Settings,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    gateway: bool,
    **extra: Any,
) -> dict[str, Any]:
    """httpx post()·stream()에 넘길 url·headers·json."""
    body = _body(model, system, messages, max_tokens) | extra
    if not gateway:
        return {"url": _url(settings), "headers": _headers(settings), "json": body}
    if not settings.opengateway_api_key:
        raise ValueError("OPENGATEWAY_API_KEY is required")
    # max_tokens는 폐기 예정이고, 추론을 끄지 않으면 첫 조각이 늦다 (docs/bench/reply-models.md)
    body["max_completion_tokens"] = body.pop("max_tokens")
    body["reasoning_effort"] = "none"
    key = settings.opengateway_api_key.get_secret_value()
    return {
        "url": _OPENGATEWAY_URL,
        "headers": {"Authorization": f"Bearer {key}"},
        "json": body,
    }


def _strict_format(output: type[BaseModel]) -> dict[str, Any]:
    """OpenAI 구조화 출력(strict)의 response_format.

    모든 필드가 required여야 해서 기본값이 있는 필드도 넣는다. 길이 제한처럼 스키마에서 빠지는
    제약은 받은 뒤 pydantic이 검사한다.
    """
    schema = anthropic.transform_schema(output)
    for node in (schema, *schema.get("$defs", {}).values()):
        if "properties" in node:
            node["required"] = list(node["properties"])
    return {
        "type": "json_schema",
        "json_schema": {"name": output.__name__, "strict": True, "schema": schema},
    }


def _name(gateway: bool) -> str:
    return "OpenGateway" if gateway else "AI Hub"


def _error(error: Exception) -> ProblemError:
    if isinstance(error, httpx.TimeoutException):
        return ProblemError(504, "UPSTREAM_TIMEOUT", "LLM provider timed out", retryable=True)
    if isinstance(error, httpx.HTTPStatusError):
        if _quota(error.response):
            return ProblemError(
                503, "UPSTREAM_QUOTA_EXHAUSTED", "LLM quota exhausted", retryable=False
            )
        if error.response.status_code == 429:
            return ProblemError(
                503, "UPSTREAM_UNAVAILABLE", "LLM concurrency limit", retryable=True
            )
        if error.response.status_code < 500 and error.response.status_code != 408:
            return ProblemError(502, "UPSTREAM_INVALID_RESPONSE", "LLM provider rejected request")
    return ProblemError(503, "UPSTREAM_UNAVAILABLE", "LLM provider unavailable", retryable=True)


_THINK_TAGS = ("<think>", "</think>")
_THINK_TAG = re.compile("|".join(_THINK_TAGS), re.IGNORECASE)
_THINK_CLOSE = re.compile(_THINK_TAGS[1], re.IGNORECASE)


class _ThinkFilter:
    """답변에 섞여 온 추론 블록(<think>…</think>)을 거른다. 답변 하나에 하나씩 만든다.

    태그가 될 수 있는 꼬리만 붙잡고 나머지는 받는 대로 내보낸다. 닫히지 않은 추론은 버린다.
    여는 태그 없이 </think>만 오면 아직 내보내지 않은 앞부분을 버린다. 비스트림은 답변을 한 번에
    넣으므로 앞부분이 모두 빠지지만, 스트림에서 이미 내보낸 조각은 되돌릴 수 없다.
    """

    def __init__(self) -> None:
        self._held = ""
        self._thinking = False
        # 답변 맨 앞과 태그 뒤의 공백을 뺀다. 태그 앞 글자와 붙어 버리면 그대로 둔다
        self._trim = True
        self._after_space = True
        self.removed = False

    def _visible(self, text: str) -> str:
        if self._trim:
            text = text.lstrip()
        if text:
            self._trim = False
            self._after_space = text[-1].isspace()
        return text

    def feed(self, chunk: str) -> str:
        text, self._held = self._held + chunk, ""
        out = ""
        while tag := (_THINK_CLOSE if self._thinking else _THINK_TAG).search(text):
            opening = tag.group().lower() == _THINK_TAGS[0]
            if opening:
                out += self._visible(text[: tag.start()])
            elif not self._thinking:
                out, self._after_space = "", True
            self._trim = self._after_space
            self._thinking = opening
            self.removed = True
            text = text[tag.end() :]
        at = text.rfind("<")
        if at >= 0 and any(t.startswith(text[at:].lower()) for t in _THINK_TAGS):
            text, self._held = text[:at], text[at:]
        return out if self._thinking else out + self._visible(text)

    def flush(self) -> str:
        """붙잡아 둔 꼬리. 태그가 되지 못했으면 답변 글자다."""
        text, self._held = self._held, ""
        return "" if self._thinking else self._visible(text)


def _log_removed(think: _ThinkFilter, model: str, name: str) -> None:
    # 추론 내용은 남기지 않는다
    if think.removed:
        logger.warning(
            "%s reasoning removed model=%s unclosed=%s request_id=%s",
            name,
            model,
            think._thinking,
            request_id.get(),
        )


def _answer(payload: dict[str, Any], model: str, name: str, *, drop_truncated: bool = False) -> str:
    think = _ThinkFilter()
    text = think.feed(_text(payload)) + think.flush()
    _log_removed(think, model, name)
    if drop_truncated:
        length = payload["choices"][0].get("finish_reason") == "length"
        if think._thinking or length:
            logger.warning(
                "%s truncated answer reason=%s model=%s request_id=%s",
                name,
                "length" if length else "unclosed_reasoning",
                model,
                request_id.get(),
            )
            return ""
    return text


# 스트림 답변이 비면 한 번만 다시 요청한다
_STREAM_ATTEMPTS = 2


def _empty_answer() -> ProblemError:
    return ProblemError(503, "UPSTREAM_UNAVAILABLE", "LLM answer is empty", retryable=True)


def _text(payload: dict[str, Any]) -> str:
    try:
        message = payload["choices"][0]["message"]
        value = message["content"]
        if value is None and message.get("refusal"):  # OpenAI 구조화 출력의 거절. 답이 없는 것이다
            return ""
        if not isinstance(value, str):
            raise ValueError("non-text response")
        return value
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ProblemError(502, "UPSTREAM_INVALID_RESPONSE", "Invalid LLM response") from e


def _json_response(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("non-object response")
        return payload
    except ValueError as e:
        raise ProblemError(502, "UPSTREAM_INVALID_RESPONSE", "Invalid LLM response") from e


def complete(
    settings: Settings,
    *,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int,
    timeout: float = 20,
    gateway: bool = False,
) -> str:
    """한 번에 받은 답변. 중간에 끊긴 답변은 쓸 수 없으므로 빈 문자열이다."""
    try:
        with nullcontext() if gateway else _slot(settings), http_client() as client:
            messages = [{"role": "user", "content": prompt}]
            response = _post(
                client,
                _request(settings, model, system, messages, max_tokens, gateway),
                timeout,
                gateway,
            )
            return _answer(_json_response(response), model, _name(gateway), drop_truncated=True)
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
        raise _error(e) from e


def complete_json[T: BaseModel](
    settings: Settings,
    *,
    model: str,
    system: str,
    prompt: str,
    output: type[T],
    max_tokens: int,
    timeout: float,
    image: tuple[str, bytes] | None,
    gateway: bool = False,
) -> T | None:
    extra: dict[str, Any] = {}
    if gateway:
        extra["response_format"] = _strict_format(output)
    else:  # AI Hub는 스키마를 강제하지 못한다 (ADR 0006)
        system += (
            "\nReturn only one JSON object matching this schema. No markdown or explanation:\n"
            + json.dumps(output.model_json_schema(), ensure_ascii=False)
        )
    content: str | list[dict[str, Any]] = prompt
    if image:
        media_type, data = image
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{base64.b64encode(data).decode()}"},
            },
            {"type": "text", "text": prompt},
        ]
    try:
        with nullcontext() if gateway else _slot(settings), http_client() as client:
            messages = [{"role": "user", "content": content}]
            response = _post(
                client,
                _request(settings, model, system, messages, max_tokens, gateway, **extra),
                timeout,
                gateway,
            )
            answer = _answer(_json_response(response), model, _name(gateway))
            return output.model_validate_json(answer, strict=True)
    except (ValidationError, ValueError):
        return None
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
        raise _error(e) from e


def stream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    gateway: bool = False,
) -> Generator[str]:
    """추론을 거른 답변 조각을 내보낸다.

    추론만 하다 끝나는 등 답이 비면 한 번 다시 요청하고, 또 비면 재시도 가능한 오류를 던진다.
    gateway면 다시 요청하지 않는다. 부르는 쪽(app/llm.py)이 지금 모델로 넘어간다.
    """
    for _ in range(1 if gateway else _STREAM_ATTEMPTS):
        think = _ThinkFilter()
        answered = False
        with closing(
            _stream_raw(
                settings,
                model=model,
                system=system,
                messages=messages,
                max_tokens=max_tokens,
                gateway=gateway,
            )
        ) as chunks:
            for chunk in chunks:
                if text := think.feed(chunk):
                    answered = True
                    yield text
        if text := think.flush():
            answered = True
            yield text
        _log_removed(think, model, _name(gateway))
        if answered:
            return
        logger.warning(
            "%s empty answer model=%s request_id=%s", _name(gateway), model, request_id.get()
        )
    raise _empty_answer()


def _stream_raw(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    gateway: bool = False,
) -> Generator[str]:
    started = time.monotonic()
    try:
        with (
            nullcontext() if gateway else _slot(settings),
            http_client() as client,
            client.stream(
                "POST",
                **_request(settings, model, system, messages, max_tokens, gateway, stream=True),
                timeout=30,
            ) as response,
        ):
            if response.is_error:  # 읽어 두지 않으면 _quota가 본문을 볼 때 ResponseNotRead가 난다
                response.read()
            response.raise_for_status()
            logger.info(
                "%s chat stream status=%s model=%s start_ms=%d "
                "request_id=%s upstream_request_id=%s",
                _name(gateway),
                response.status_code,
                model,
                int((time.monotonic() - started) * 1000),
                request_id.get(),
                response.headers.get("x-request-id", ""),
            )
            done = False
            # ponytail: [DONE]에서 끊어 이 연결은 재사용되지 않는다. 통화는 astream을 쓴다.
            # /v1/chat 지연이 문제가 되면 astream처럼 본문 끝까지 읽는다
            for line in response.iter_lines():
                if line.startswith("data:"):  # OpenGateway는 콜론 뒤에 공백을 넣지 않는다
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                    except (ValueError, KeyError, IndexError, TypeError) as e:
                        raise ProblemError(
                            502, "UPSTREAM_INVALID_RESPONSE", "Invalid LLM stream"
                        ) from e
                    if delta:
                        yield delta
            if not done:
                raise ProblemError(
                    503, "UPSTREAM_UNAVAILABLE", "LLM stream ended early", retryable=True
                )
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
        raise _error(e) from e


async def astream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    gateway: bool = False,
) -> AsyncGenerator[str]:
    """추론을 거른 답변 조각을 내보낸다.

    추론만 하다 끝나는 등 답이 비면 한 번 다시 요청하고, 또 비면 재시도 가능한 오류를 던진다.
    gateway면 다시 요청하지 않는다. 부르는 쪽(app/llm.py)이 지금 모델로 넘어간다.
    """
    for _ in range(1 if gateway else _STREAM_ATTEMPTS):
        think = _ThinkFilter()
        answered = False
        async with aclosing(
            _astream_raw(
                settings,
                model=model,
                system=system,
                messages=messages,
                max_tokens=max_tokens,
                gateway=gateway,
            )
        ) as chunks:
            async for chunk in chunks:
                if text := think.feed(chunk):
                    answered = True
                    yield text
        if text := think.flush():
            answered = True
            yield text
        _log_removed(think, model, _name(gateway))
        if answered:
            return
        logger.warning(
            "%s empty answer model=%s request_id=%s", _name(gateway), model, request_id.get()
        )
    raise _empty_answer()


async def _astream_raw(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    gateway: bool = False,
) -> AsyncGenerator[str]:
    started = time.monotonic()
    try:
        async with (
            nullcontext() if gateway else _aslot(settings),
            _async_http_client() as client,
            client.stream(
                "POST",
                **_request(settings, model, system, messages, max_tokens, gateway, stream=True),
                timeout=30,
            ) as response,
        ):
            if response.is_error:  # 읽어 두지 않으면 _quota가 본문을 볼 때 ResponseNotRead가 난다
                await response.aread()
            response.raise_for_status()
            logger.info(
                "%s chat async stream status=%s model=%s start_ms=%d "
                "request_id=%s upstream_request_id=%s",
                _name(gateway),
                response.status_code,
                model,
                int((time.monotonic() - started) * 1000),
                request_id.get(),
                response.headers.get("x-request-id", ""),
            )
            done = False
            lines = response.aiter_lines()
            async for line in lines:
                if line.startswith("data:"):  # OpenGateway는 콜론 뒤에 공백을 넣지 않는다
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                    except (ValueError, KeyError, IndexError, TypeError) as e:
                        raise ProblemError(
                            502, "UPSTREAM_INVALID_RESPONSE", "Invalid LLM stream"
                        ) from e
                    if delta:
                        yield delta
            if not done:
                raise ProblemError(
                    503, "UPSTREAM_UNAVAILABLE", "LLM stream ended early", retryable=True
                )
            with suppress(TimeoutError, httpx.HTTPError):
                async with asyncio.timeout(_DRAIN_SECONDS):
                    async for _ in lines:
                        pass
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
        raise _error(e) from e
