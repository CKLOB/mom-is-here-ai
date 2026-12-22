"""AI Hub's verified OpenAI-compatible chat and embedding subset."""

import asyncio
import base64
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import ProblemError

request_id: ContextVar[str] = ContextVar("ai_request_id", default="")
logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False


def _quota(response: httpx.Response) -> bool:
    return response.status_code == 429 and any(
        word in response.text.lower() for word in ("quota", "credit", "daily", "limit_exceeded")
    )


def _post(client: httpx.Client, settings: Settings, body: dict[str, Any]) -> httpx.Response:
    for attempt in range(2):
        started = time.monotonic()
        response = client.post(_url(settings), headers=_headers(settings), json=body)
        logger.info(
            "AI Hub chat status=%s model=%s duration_ms=%d request_id=%s upstream_request_id=%s",
            response.status_code,
            body["model"],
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


def _text(payload: dict[str, Any]) -> str:
    try:
        value = payload["choices"][0]["message"]["content"]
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


def complete(settings: Settings, *, model: str, system: str, prompt: str, max_tokens: int) -> str:
    try:
        with _slot(settings), httpx.Client(timeout=20) as client:
            response = _post(
                client,
                settings,
                _body(model, system, [{"role": "user", "content": prompt}], max_tokens),
            )
            return _text(_json_response(response))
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
) -> T | None:
    instruction = (
        "Return only one JSON object matching this schema. No markdown or explanation:\n"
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
        with _slot(settings), httpx.Client(timeout=timeout) as client:
            response = _post(
                client,
                settings,
                _body(
                    model,
                    system + "\n" + instruction,
                    [{"role": "user", "content": content}],
                    max_tokens,
                ),
            )
            return output.model_validate_json(_text(_json_response(response)), strict=True)
    except (ValidationError, ValueError):
        return None
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
        raise _error(e) from e


def stream(
    settings: Settings, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int
) -> Iterator[str]:
    started = time.monotonic()
    try:
        with (
            _slot(settings),
            httpx.Client(timeout=30) as client,
            client.stream(
                "POST",
                _url(settings),
                headers=_headers(settings),
                json={**_body(model, system, messages, max_tokens), "stream": True},
            ) as response,
        ):
            response.raise_for_status()
            logger.info(
                "AI Hub chat stream status=%s model=%s start_ms=%d "
                "request_id=%s upstream_request_id=%s",
                response.status_code,
                model,
                int((time.monotonic() - started) * 1000),
                request_id.get(),
                response.headers.get("x-request-id", ""),
            )
            done = False
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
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
    settings: Settings, *, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int
) -> AsyncIterator[str]:
    started = time.monotonic()
    try:
        async with (
            _aslot(settings),
            httpx.AsyncClient(timeout=30) as client,
            client.stream(
                "POST",
                _url(settings),
                headers=_headers(settings),
                json={**_body(model, system, messages, max_tokens), "stream": True},
            ) as response,
        ):
            response.raise_for_status()
            logger.info(
                "AI Hub chat async stream status=%s model=%s start_ms=%d "
                "request_id=%s upstream_request_id=%s",
                response.status_code,
                model,
                int((time.monotonic() - started) * 1000),
                request_id.get(),
                response.headers.get("x-request-id", ""),
            )
            done = False
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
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
