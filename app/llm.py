"""LLM 호출은 이 모듈 하나를 거친다 (ADR 0001). 제공자 오류를 ADR 0002 §6 에러 코드로 바꾼다."""

import base64
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Literal, cast

import anthropic
import pydantic
from anthropic.types import MessageParam

from app import ai_hub
from app.config import Settings
from app.errors import ProblemError

# 이미지 입력이 받는 형식
ImageType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
# (media_type, 원본 바이트). 요청 안에서만 쓰고 저장하지 않는다 (ADR 0002 §3)
type Image = tuple[ImageType, bytes]

# ponytail: 고정 타임아웃·재시도. 엔드포인트마다 달라야 하면 complete 인자로 올린다.
_TIMEOUT_SECONDS = 10.0
_MAX_RETRIES = 1


@lru_cache
def _client(api_key: str | None) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=_MAX_RETRIES)


@lru_cache
def _async_client(api_key: str | None) -> anthropic.AsyncAnthropic:
    # ponytail: 프로세스 전체에서 클라이언트 하나를 쓴다. uvicorn 이벤트 루프가 하나라는 가정이다
    return anthropic.AsyncAnthropic(
        api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=_MAX_RETRIES
    )


def _key(settings: Settings) -> str | None:
    key = settings.anthropic_api_key
    return key.get_secret_value() if key else None


@contextmanager
def _upstream_errors() -> Iterator[None]:
    try:
        yield
    except anthropic.APITimeoutError as e:
        raise ProblemError(
            504, "UPSTREAM_TIMEOUT", "LLM 응답 시간이 초과되었습니다.", retryable=True
        ) from e
    except (
        anthropic.APIConnectionError,
        anthropic.RateLimitError,
        anthropic.InternalServerError,
    ) as e:
        raise ProblemError(
            503, "UPSTREAM_UNAVAILABLE", "LLM 제공자를 사용할 수 없습니다.", retryable=True
        ) from e


def complete(
    settings: Settings, *, model: str, system: str, prompt: str, max_tokens: int = 1024
) -> str:
    """한 번의 요청으로 텍스트 응답을 받는다. 텍스트 블록이 없으면 빈 문자열이다."""
    if settings.llm_provider == "ai_hub":
        return ai_hub.complete(
            settings, model=model, system=system, prompt=prompt, max_tokens=max_tokens
        )
    with _upstream_errors():
        response = _client(_key(settings)).messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
        )
    return "".join(block.text for block in response.content if block.type == "text")


def complete_json[T: pydantic.BaseModel](
    settings: Settings,
    *,
    model: str,
    system: str,
    prompt: str,
    output: type[T],
    max_tokens: int = 2048,
    timeout: float = _TIMEOUT_SECONDS,
    image: Image | None = None,
) -> T | None:
    """구조화 출력(output_config.format)으로 output 스키마에 맞는 응답을 받는다.

    거절이나 max_tokens 잘림으로 스키마 응답이 없으면 None이다. image가 있으면 프롬프트 앞에 붙인다.
    """
    if settings.llm_provider == "ai_hub":
        return ai_hub.complete_json(
            settings,
            model=model,
            system=system,
            prompt=prompt,
            output=output,
            max_tokens=max_tokens,
            timeout=timeout,
            image=image,
        )
    content: str | list[anthropic.types.ContentBlockParam] = prompt
    if image:
        media_type, data = image
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.standard_b64encode(data).decode(),
                },
            },
            {"type": "text", "text": prompt},
        ]
    try:
        with _upstream_errors():
            response = _client(_key(settings)).messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=output,
                timeout=timeout,
            )
    except pydantic.ValidationError:
        return None
    return response.parsed_output


def stream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[MessageParam],
    max_tokens: int = 2048,
) -> Iterator[str]:
    """응답 텍스트 조각을 받는 대로 내보낸다. 일부를 내보낸 뒤에도 ProblemError가 날 수 있다."""
    if settings.llm_provider == "ai_hub":
        yield from ai_hub.stream(
            settings,
            model=model,
            system=system,
            messages=cast(list[dict[str, Any]], messages),
            max_tokens=max_tokens,
        )
        return
    try:
        with (
            _upstream_errors(),
            _client(_key(settings)).messages.stream(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config={"effort": "low"},
            ) as s,
        ):
            yield from s.text_stream
    except anthropic.APIStatusError as e:
        # 스트림 도중 SSE error 이벤트(과부하 등)는 HTTP 200 위에서 일반 APIStatusError로 온다.
        # 4xx(잘못된 키·요청)는 complete()와 같이 그대로 올린다. 재시도해도 안 되는 우리 쪽
        # 버그이므로 UPSTREAM_*로 숨기지 않고 INTERNAL_ERROR로 기록한다
        if e.status_code >= 400:
            raise
        raise _stream_broken() from e


def _stream_broken() -> ProblemError:
    return ProblemError(
        503, "UPSTREAM_UNAVAILABLE", "LLM 응답 스트림이 중단되었습니다.", retryable=True
    )


async def astream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[MessageParam],
    max_tokens: int = 1024,
) -> AsyncIterator[str]:
    """stream의 비동기판. 실시간 통화가 발화 중단 때 바로 취소할 수 있게 쓴다."""
    if settings.llm_provider == "ai_hub":
        async for chunk in ai_hub.astream(
            settings,
            model=model,
            system=system,
            messages=cast(list[dict[str, Any]], messages),
            max_tokens=max_tokens,
        ):
            yield chunk
        return
    try:
        with _upstream_errors():
            async with _async_client(_key(settings)).messages.stream(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config={"effort": "low"},
            ) as s:
                async for text in s.text_stream:
                    yield text
    except anthropic.APIStatusError as e:
        if e.status_code >= 400:  # stream()과 같다
            raise
        raise _stream_broken() from e
