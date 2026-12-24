"""LLM 호출은 이 모듈 하나를 거친다 (ADR 0001). 제공자 오류를 ADR 0002 §6 에러 코드로 바꾼다.

밖으로 나가는 글은 여기서 개인정보를 가리고, 돌아온 답은 원래 값으로 되돌린다 (#257).
"""

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing, contextmanager
from contextvars import copy_context
from functools import lru_cache
from typing import Any, Literal, cast

import anthropic
import pydantic
from anthropic.types import MessageParam

from app import ai_hub
from app.config import Settings
from app.errors import ProblemError
from app.privacy import Mask

# 이미지 입력이 받는 형식
ImageType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
# (media_type, 원본 바이트). 요청 안에서만 쓰고 저장하지 않는다 (ADR 0002 §3)
type Image = tuple[ImageType, bytes]

# ponytail: 고정 타임아웃·재시도. 엔드포인트마다 달라야 하면 complete 인자로 올린다.
_TIMEOUT_SECONDS = 10.0
_MAX_RETRIES = 1
# REPLY_MODEL의 첫 조각을 기다리는 상한. 넘으면 지금 모델로 다시 만든다.
# 근거: docs/bench/reply-models.md "첫 조각 상한"
_REPLY_FIRST_CHUNK_SECONDS = 2.0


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


def _has_current_model(settings: Settings) -> bool:
    """지금 모델의 키가 있는지. 없으면(AI Hub를 끊은 뒤) OpenGateway가 실패해도 넘어갈 곳이 없다."""
    if settings.llm_provider == "ai_hub":
        return bool(settings.ai_hub_api_key)
    return bool(_client(_key(settings)).api_key)


def _ask_gateway[T](
    settings: Settings,
    task: str,
    gateway_model: str,
    model: str,
    timeout: float,
    ask: Callable[[float], T],
) -> T | None:
    """OpenGateway의 답. 쓸 수 없으면 None이나 빈 값이다. 지금 모델의 키가 없으면 오류를 올린다.

    넘어갈 곳이 있으면 timeout의 절반만 기다린다. server가 끊기 전에 지금 모델도 답해야 한다.
    """
    has_current = _has_current_model(settings)
    try:
        answer = ask(timeout / 2 if has_current else timeout)
    except Exception as e:  # stream()과 같다. 무엇이 실패하든 지금 모델이 답한다
        if not has_current:
            raise
        _log_fallback(task, gateway_model, model, e)
        return None
    if answer:
        _log_answered(task, gateway_model)
    elif has_current:
        _log_fallback(task, gateway_model, model, None)
    return answer


def complete(
    settings: Settings, *, model: str, system: str, prompt: str, max_tokens: int = 1024
) -> str:
    """한 번의 요청으로 텍스트 응답을 받는다. 텍스트 블록이 없으면 빈 문자열이다.

    TASK_MODEL이 있으면 그 모델이 답하고, 실패하거나 비면 model로 한 번 넘어간다.
    """
    mask = Mask()
    prompt, system = mask.hide(prompt), mask.hide(system)
    return mask.show(_complete(settings, model, mask.notice(system), prompt, max_tokens))


def _complete(settings: Settings, model: str, system: str, prompt: str, max_tokens: int) -> str:
    if settings.task_model:
        answer = _ask_gateway(
            settings,
            "task text",
            settings.task_model,
            model,
            _TIMEOUT_SECONDS,
            lambda seconds: ai_hub.complete(
                settings,
                model=settings.task_model,
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
                timeout=seconds,
                gateway=True,
            ),
        )
        if answer or not _has_current_model(settings):
            return answer or ""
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
    gateway_model: str | None = None,
) -> T | None:
    """구조화 출력(output_config.format)으로 output 스키마에 맞는 응답을 받는다.

    거절이나 max_tokens 잘림으로 스키마 응답이 없으면 None이다. image가 있으면 프롬프트 앞에 붙인다.
    gateway_model이 있으면 OpenGateway의 그 모델이 답하고, 실패하거나 None이면 model로 한 번
    넘어간다. 주지 않으면 TASK_MODEL이고, 사진은 지금 모델이 본다. 빈 문자열은 끈 것이다.
    """
    if gateway_model is None:
        gateway_model = "" if image else settings.task_model
    mask = Mask()
    prompt, system = mask.hide(prompt), mask.hide(system)
    return mask.show_in(
        _complete_json(
            settings,
            model,
            mask.notice(system),
            prompt,
            output,
            max_tokens,
            timeout,
            image,
            gateway_model,
        )
    )


def _complete_json[T: pydantic.BaseModel](
    settings: Settings,
    model: str,
    system: str,
    prompt: str,
    output: type[T],
    max_tokens: int,
    timeout: float,
    image: Image | None,
    gateway_model: str,
) -> T | None:
    if gateway_model:
        answer = _ask_gateway(
            settings,
            f"task {output.__name__}",
            gateway_model,
            model,
            timeout,
            lambda seconds: ai_hub.complete_json(
                settings,
                model=gateway_model,
                system=system,
                prompt=prompt,
                output=output,
                max_tokens=max_tokens,
                timeout=seconds,
                image=image,
                gateway=True,
            ),
        )
        if answer or not _has_current_model(settings):
            return answer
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


def _uses_reply_model(settings: Settings, messages: list[MessageParam]) -> bool:
    # 문자열이 아닌 content에는 이미지가 있을 수 있다. 이미지는 지금 모델이 본다
    return bool(settings.reply_model) and all(isinstance(m["content"], str) for m in messages)


def _log_answered(task: str, gateway_model: str) -> None:
    ai_hub.logger.info(
        "%s answered model=%s request_id=%s", task, gateway_model, ai_hub.request_id.get()
    )


def _log_fallback(task: str, gateway_model: str, model: str, error: Exception | None) -> None:
    # 오류 본문에는 대화가 섞일 수 있어 코드와 HTTP 상태만 남긴다. 402는 잔액 부족이다.
    # error가 없으면 답이 비었거나 스키마에 맞지 않은 것이다
    response = getattr(error and error.__cause__, "response", None)
    reason = type(error).__name__ if error else "INVALID_OUTPUT"
    if isinstance(error, ProblemError):
        reason = error.code
    ai_hub.logger.warning(
        "%s fallback from=%s to=%s reason=%s status=%s request_id=%s",
        task,
        gateway_model,
        model,
        reason,
        getattr(response, "status_code", None),
        ai_hub.request_id.get(),
    )


def _first_chunk(chunks: Generator[str]) -> str:
    """첫 조각. 상한을 넘으면 TimeoutError이고, 늦게 온 답은 버리고 연결을 닫는다."""
    # httpx 타임아웃은 읽기 한 번마다라 전체 상한이 되지 못한다. 스레드에서 읽고 기다림만 끊는다
    pool = ThreadPoolExecutor(1)
    future = pool.submit(copy_context().run, next, chunks)
    pool.shutdown(wait=False)
    try:
        return future.result(_REPLY_FIRST_CHUNK_SECONDS)
    except TimeoutError:
        future.add_done_callback(lambda _: chunks.close())
        raise


def _reply_stream(
    settings: Settings, model: str, system: str, messages: list[MessageParam], max_tokens: int
) -> Generator[str, None, bool]:
    """REPLY_MODEL의 답변 조각. 첫 조각 전에 실패하면 아무것도 내보내지 않고 False로 끝난다."""
    chunks = ai_hub.stream(
        settings,
        model=settings.reply_model,
        system=system,
        messages=cast(list[dict[str, Any]], messages),
        max_tokens=max_tokens,
        gateway=True,
    )
    try:
        first = _first_chunk(chunks)
    except Exception as e:  # 무엇이 실패하든 아직 보낸 것이 없으니 지금 모델이 답한다
        _log_fallback("reply", settings.reply_model, model, e)
        return False
    _log_answered("reply", settings.reply_model)
    with closing(chunks):
        yield first
        yield from chunks
    return True


def _hide(mask: Mask, system: str, messages: list[MessageParam]) -> tuple[str, list[MessageParam]]:
    """대화와 지시문에서 개인정보를 가린다. 문자열이 아닌 content는 그대로 둔다."""
    hidden = [
        cast(MessageParam, {**m, "content": mask.hide(m["content"])})
        if isinstance(m["content"], str)
        else m
        for m in messages
    ]
    return mask.notice(mask.hide(system)), hidden


def stream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[MessageParam],
    max_tokens: int = 2048,
) -> Iterator[str]:
    """응답 텍스트 조각을 받는 대로 내보낸다. 일부를 내보낸 뒤에도 ProblemError가 날 수 있다.

    REPLY_MODEL이 있으면 그 모델이 답하고, 첫 조각 전에 실패하면 model로 한 번 넘어간다.
    """
    mask = Mask()
    system, messages = _hide(mask, system, messages)
    with closing(_stream(settings, model, system, messages, max_tokens)) as chunks:
        yield from mask.show_stream(chunks)


def _stream(
    settings: Settings, model: str, system: str, messages: list[MessageParam], max_tokens: int
) -> Generator[str]:
    if _uses_reply_model(settings, messages) and (
        yield from _reply_stream(settings, model, system, messages, max_tokens)
    ):
        return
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
    mask = Mask()
    system, messages = _hide(mask, system, messages)
    async with aclosing(_astream(settings, model, system, messages, max_tokens)) as chunks:
        async for text in mask.show_astream(chunks):
            yield text


async def _astream(
    settings: Settings, model: str, system: str, messages: list[MessageParam], max_tokens: int
) -> AsyncGenerator[str]:
    if _uses_reply_model(settings, messages):
        async with aclosing(
            ai_hub.astream(
                settings,
                model=settings.reply_model,
                system=system,
                messages=cast(list[dict[str, Any]], messages),
                max_tokens=max_tokens,
                gateway=True,
            )
        ) as chunks:
            try:
                async with asyncio.timeout(_REPLY_FIRST_CHUNK_SECONDS):
                    first = await anext(chunks)
            except Exception as e:  # stream()과 같다. 취소(CancelledError)는 그대로 올라간다
                _log_fallback("reply", settings.reply_model, model, e)
            else:
                _log_answered("reply", settings.reply_model)
                yield first
                async for chunk in chunks:
                    yield chunk
                return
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
