"""LLM 호출은 이 모듈 하나를 거친다 (ADR 0001). 제공자 오류를 ADR 0002 §6 에러 코드로 바꾼다."""

from collections.abc import Iterator
from functools import lru_cache

import anthropic
from anthropic.types import MessageParam

from app.config import Settings
from app.errors import ProblemError

# ponytail: 고정 타임아웃·재시도. 엔드포인트마다 달라야 하면 complete 인자로 올린다.
_TIMEOUT_SECONDS = 10.0
_MAX_RETRIES = 1


@lru_cache
def _client(api_key: str | None) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=_MAX_RETRIES)


def complete(
    settings: Settings, *, model: str, system: str, prompt: str, max_tokens: int = 1024
) -> str:
    """한 번의 요청으로 텍스트 응답을 받는다. 텍스트 블록이 없으면 빈 문자열이다."""
    key = settings.anthropic_api_key
    try:
        response = _client(key.get_secret_value() if key else None).messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
        )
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
    return "".join(block.text for block in response.content if block.type == "text")


def stream(
    settings: Settings,
    *,
    model: str,
    system: str,
    messages: list[MessageParam],
    max_tokens: int = 2048,
) -> Iterator[str]:
    """응답 텍스트 조각을 받는 대로 내보낸다. 일부를 내보낸 뒤에도 ProblemError가 날 수 있다."""
    key = settings.anthropic_api_key
    try:
        with _client(key.get_secret_value() if key else None).messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": "low"},
        ) as s:
            yield from s.text_stream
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
    except anthropic.APIStatusError as e:
        # 스트림 도중 SSE error 이벤트(과부하 등)는 HTTP 200 위에서 온다
        if e.status_code >= 400:
            raise
        raise ProblemError(
            503, "UPSTREAM_UNAVAILABLE", "LLM 응답 스트림이 중단되었습니다.", retryable=True
        ) from e
