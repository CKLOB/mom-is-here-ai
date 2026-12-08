"""LLM 호출은 이 모듈 하나를 거친다 (ADR 0001). 제공자 오류를 ADR 0002 §6 에러 코드로 바꾼다."""

from functools import lru_cache
from typing import Any

import anthropic
from anthropic.types import OutputConfigParam

from app.config import Settings
from app.errors import ProblemError

# ponytail: 고정 타임아웃·재시도. 엔드포인트마다 달라야 하면 complete 인자로 올린다.
_TIMEOUT_SECONDS = 10.0
_MAX_RETRIES = 1


@lru_cache
def _client(api_key: str | None) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=_MAX_RETRIES)


def complete(
    settings: Settings,
    *,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 1024,
    output_schema: dict[str, Any] | None = None,
) -> str:
    """한 번의 요청으로 텍스트 응답을 받는다. 텍스트 블록이 없으면 빈 문자열이다.

    output_schema를 주면 구조화 출력(output_config.format)으로 그 스키마의 JSON 문자열을 받는다.
    """
    key = settings.anthropic_api_key
    output_config: OutputConfigParam = {"effort": "low"}
    if output_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": output_schema}
    try:
        response = _client(key.get_secret_value() if key else None).messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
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
