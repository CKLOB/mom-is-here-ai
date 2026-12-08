"""SSE 스트림 응답 (ADR 0002 §4). 서비스 이벤트를 delta·done·error 이벤트로 바꾼다."""

import logging
from collections.abc import Iterable, Iterator
from typing import Any

from fastapi import Request
from fastapi.sse import ServerSentEvent
from pydantic import BaseModel

from app.errors import Problem, ProblemError

logger = logging.getLogger(__name__)


def _event(name: str, data: BaseModel) -> Any:
    # ServerSentEvent는 반환 주석 검사를 거치지 않는다. 주석은 openapi itemSchema 문서용이다
    return ServerSentEvent(event=name, data=data.model_dump(mode="json", by_alias=True))


def sse_events(
    events: Iterable[BaseModel], delta: type[BaseModel], request: Request
) -> Iterator[Any]:
    """delta 타입 이벤트는 `delta`, 나머지는 `done`으로 보낸다.

    도중 실패는 Problem 본문의 `error` 이벤트 하나로 보내고 스트림을 닫는다.
    """
    try:
        for event in events:
            yield _event("delta" if isinstance(event, delta) else "done", event)
    except ProblemError as e:
        yield _event("error", Problem.of(e, request))
    except Exception:
        logger.exception("SSE 스트림 처리 중 예외")
        error = ProblemError(500, "INTERNAL_ERROR", "서버 내부 오류가 발생했습니다.")
        yield _event("error", Problem.of(error, request))
