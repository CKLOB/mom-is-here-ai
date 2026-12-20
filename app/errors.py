"""RFC 9457 Problem Details 에러 응답 (ADR 0002 §6)."""

import logging
from collections.abc import Mapping
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection

from app.schemas import CamelModel

logger = logging.getLogger(__name__)

_CODES = {
    400: "INVALID_INPUT",
    401: "UNAUTHORIZED",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    422: "INVALID_INPUT",
}


class ProblemError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        detail: str,
        *,
        retryable: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.retryable = retryable
        self.headers = headers


class Problem(CamelModel):
    """RFC 9457 Problem Details 본문. SSE `error` 이벤트도 같은 본문을 쓴다 (ADR 0002 §6)."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str
    code: str = Field(
        description="기계용 코드. 예: INVALID_INPUT, CONTENT_BLOCKED, UPSTREAM_TIMEOUT"
    )
    retryable: bool
    request_id: str | None

    @classmethod
    def of(cls, error: ProblemError, request: HTTPConnection) -> "Problem":
        return cls(
            title=HTTPStatus(error.status).phrase,
            status=error.status,
            detail=error.detail,
            code=error.code,
            retryable=error.retryable,
            request_id=request.headers.get("x-request-id"),
        )


def _problem(request: Request, error: ProblemError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status,
        media_type="application/problem+json",
        headers=error.headers,
        content=Problem.of(error, request).model_dump(by_alias=True),
    )


async def _handle_problem(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ProblemError)
    return _problem(request, exc)


async def _handle_http(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    code = _CODES.get(exc.status_code, "HTTP_ERROR")
    return _problem(request, ProblemError(exc.status_code, code, exc.detail, headers=exc.headers))


async def _handle_validation(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    return _problem(request, ProblemError(422, "INVALID_INPUT", detail))


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("처리되지 않은 예외")
    return _problem(request, ProblemError(500, "INTERNAL_ERROR", "서버 내부 오류가 발생했습니다."))


def add_problem_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ProblemError, _handle_problem)
    app.add_exception_handler(HTTPException, _handle_http)
    app.add_exception_handler(RequestValidationError, _handle_validation)
    app.add_exception_handler(Exception, _handle_unexpected)
