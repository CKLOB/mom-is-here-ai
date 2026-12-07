from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.errors import ProblemError, add_problem_handlers


class Body(BaseModel):
    name: str


def make_client() -> TestClient:
    app = FastAPI()
    add_problem_handlers(app)

    @app.get("/upstream")
    def upstream() -> None:
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "제공자 응답 없음", retryable=True)

    @app.post("/body")
    def body(_: Body) -> None:
        return None

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret internal message")

    return TestClient(app, raise_server_exceptions=False)


def test_problem_error_is_rendered_as_problem_details() -> None:
    res = make_client().get("/upstream", headers={"X-Request-Id": "req-1"})

    assert res.status_code == 503
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json() == {
        "type": "about:blank",
        "title": "Service Unavailable",
        "status": 503,
        "detail": "제공자 응답 없음",
        "code": "UPSTREAM_UNAVAILABLE",
        "retryable": True,
        "requestId": "req-1",
    }


def test_validation_error_is_invalid_input() -> None:
    res = make_client().post("/body", json={})

    assert res.status_code == 422
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "INVALID_INPUT"
    assert res.json()["retryable"] is False
    assert res.json()["requestId"] is None


def test_unknown_route_is_not_found() -> None:
    res = make_client().get("/missing")

    assert res.status_code == 404
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "NOT_FOUND"


def test_unhandled_exception_hides_internal_message() -> None:
    res = make_client().get("/boom")

    assert res.status_code == 500
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "INTERNAL_ERROR"
    assert "secret" not in res.text
