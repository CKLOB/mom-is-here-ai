from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.auth import require_service_token
from app.config import Settings, get_settings
from app.errors import add_problem_handlers


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    add_problem_handlers(app)

    @app.get("/protected")
    def protected(_: Annotated[None, Depends(require_service_token)]) -> dict[str, str]:
        return {"ok": "yes"}

    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("current"),
        service_token_previous=SecretStr("previous"),
    )
    return TestClient(app)


@pytest.mark.parametrize("token", ["current", "previous"])
def test_accepts_current_and_previous_token(client: TestClient, token: str) -> None:
    res = client.get("/protected", headers={"Authorization": f"Bearer {token}"})

    assert res.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic current"}],
    ids=["missing", "wrong-token", "wrong-scheme"],
)
def test_rejects_without_valid_token(client: TestClient, headers: dict[str, str]) -> None:
    res = client.get("/protected", headers=headers)

    assert res.status_code == 401
    assert res.headers["content-type"] == "application/problem+json"
    assert res.headers["www-authenticate"] == "Bearer"
    assert res.json()["code"] == "UNAUTHORIZED"


def test_previous_token_is_optional() -> None:
    app = FastAPI()
    add_problem_handlers(app)

    @app.get("/protected")
    def protected(_: Annotated[None, Depends(require_service_token)]) -> None:
        return None

    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("current"))

    res = TestClient(app).get("/protected", headers={"Authorization": "Bearer "})

    assert res.status_code == 401
