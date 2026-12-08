from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.config import Settings, get_settings
from app.main import app

AUTH = {"Authorization": "Bearer token"}
BODY = {"situation": {"task": "빨래", "overdueDays": 1}, "style": "gentle", "intensity": 2}


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_generated_text_with_light_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> str:
        seen.update(kwargs)
        return "빨래 돌릴 시간이에요."

    monkeypatch.setattr(llm, "complete", fake)

    res = client.post("/v1/nags", json=BODY, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {"text": "빨래 돌릴 시간이에요."}
    assert seen["model"] == "claude-haiku-5-5"


def test_blocked_content_is_problem_json(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "complete", lambda settings, **kwargs: "한심하다")

    res = client.post("/v1/nags", json=BODY, headers=AUTH)

    assert res.status_code == 422
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "CONTENT_BLOCKED"
    assert res.json()["retryable"] is False


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/nags", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [{"style": "angry"}, {"intensity": 4}, {"situation": {"task": ""}}],
    ids=["unknown-style", "intensity-out-of-range", "empty-task"],
)
def test_rejects_invalid_input(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/nags", json=BODY | patch, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
