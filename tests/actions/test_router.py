from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.actions.service import PlanDraft
from app.config import Settings, get_settings
from app.errors import ProblemError
from app.main import app

AUTH = {"Authorization": "Bearer token"}
BODY = {"message": "내일 3시에 치과 넣어줘", "now": "2026-12-23T10:00:00+09:00"}
DRAFT = {
    "kind": "ADD_EVENT",
    "title": "치과",
    "said": [{"slot": "date", "text": "내일"}, {"slot": "time", "text": "3시"}],
}


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_commands_in_camel_case_with_a_short_timeout(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> PlanDraft:
        seen.update(kwargs)
        return PlanDraft.model_validate({"commands": [DRAFT]})

    monkeypatch.setattr(llm, "complete_json", fake)

    res = client.post("/v1/actions/plan", json=BODY, headers=AUTH)

    assert res.status_code == 200
    [command] = res.json()["commands"]
    assert (command["kind"], command["date"], command["time"]) == (
        "ADD_EVENT",
        "2026-12-24",
        "15:00",
    )
    assert res.json()["truncated"] is False
    assert command["newDate"] is None and command["all"] is False
    assert (seen["model"], seen["output"], seen["timeout"]) == ("claude-haiku-5-5", PlanDraft, 5.0)


def test_model_failure_is_an_error_not_an_empty_list(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(settings: Settings, **kwargs: Any) -> PlanDraft:
        raise ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)

    monkeypatch.setattr(llm, "complete_json", down)
    res = client.post("/v1/actions/plan", json=BODY, headers=AUTH)
    assert (res.status_code, res.json()["code"]) == (504, "UPSTREAM_TIMEOUT")

    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: None)
    res = client.post("/v1/actions/plan", json=BODY, headers=AUTH)
    assert (res.status_code, res.json()["code"]) == (502, "UPSTREAM_INVALID_RESPONSE")


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/actions/plan", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [{"message": ""}, {"now": "2026-12-23T10:00:00"}, {"now": None}, {"language": "fr"}],
    ids=["empty", "no-timezone", "no-now", "language"],
)
def test_rejects_invalid_input(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/actions/plan", json=BODY | patch, headers=AUTH)

    assert (res.status_code, res.json()["code"]) == (422, "INVALID_INPUT")
