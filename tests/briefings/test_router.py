from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.briefings.service import BriefingDraft
from app.config import Settings, get_settings
from app.main import app

AUTH = {"Authorization": "Bearer token"}
BODY = {"date": "2026-12-08", "style": "gentle", "weather": {"condition": "rain"}}
OUT = BriefingDraft(summary="비가 와요. 우산 챙겨요.", suggestions=[])


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_briefing_with_light_model_and_structured_output(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> BriefingDraft:
        seen.update(kwargs)
        return OUT

    monkeypatch.setattr(llm, "complete_json", fake)

    res = client.post("/v1/briefings", json=BODY, headers=AUTH)

    assert res.status_code == 200
    body = res.json()
    assert body["summary"] == "비가 와요. 우산 챙겨요."
    assert body["items"][0] == {
        "id": "umbrella",
        "kind": "supplies",
        "title": "우산",
        "reason": "비 예보",
        "priority": 2,
        "source": "rule",
    }
    assert seen["model"] == "claude-haiku-5-5"
    assert seen["output"] is BriefingDraft


def test_blocked_content_is_problem_json(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = BriefingDraft(summary="한심하다", suggestions=[])
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: blocked)

    res = client.post("/v1/briefings", json=BODY, headers=AUTH)

    assert res.status_code == 422
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "CONTENT_BLOCKED"


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/briefings", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [
        {"style": "angry"},
        {"events": [{"title": "회의", "start": "2026-12-08T10:00:00"}]},
        {
            "events": [
                {
                    "title": "회의",
                    "start": "2026-12-08T10:00:00+09:00",
                    "end": "2026-12-08T09:00:00+09:00",
                }
            ]
        },
        {"weather": {"condition": "rain", "precipitationChance": 120}},
    ],
    ids=["unknown-style", "naive-datetime", "end-before-start", "chance-out-of-range"],
)
def test_rejects_invalid_input(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/briefings", json=BODY | patch, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
