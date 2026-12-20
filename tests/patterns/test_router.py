from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app

AUTH = {"Authorization": "Bearer token"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_pattern_per_task_in_camel_case(client: TestClient) -> None:
    body = {
        "tasks": [
            {"taskType": "세탁", "completedOn": ["2026-01-08", "2026-01-01", "2026-01-15"]},
            {"taskType": "분리수거", "userIntervalDays": 3},
        ]
    }

    res = client.post("/v1/patterns", json=body, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {
        "patterns": [
            {
                "taskType": "세탁",
                "intervalDays": 7,
                "nextDueOn": "2026-01-22",
                "kind": "estimated",
                "basis": "history",
                "confidence": 0.4,
                "sampleSize": 2,
            },
            {
                "taskType": "분리수거",
                "intervalDays": 3,
                "nextDueOn": None,
                "kind": "observed",
                "basis": "user_set",
                "confidence": 1.0,
                "sampleSize": 0,
            },
        ]
    }


def test_requires_service_token(client: TestClient) -> None:
    res = client.post("/v1/patterns", json={"tasks": []})

    assert res.status_code == 401


def test_rejects_non_positive_user_interval(client: TestClient) -> None:
    body = {"tasks": [{"taskType": "세탁", "userIntervalDays": 0}]}

    res = client.post("/v1/patterns", json=body, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
