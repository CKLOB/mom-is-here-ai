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


def test_returns_missing_items_in_camel_case(client: TestClient) -> None:
    body = {
        "recipes": [
            {"name": "카레", "ingredients": [{"name": "양파", "quantity": 300, "unit": "g"}]},
        ],
        "pantry": [{"name": "양파", "quantity": 2, "unit": "개"}],
    }

    res = client.post("/v1/shopping-lists", json=body, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {
        "items": [
            {
                "name": "양파",
                "quantity": 300.0,
                "unit": "g",
                "recipes": ["카레"],
                "unitConflict": True,
            }
        ]
    }


def test_requires_service_token(client: TestClient) -> None:
    res = client.post("/v1/shopping-lists", json={"recipes": []})

    assert res.status_code == 401


def test_rejects_non_positive_quantity(client: TestClient) -> None:
    body = {"recipes": [{"name": "r", "ingredients": [{"name": "양파", "quantity": 0}]}]}

    res = client.post("/v1/shopping-lists", json=body, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
