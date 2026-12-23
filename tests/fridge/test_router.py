from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.config import Settings, get_settings
from app.fridge.schemas import AmountDraft, DishDraft, FridgeDraft, IngredientDraft, RecipeDraft
from app.main import app
from tests.fridge.images import tiny_png

AUTH = {"Authorization": "Bearer token"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_fridge_sends_photo_to_main_model_and_returns_candidates(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> FridgeDraft:
        seen.update(kwargs)
        draft = IngredientDraft(name="달걀", quantity=6, unit="개", uncertain=True)
        return FridgeDraft(ingredients=[draft])

    monkeypatch.setattr(llm, "complete_json", fake)
    png = tiny_png()

    res = client.post("/v1/fridge", files={"image": ("f.png", png, "image/png")}, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {
        "ingredients": [{"name": "달걀", "quantity": 6.0, "unit": "개", "uncertain": True}]
    }
    assert seen["image"] == ("image/png", png)
    assert seen["model"] == "claude-sonnet-5-5"
    assert "한국어 일반 이름" in seen["system"]

    client.post(
        "/v1/fridge",
        files={"image": ("f.png", png, "image/png")},
        data={"language": "en"},
        headers=AUTH,
    )
    assert "영어 일반 이름" in seen["system"]


def test_fridge_rejects_non_image_as_problem_json(client: TestClient) -> None:
    res = client.post("/v1/fridge", files={"image": ("f.txt", b"hello", "image/png")}, headers=AUTH)

    assert res.status_code == 415
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "INVALID_INPUT"


def test_fridge_rejects_oversized_body_before_parsing(client: TestClient) -> None:
    big = tiny_png() + b"\x00" * (6 * 1024 * 1024)

    res = client.post("/v1/fridge", files={"image": ("f.png", big, "image/png")}, headers=AUTH)

    assert res.status_code == 413


def test_fridge_requires_service_token(client: TestClient) -> None:
    res = client.post("/v1/fridge", files={"image": ("f.png", tiny_png(), "image/png")})

    assert res.status_code == 401


def test_recipes_accepts_manual_ingredients_and_returns_camel_case(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dish = DishDraft(
        family_recipe=None,
        name="달걀말이",
        ingredients=[AmountDraft(name="달걀", quantity=3, unit="개")],
        missing_ingredients=[AmountDraft(name="쪽파", quantity=None, unit=None)],
        steps=["달걀을 푼다"],
    )
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: RecipeDraft(dishes=[dish]))

    res = client.post(
        "/v1/recipes",
        json={"ingredients": [{"name": "달걀"}], "familyRecipes": []},
        headers=AUTH,
    )

    assert res.status_code == 200
    assert res.json()["dishes"][0]["missingIngredients"] == [
        {"name": "쪽파", "quantity": None, "unit": None}
    ]
    assert res.json()["dishes"][0]["cookMinutes"] is None
    assert res.json()["dishes"][0]["usedIngredients"] is None
    assert res.json()["notFoodIngredients"] == []


def test_recipes_accepts_time_limit_and_excluded_titles(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dishes = [
        DishDraft(
            family_recipe=None,
            name=name,
            ingredients=[],
            missing_ingredients=[],
            steps=["익힌다"],
            cook_minutes=minutes,
        )
        for name, minutes in [("달걀말이", 8), ("달걀찜", 20), ("달걀국", 10)]
    ]
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: RecipeDraft(dishes=dishes))
    body = {"ingredients": [{"name": "달걀"}], "maxCookMinutes": 10, "excludeTitles": ["달걀 국"]}

    res = client.post("/v1/recipes", json=body, headers=AUTH)

    assert [(d["name"], d["cookMinutes"]) for d in res.json()["dishes"]] == [("달걀말이", 10)]

    res = client.post("/v1/recipes", json=body | {"maxCookMinutes": 1}, headers=AUTH)

    assert (res.status_code, res.json()["code"]) == (422, "INVALID_INPUT")
