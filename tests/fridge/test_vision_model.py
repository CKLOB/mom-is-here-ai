"""VISION_MODEL (#169): 냉장고 사진만 OpenGateway의 모델로 보내고 실패하면 지금 모델로 넘어간다."""

import base64
import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app
from tests.fridge.images import _chunk, tiny_png

PNG = tiny_png()
# 위치가 적힌 사진
PHOTO = PNG[:33] + _chunk(b"tEXt", b"GPS 35.1595N") + PNG[33:]
OFF = Settings(
    _env_file=None,
    service_token=SecretStr("token"),
    llm_provider="ai_hub",
    ai_hub_api_key=SecretStr("hub-key"),
    main_model="flash-next",
    task_model="x/task",
    opengateway_api_key=SecretStr("gateway-key"),
)
ON = OFF.model_copy(update={"vision_model": "x/vision"})


def _answer(name: str, **extra: Any) -> httpx.Response:
    item = {"name": name, "quantity": None, "unit": None, **extra}
    content = json.dumps({"ingredients": [item]})
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """(설정, 사진, OpenGateway의 답)으로 /v1/fridge를 부르고 응답과 두 곳이 받은 요청을 준다."""
    client = httpx.Client

    def call(
        settings: Settings,
        photo: bytes = PHOTO,
        gateway: Callable[[], httpx.Response] = lambda: _answer("두부", uncertain=True),
    ) -> tuple[Any, list[Any], list[Any]]:
        to_gateway: list[Any] = []
        to_hub: list[Any] = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if request.url.host == "apis.opengateway.ai":
                to_gateway.append(body)
                return gateway()
            to_hub.append(body)
            return _answer("달걀", uncertain=False)

        transport = httpx.MockTransport(respond)
        monkeypatch.setattr("app.ai_hub.httpx.Client", lambda **kw: client(transport=transport))
        app.dependency_overrides[get_settings] = lambda: settings
        res = TestClient(app).post(
            "/v1/fridge",
            files={"image": ("f.png", photo, "image/png")},
            headers={"Authorization": "Bearer token"},
        )
        return res, to_gateway, to_hub

    yield call
    app.dependency_overrides.clear()


def _sent_photo(body: Any) -> bytes:
    url = body["messages"][1]["content"][0]["image_url"]["url"]
    return base64.b64decode(url.removeprefix("data:image/png;base64,"))


def test_photo_goes_to_vision_model_without_metadata(post: Callable[..., Any]) -> None:
    res, to_gateway, to_hub = post(ON)

    assert res.json()["ingredients"] == [
        {"name": "두부", "quantity": None, "unit": None, "uncertain": True}
    ]
    assert not to_hub
    [body] = to_gateway
    assert body["model"] == "x/vision"
    assert _sent_photo(body) == PNG
    # 확실하지 않은 재료 표시를 모델이 빠뜨릴 수 없다
    schema = body["response_format"]["json_schema"]["schema"]
    item = schema["$defs"]["IngredientDraft"]
    assert item["properties"]["uncertain"]["type"] == "boolean"
    assert "uncertain" in item["required"]


def test_turned_off_keeps_photo_and_request_on_current_model(post: Callable[..., Any]) -> None:
    res, to_gateway, to_hub = post(OFF)

    assert res.json()["ingredients"][0]["name"] == "달걀"
    assert not to_gateway  # TASK_MODEL이 켜져 있어도 사진은 따라가지 않는다
    [body] = to_hub
    assert set(body) == {"model", "messages", "max_tokens"}
    assert body["model"] == "flash-next"
    assert _sent_photo(body) == PHOTO


@pytest.mark.parametrize(
    "gateway",
    [
        lambda: httpx.Response(400),
        lambda: httpx.Response(402),
        lambda: _answer("두부"),  # uncertain이 빠진 답은 확실하다고 보지 않고 버린다
        lambda: _answer("두부", uncertain=None),
    ],
    ids=["400", "402", "no-uncertain", "null-uncertain"],
)
def test_failure_falls_back_once_without_metadata(
    post: Callable[..., Any], gateway: Callable[[], httpx.Response]
) -> None:
    res, to_gateway, to_hub = post(ON, gateway=gateway)

    assert res.json()["ingredients"][0]["name"] == "달걀"
    assert (len(to_gateway), len(to_hub)) == (1, 1)
    assert _sent_photo(to_hub[0]) == PNG


def test_photo_that_cannot_be_cleaned_stays_on_current_model(post: Callable[..., Any]) -> None:
    res, to_gateway, to_hub = post(ON, photo=PHOTO[:-6])

    assert res.status_code == 200
    assert not to_gateway
    assert _sent_photo(to_hub[0]) == PHOTO[:-6]
