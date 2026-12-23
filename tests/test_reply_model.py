"""REPLY_MODEL (#140): 스트리밍 답변의 OpenGateway 호출과 지금 모델로 넘어가기."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app import ai_hub, llm
from app.config import Settings
from app.errors import ProblemError

SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("t"),
    llm_provider="ai_hub",
    ai_hub_api_key=SecretStr("hub-key"),
    main_model="flash-next",
    reply_model="openai/gpt-6-luna",
    opengateway_api_key=SecretStr("gateway-key"),
)
OFF = SETTINGS.model_copy(update={"reply_model": ""})
QUESTION = [{"role": "user", "content": "가슴이 아파"}]
KINDS = pytest.mark.parametrize("kind", ["stream", "astream"])


class Body(httpx.SyncByteStream, httpx.AsyncByteStream):
    """실제 응답처럼 읽기 전에는 본문이 없는 스트림. 숫자는 그만큼(초) 쉰다."""

    def __init__(self, *parts: str | float) -> None:
        self.parts = parts

    def __iter__(self) -> Iterator[bytes]:
        for part in self.parts:
            if isinstance(part, str):
                yield part.encode()
            else:
                time.sleep(part)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            if isinstance(part, str):
                yield part.encode()
            else:
                await asyncio.sleep(part)


def _delta(text: str) -> str:
    # OpenGateway는 "data:" 뒤에 공백을 넣지 않는다
    return f"data:{json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n"


DONE = "data:[DONE]\n\n"
PINGS: list[str | float] = [0.05, ": ping\n\n"] * 10


def _serve(
    monkeypatch: pytest.MonkeyPatch, gateway: Callable[[], httpx.Response]
) -> tuple[list[httpx.Request], list[httpx.Request]]:
    """OpenGateway는 gateway()로, AI Hub는 "지금 모델"로 답한다. 받은 요청을 따로 모은다."""
    to_gateway: list[httpx.Request] = []
    to_hub: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "apis.opengateway.ai":
            to_gateway.append(request)
            return gateway()
        to_hub.append(request)
        return httpx.Response(200, stream=Body(_delta("지금 "), _delta("모델"), DONE))

    transport = httpx.MockTransport(respond)
    sync, asynchronous = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: sync(transport=transport, **kw))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: asynchronous(transport=transport, **kw))
    return to_gateway, to_hub


def _collect(
    kind: str, out: list[str], settings: Settings = SETTINGS, messages: Any = QUESTION
) -> list[str]:
    kwargs: Any = {"model": settings.main_model, "system": "규칙", "messages": messages}
    if kind == "stream":
        out.extend(llm.stream(settings, **kwargs))
        return out

    async def collect() -> None:
        async for chunk in llm.astream(settings, **kwargs):
            out.append(chunk)

    asyncio.run(collect())
    return out


def _luna() -> httpx.Response:
    return httpx.Response(200, stream=Body(_delta("119에 "), _delta("전화해"), DONE))


@KINDS
def test_reply_model_answers_through_opengateway_without_reasoning(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    to_gateway, to_hub = _serve(monkeypatch, _luna)

    # AI Hub 동시 요청이 꽉 차 있어도 OpenGateway 답은 기다리지 않는다
    with ai_hub._slot(SETTINGS):
        assert _collect(kind, []) == ["119에 ", "전화해"]

    assert not to_hub
    assert to_gateway[0].headers["authorization"] == "Bearer gateway-key"
    body = json.loads(to_gateway[0].content)
    assert body == {
        "model": "openai/gpt-6-luna",
        "messages": [{"role": "system", "content": "규칙"}, *QUESTION],
        "max_completion_tokens": 2048 if kind == "stream" else 1024,
        "reasoning_effort": "none",
        "stream": True,
    }


@KINDS
def test_turned_off_or_image_uses_current_model(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    to_gateway, to_hub = _serve(monkeypatch, _luna)
    image = [{"role": "user", "content": [{"type": "text", "text": "이거 뭐야"}]}]

    assert _collect(kind, [], OFF) == ["지금 ", "모델"]
    assert _collect(kind, [], messages=image) == ["지금 ", "모델"]

    assert not to_gateway
    assert "reasoning_effort" not in json.loads(to_hub[0].content)


def _refused() -> httpx.Response:
    raise httpx.ConnectError("refused")


@KINDS
@pytest.mark.parametrize(
    ("gateway", "logged"),
    [
        (lambda: httpx.Response(402, stream=Body("가슴이 아파")), "status=402"),
        (lambda: httpx.Response(429, stream=Body("가슴이 아파")), "status=429"),
        (lambda: httpx.Response(401, stream=Body("gateway-key")), "status=401"),
        (lambda: httpx.Response(500, stream=Body("")), "status=500"),
        (_refused, "UPSTREAM_UNAVAILABLE"),
        (lambda: httpx.Response(200, stream=Body(DONE)), "UPSTREAM_UNAVAILABLE"),
        (lambda: httpx.Response(200, stream=Body(_delta(" "), DONE)), "UPSTREAM_UNAVAILABLE"),
        (lambda: httpx.Response(200, stream=Body('data:{"error":{}}\n\n')), "INVALID_RESPONSE"),
        # 연결은 살아 있어도 답이 없으면 늦은 것이다
        (
            lambda: httpx.Response(200, stream=Body(_delta(""), *PINGS, DONE)),
            "TimeoutError",
        ),
    ],
    ids=["402", "429", "401", "500", "connect", "empty", "blank", "error-event", "slow"],
)
def test_failure_before_first_chunk_falls_back_once(
    monkeypatch: pytest.MonkeyPatch, kind: str, gateway: Callable[[], httpx.Response], logged: str
) -> None:
    monkeypatch.setattr(llm, "_REPLY_FIRST_CHUNK_SECONDS", 0.2)
    logs: list[str] = []
    monkeypatch.setattr(ai_hub.logger, "warning", lambda msg, *args: logs.append(msg % args))
    to_gateway, to_hub = _serve(monkeypatch, gateway)

    assert _collect(kind, []) == ["지금 ", "모델"]

    assert (len(to_gateway), len(to_hub)) == (1, 1)
    assert "from=openai/gpt-6-luna to=flash-next" in logs[-1]
    assert logged in logs[-1]
    assert not any(secret in line for line in logs for secret in ("가슴", "gateway-key"))


@KINDS
def test_failure_after_first_chunk_does_not_switch_models(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # 첫 조각 뒤에는 첫 조각 상한이 아니라 지금의 오류 처리를 따른다
    monkeypatch.setattr(llm, "_REPLY_FIRST_CHUNK_SECONDS", 0.2)
    _, to_hub = _serve(
        monkeypatch,
        lambda: httpx.Response(200, stream=Body(_delta("119에 "), 0.3, _delta("전화"))),
    )
    said: list[str] = []

    with pytest.raises(ProblemError) as error:
        _collect(kind, said)

    assert said == ["119에 ", "전화"]
    assert error.value.code == "UPSTREAM_UNAVAILABLE"
    assert not to_hub


@pytest.mark.parametrize("key", [None, ""])
def test_reply_model_without_key_is_a_clear_startup_error(
    monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "service-secret")
    monkeypatch.setenv("REPLY_MODEL", "openai/gpt-6-luna")
    monkeypatch.delenv("OPENGATEWAY_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("OPENGATEWAY_API_KEY", key)

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)

    assert "OPENGATEWAY_API_KEY" in str(error.value)
    assert "service-secret" not in str(error.value)
