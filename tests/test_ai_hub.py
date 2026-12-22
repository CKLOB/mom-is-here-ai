import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app import ai_hub
from app.config import Settings
from app.errors import ProblemError
from app.knowledge.embedding import ai_hub_embedder

SETTINGS = Settings(service_token=SecretStr("service"), ai_hub_api_key=SecretStr("test"))


class Answer(BaseModel):
    text: str


def _client(monkeypatch: pytest.MonkeyPatch, handler: httpx.MockTransport) -> None:
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real(transport=handler, **kwargs))


def test_completion_and_strict_json(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"text":"안녕"}'}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    assert ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert ai_hub.complete_json(
        SETTINGS,
        model="flash-next",
        system="s",
        prompt="p",
        output=Answer,
        max_tokens=50,
        timeout=5,
        image=("image/png", b"PNG"),
    ) == Answer(text="안녕")
    assert "response_format" not in bodies[1]
    assert bodies[1]["messages"][1]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_malformed_json_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _client(
        monkeypatch,
        httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"choices": [{"message": {"content": "```json\n{}\n```"}}]}
            )
        ),
    )
    assert (
        ai_hub.complete_json(
            SETTINGS,
            model="flash-next",
            system="s",
            prompt="p",
            output=Answer,
            max_tokens=50,
            timeout=5,
            image=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "body, retryable", [("daily quota exhausted", False), ("one concurrent request", True)]
)
def test_429_distinguishes_quota(
    monkeypatch: pytest.MonkeyPatch, body: str, retryable: bool
) -> None:
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(429, text=body)))
    with pytest.raises(ProblemError) as error:
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert error.value.retryable is retryable


def test_sync_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    content = 'data: {"choices":[{"delta":{"content":"안녕"}}]}\n\ndata: [DONE]\n\n'
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(200, text=content)))
    assert list(
        ai_hub.stream(SETTINGS, model="flash-next", system="s", messages=[], max_tokens=50)
    ) == ["안녕"]


def test_async_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    content = 'data: {"choices":[{"delta":{"content":"안녕"}}]}\n\ndata: [DONE]\n\n'
    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=content)),
            **kwargs,
        ),
    )

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in ai_hub.astream(
                SETTINGS, model="flash-next", system="s", messages=[], max_tokens=50
            )
        ]

    assert asyncio.run(collect()) == ["안녕"]


def test_embedding_dimensions_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    _client(
        monkeypatch,
        httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})
        ),
    )
    with pytest.raises(ProblemError) as error:
        ai_hub_embedder(SETTINGS)(["synthetic"], "query")
    assert error.value.code == "UPSTREAM_INVALID_RESPONSE"


def test_transient_429_retries_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="one concurrent request")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert (
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
        == "hello"
    )
    assert calls == 2


def test_quota_429_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="daily quota exhausted")

    _client(monkeypatch, httpx.MockTransport(respond))
    with pytest.raises(ProblemError) as error:
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert error.value.code == "UPSTREAM_QUOTA_EXHAUSTED"
    assert calls == 1


def test_concurrent_completions_use_one_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    maximum = 0
    guard = threading.Lock()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: ai_hub.complete(
                    SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50
                ),
                range(2),
            )
        )
    assert results == ["hello", "hello"]
    assert maximum == 1


def test_concurrency_limit_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """AI_HUB_MAX_CONCURRENCY를 올리면 그만큼 동시에 들어간다."""
    active = 0
    maximum = 0
    guard = threading.Lock()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    settings = Settings(
        service_token=SecretStr("service"),
        ai_hub_api_key=SecretStr("test"),
        ai_hub_max_concurrency=2,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: ai_hub.complete(
                    settings, model="flash-next", system="s", prompt="p", max_tokens=50
                ),
                range(2),
            )
        )
    assert results == ["hello", "hello"]
    assert maximum == 2
