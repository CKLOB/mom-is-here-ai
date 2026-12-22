"""AI Hub HTTP 연결 재사용: 클라이언트 수명, 끊긴 연결 재시도, 스트림 뒤 연결 반납."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import ai_hub
from app.config import Settings, get_settings
from app.errors import ProblemError
from app.knowledge.embedding import ai_hub_embedder
from app.main import app

SETTINGS = Settings(
    service_token=SecretStr("service"), ai_hub_api_key=SecretStr("test"), embedding_dimensions=1
)
SSE = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


def _complete() -> str:
    return ai_hub.complete(SETTINGS, model="m", system="s", prompt="p", max_tokens=5)


async def _astream() -> list[str]:
    chunks = ai_hub.astream(SETTINGS, model="m", system="s", messages=[], max_tokens=5)
    return [chunk async for chunk in chunks]


def test_app_lifespan_shares_clients_and_closes_them() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), _env_file=None
    )
    try:
        with TestClient(app):
            with ai_hub.http_client() as first, ai_hub.http_client() as second:
                assert first is second
            assert not first.is_closed
            shared_async = ai_hub._shared_async
            assert shared_async is not None
    finally:
        app.dependency_overrides.clear()
    assert first.is_closed
    assert shared_async.is_closed
    # 앱 밖(스크립트·평가)에서는 호출마다 열고 닫는다
    with ai_hub.http_client() as alone:
        assert alone is not first
    assert alone.is_closed


def test_completion_and_embedding_use_the_shared_client_with_their_own_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts = []

    def respond(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    with ai_hub.ReusingClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(ai_hub, "_shared", client)
        _complete()
        ai_hub_embedder(SETTINGS)(["q"], "query")
        ai_hub.complete_json(
            SETTINGS,
            model="m",
            system="s",
            prompt="p",
            output=Settings,
            max_tokens=5,
            timeout=7,
            image=None,
        )
    assert timeouts == [20, 20, 7]


def _dropping(
    drops: int, *, fresh: bool, error: Callable[[str], Exception]
) -> tuple[list[int], Callable[[httpx.Request], httpx.Response]]:
    """처음 drops번은 error로 끊는다. fresh면 httpcore처럼 새 연결 이벤트를 먼저 낸다."""
    calls: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if fresh:
            request.extensions["trace"]("connection.connect_tcp.started", {})
        if len(calls) <= drops:
            raise error("dropped")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    return calls, respond


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError])
def test_dropped_reused_connection_is_retried_once(
    monkeypatch: pytest.MonkeyPatch, error: Callable[[str], Exception]
) -> None:
    calls, respond = _dropping(1, fresh=False, error=error)
    with ai_hub.ReusingClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(ai_hub, "_shared", client)
        assert _complete() == "hi"
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("drops", "fresh", "error", "code", "expected_calls"),
    [
        (9, False, httpx.RemoteProtocolError, "UPSTREAM_UNAVAILABLE", 2),
        # 새 연결의 실패와 타임아웃은 재시도하지 않고 예전처럼 바로 알린다
        (9, True, httpx.RemoteProtocolError, "UPSTREAM_UNAVAILABLE", 1),
        (9, False, httpx.ReadTimeout, "UPSTREAM_TIMEOUT", 1),
    ],
)
def test_other_failures_keep_their_error_codes(
    monkeypatch: pytest.MonkeyPatch,
    drops: int,
    fresh: bool,
    error: Callable[[str], Exception],
    code: str,
    expected_calls: int,
) -> None:
    calls, respond = _dropping(drops, fresh=fresh, error=error)
    with ai_hub.ReusingClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(ai_hub, "_shared", client)
        with pytest.raises(ProblemError) as e:
            _complete()
    assert e.value.code == code
    assert len(calls) == expected_calls


def _run_astream(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], Any]
) -> list[str]:
    async def run() -> list[str]:
        transport = httpx.MockTransport(respond)
        async with ai_hub.ReusingAsyncClient(transport=transport) as client:
            monkeypatch.setattr(ai_hub, "_shared_async", client)
            return await _astream()

    return asyncio.run(run())


def test_async_stream_retries_dropped_reused_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.RemoteProtocolError("dropped")
        return httpx.Response(200, content=SSE)

    assert _run_astream(monkeypatch, respond) == ["hi"]
    assert calls == 2


class _Body(httpx.AsyncByteStream):
    """[DONE] 뒤에 tail_seconds 만에 본문이 끝난다."""

    def __init__(self, tail_seconds: float) -> None:
        self.tail_seconds = tail_seconds
        self.ended = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield SSE
        await asyncio.sleep(self.tail_seconds)
        self.ended = True


def test_async_stream_reads_to_the_end_so_the_connection_returns_to_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _Body(0)
    assert _run_astream(monkeypatch, lambda r: httpx.Response(200, stream=body)) == ["hi"]
    assert body.ended


def test_async_stream_does_not_wait_for_a_server_that_never_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _Body(30)
    started = time.monotonic()
    assert _run_astream(monkeypatch, lambda r: httpx.Response(200, stream=body)) == ["hi"]
    assert time.monotonic() - started < 5
    slot = ai_hub._concurrency_slot(SETTINGS.ai_hub_max_concurrency)
    assert slot.acquire(blocking=False)
    slot.release()
