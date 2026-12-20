import asyncio
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from app import llm
from app.config import Settings
from app.errors import ProblemError

SETTINGS = Settings(service_token=SecretStr("t"), anthropic_api_key=SecretStr("k"))
_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(status: int) -> anthropic.APIStatusError:
    cls = {429: anthropic.RateLimitError, 529: anthropic.InternalServerError}.get(
        status, anthropic.APIStatusError
    )
    return cls("err", response=httpx2.Response(status, request=_REQ), body=None)


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    parse = create


def _use(monkeypatch: pytest.MonkeyPatch, result: Any) -> FakeClient:
    fake = FakeClient(result)
    monkeypatch.setattr(llm, "_client", lambda api_key: fake)
    return fake


def test_returns_joined_text_blocks_and_sends_model_and_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text="빨래 "),
        SimpleNamespace(type="text", text="돌려요"),
    ]
    fake = _use(monkeypatch, SimpleNamespace(content=content))

    text = llm.complete(SETTINGS, model="m", system="sys", prompt="p")

    assert text == "빨래 돌려요"
    assert fake.kwargs["model"] == "m"
    assert fake.kwargs["system"] == "sys"
    assert fake.kwargs["messages"] == [{"role": "user", "content": "p"}]


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (anthropic.APITimeoutError(request=_REQ), 504, "UPSTREAM_TIMEOUT"),
        (anthropic.APIConnectionError(request=_REQ), 503, "UPSTREAM_UNAVAILABLE"),
        (_status_error(429), 503, "UPSTREAM_UNAVAILABLE"),
        (_status_error(529), 503, "UPSTREAM_UNAVAILABLE"),
    ],
    ids=["timeout", "connection", "rate-limit", "overloaded"],
)
def test_maps_upstream_failures_to_retryable_problems(
    monkeypatch: pytest.MonkeyPatch, error: Exception, status: int, code: str
) -> None:
    _use(monkeypatch, error)

    with pytest.raises(ProblemError) as exc:
        llm.complete(SETTINGS, model="m", system="s", prompt="p")

    assert (exc.value.status, exc.value.code, exc.value.retryable) == (status, code, True)


def test_client_errors_are_not_hidden_as_upstream_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    # 잘못된 키·요청은 재시도해도 안 되므로 그대로 올려 500으로 기록한다
    _use(monkeypatch, _status_error(401))

    with pytest.raises(anthropic.APIStatusError):
        llm.complete(SETTINGS, model="m", system="s", prompt="p")


class FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self.chunks = chunks
        self.kwargs: dict[str, Any] = {}
        self.messages = self

    def stream(self, **kwargs: Any) -> "FakeStream":
        self.kwargs = kwargs
        return self

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    @property
    def text_stream(self) -> Any:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def _use_stream(monkeypatch: pytest.MonkeyPatch, chunks: list[Any]) -> FakeStream:
    fake = FakeStream(chunks)
    monkeypatch.setattr(llm, "_client", lambda api_key: fake)
    return fake


def test_stream_yields_text_deltas_and_sends_history(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _use_stream(monkeypatch, ["빨래 ", "돌려요"])
    messages: list[Any] = [{"role": "user", "content": "q"}]

    chunks = list(llm.stream(SETTINGS, model="m", system="sys", messages=messages))

    assert chunks == ["빨래 ", "돌려요"]
    assert (fake.kwargs["model"], fake.kwargs["system"]) == ("m", "sys")
    assert fake.kwargs["messages"] == messages


def _mid_stream_error() -> anthropic.APIStatusError:
    # SSE error 이벤트는 HTTP 200 응답 위에서 일반 APIStatusError로 올라온다
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    return anthropic.APIStatusError("err", response=httpx2.Response(200, request=_REQ), body=body)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (anthropic.APITimeoutError(request=_REQ), "UPSTREAM_TIMEOUT"),
        (anthropic.APIConnectionError(request=_REQ), "UPSTREAM_UNAVAILABLE"),
        (_status_error(529), "UPSTREAM_UNAVAILABLE"),
        (_mid_stream_error(), "UPSTREAM_UNAVAILABLE"),
    ],
    ids=["timeout", "connection", "overloaded", "mid-stream-error-event"],
)
def test_stream_maps_upstream_failures_after_partial_output(
    monkeypatch: pytest.MonkeyPatch, error: Exception, code: str
) -> None:
    _use_stream(monkeypatch, ["앞부분", error])
    chunks = llm.stream(SETTINGS, model="m", system="s", messages=[])

    assert next(chunks) == "앞부분"
    with pytest.raises(ProblemError) as exc:
        next(chunks)

    assert (exc.value.code, exc.value.retryable) == (code, True)


def test_stream_client_errors_are_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_stream(monkeypatch, [_status_error(401)])

    with pytest.raises(anthropic.APIStatusError):
        list(llm.stream(SETTINGS, model="m", system="s", messages=[]))


class Answer(BaseModel):
    text: str


def test_complete_json_requests_schema_and_returns_parsed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _use(monkeypatch, SimpleNamespace(parsed_output=Answer(text="네")))

    out = llm.complete_json(SETTINGS, model="m", system="sys", prompt="p", output=Answer)

    assert out == Answer(text="네")
    assert fake.kwargs["output_format"] is Answer
    assert fake.kwargs["system"] == "sys"
    assert fake.kwargs["messages"] == [{"role": "user", "content": "p"}]


def test_complete_json_maps_upstream_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, anthropic.APITimeoutError(request=_REQ))

    with pytest.raises(ProblemError) as exc:
        llm.complete_json(SETTINGS, model="m", system="s", prompt="p", output=Answer)

    assert exc.value.code == "UPSTREAM_TIMEOUT"


def test_complete_json_returns_none_when_output_does_not_match_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 거절·max_tokens 잘림이면 SDK가 스키마 검증 오류를 던진다
    try:
        Answer.model_validate_json('{"text": "잘')
    except ValidationError as e:
        _use(monkeypatch, e)

    assert llm.complete_json(SETTINGS, model="m", system="s", prompt="p", output=Answer) is None


def test_complete_json_sends_image_block_before_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _use(monkeypatch, SimpleNamespace(parsed_output=Answer(text="네")))

    llm.complete_json(
        SETTINGS, model="m", system="s", prompt="p", output=Answer, image=("image/png", b"\x89PNG")
    )

    image, text = fake.kwargs["messages"][0]["content"]
    assert image == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw=="},
    }
    assert text == {"type": "text", "text": "p"}


class FakeAsyncStream(FakeStream):
    async def __aenter__(self) -> "FakeAsyncStream":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    @property
    def text_stream(self) -> Any:
        async def gen() -> Any:
            for chunk in self.chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        return gen()


def _astream(monkeypatch: pytest.MonkeyPatch, chunks: list[Any]) -> list[str]:
    monkeypatch.setattr(llm, "_async_client", lambda api_key: FakeAsyncStream(chunks))

    async def run() -> list[str]:
        return [c async for c in llm.astream(SETTINGS, model="m", system="s", messages=[])]

    return asyncio.run(run())


def test_astream_yields_text_deltas(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _astream(monkeypatch, ["빨래 ", "돌려요"]) == ["빨래 ", "돌려요"]


def test_astream_maps_mid_stream_error_to_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProblemError) as e:
        _astream(monkeypatch, ["앞", _mid_stream_error()])

    assert e.value.code == "UPSTREAM_UNAVAILABLE"
