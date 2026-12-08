from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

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


def test_output_schema_requests_structured_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _use(monkeypatch, SimpleNamespace(content=[]))
    schema = {"type": "object", "properties": {}, "additionalProperties": False}

    llm.complete(SETTINGS, model="m", system="s", prompt="p", output_schema=schema)

    assert fake.kwargs["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": schema},
    }
