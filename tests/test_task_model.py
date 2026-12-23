"""TASK_MODEL·CLONE_MODEL (#168): 구조화 출력과 짧은 문구의 OpenGateway 호출과 대체."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from app import ai_hub, llm
from app.actions.service import PlanDraft
from app.briefings.service import BriefingDraft
from app.calls.service import CallSummary
from app.chat.service import AskTaskList, ProfileAskTaskList, ProfileTaskList, TaskList
from app.clone.router import interview_next, profile_draft
from app.clone.schemas import (
    InterviewNextRequest,
    InterviewNextResponse,
    InterviewTurn,
    ProfileDraft,
    ProfileDraftRequest,
)
from app.config import Settings
from app.errors import ProblemError
from app.fridge.schemas import FridgeDraft, RecipeDraft
from app.guides.service import GuidePlan
from app.knowledge.answers import AnswerDraft
from app.nags.router import create_nag
from app.nags.schemas import NagRequest
from app.tips.moderation import ModerationJudgement
from app.tips.service import TipJudgement

SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("t"),
    llm_provider="ai_hub",
    ai_hub_api_key=SecretStr("hub-key"),
    main_model="flash-next",
    light_model="flash-next",
    task_model="openai/gpt-6-luna",
    opengateway_api_key=SecretStr("gateway-key"),
)
OFF = SETTINGS.model_copy(update={"task_model": ""})
NO_HUB = SETTINGS.model_copy(update={"ai_hub_api_key": None})
OUTPUTS: list[type[BaseModel]] = [
    AnswerDraft,
    AskTaskList,
    BriefingDraft,
    CallSummary,
    FridgeDraft,
    GuidePlan,
    InterviewNextResponse,
    ModerationJudgement,
    PlanDraft,
    ProfileAskTaskList,
    ProfileDraft,
    ProfileTaskList,
    RecipeDraft,
    TaskList,
    TipJudgement,
]


class Answer(BaseModel):
    text: str
    note: str | None = None


def _content(content: str | None, **message: Any) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content, **message}}]})


def _luna() -> httpx.Response:
    return _content('{"text": "루나", "note": null}')


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    gateway: Callable[[], httpx.Response] = _luna,
    hub: str = '{"text": "지금 모델"}',
) -> tuple[list[httpx.Request], list[httpx.Request]]:
    """OpenGateway는 gateway()로, AI Hub는 hub로 답한다. 받은 요청을 따로 모은다."""
    to_gateway: list[httpx.Request] = []
    to_hub: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "apis.opengateway.ai":
            to_gateway.append(request)
            return gateway()
        to_hub.append(request)
        return _content(hub)

    client = httpx.Client
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=transport, **kw))
    return to_gateway, to_hub


def _json(settings: Settings, **kwargs: Any) -> Answer | None:
    return llm.complete_json(
        settings, model="flash-next", system="규칙", prompt="가슴이 아파", output=Answer, **kwargs
    )


def test_task_model_answers_with_enforced_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    to_gateway, to_hub = _serve(monkeypatch)

    # AI Hub 동시 요청이 꽉 차 있어도 기다리지 않는다
    with ai_hub._slot(SETTINGS):
        assert _json(SETTINGS) == Answer(text="루나")

    assert not to_hub
    assert to_gateway[0].headers["authorization"] == "Bearer gateway-key"
    # 넘어갈 곳이 있으면 절반만 기다린다
    assert to_gateway[0].extensions["timeout"]["read"] == 5
    body = json.loads(to_gateway[0].content)
    schema = body.pop("response_format")["json_schema"]
    assert body == {
        "model": "openai/gpt-6-luna",
        "messages": [
            {"role": "system", "content": "규칙"},
            {"role": "user", "content": "가슴이 아파"},
        ],
        "max_completion_tokens": 2048,
        "reasoning_effort": "none",
    }
    assert (schema["name"], schema["strict"]) == ("Answer", True)
    assert schema["schema"]["required"] == ["text", "note"]


def test_text_task_uses_task_model(monkeypatch: pytest.MonkeyPatch) -> None:
    to_gateway, to_hub = _serve(monkeypatch, lambda: _content("빨래 널자"))

    assert llm.complete(SETTINGS, model="flash-next", system="s", prompt="p") == "빨래 널자"

    assert not to_hub
    assert "response_format" not in json.loads(to_gateway[0].content)


def test_turned_off_sends_the_same_request_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    to_gateway, to_hub = _serve(monkeypatch)

    assert _json(OFF) == Answer(text="지금 모델")
    assert llm.complete(OFF, model="flash-next", system="s", prompt="p")

    assert not to_gateway
    body = json.loads(to_hub[0].content)
    assert set(body) == {"model", "messages", "max_tokens"}
    assert body["messages"][0]["content"] == (
        "규칙\nReturn only one JSON object matching this schema. No markdown or explanation:\n"
        + json.dumps(Answer.model_json_schema(), ensure_ascii=False)
    )


def _refused() -> httpx.Response:
    raise httpx.ConnectError("refused")


FAILURES = pytest.mark.parametrize(
    ("gateway", "logged"),
    [
        (lambda: httpx.Response(402, text="가슴이 아파"), "status=402"),
        (lambda: httpx.Response(429, text="budget_exceeded quota"), "status=429"),
        (lambda: httpx.Response(400, text="gateway-key"), "status=400"),
        (lambda: httpx.Response(500), "status=500"),
        (_refused, "UPSTREAM_UNAVAILABLE"),
        (lambda: httpx.Response(200, text="<html>"), "UPSTREAM_INVALID_RESPONSE"),
        (lambda: _content('{"text": 1}'), "INVALID_OUTPUT"),
        (lambda: _content('{"text": "가슴'), "INVALID_OUTPUT"),
        (lambda: _content(None, refusal="가슴"), "INVALID_OUTPUT"),
    ],
    ids=["402", "429", "400", "500", "connect", "html", "schema", "cut", "refusal"],
)


@FAILURES
def test_failure_falls_back_to_current_model_once(
    monkeypatch: pytest.MonkeyPatch, gateway: Callable[[], httpx.Response], logged: str
) -> None:
    logs: list[str] = []
    for level in ("info", "warning"):
        monkeypatch.setattr(ai_hub.logger, level, lambda msg, *args: logs.append(msg % args))
    to_gateway, to_hub = _serve(monkeypatch, gateway)

    assert _json(SETTINGS) == Answer(text="지금 모델")

    assert (len(to_gateway), len(to_hub)) == (1, 1)
    [line] = [line for line in logs if "fallback" in line]
    assert line.startswith("task Answer fallback from=openai/gpt-6-luna to=flash-next")
    assert logged in line
    assert not any(secret in line for line in logs for secret in ("가슴", "gateway-key"))


def test_empty_text_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, lambda: _content(" "), hub="지금 모델")

    assert llm.complete(SETTINGS, model="flash-next", system="s", prompt="p") == "지금 모델"


def test_works_without_ai_hub_key(monkeypatch: pytest.MonkeyPatch) -> None:
    to_gateway, _ = _serve(monkeypatch)

    assert _json(NO_HUB) == Answer(text="루나")
    assert to_gateway[0].extensions["timeout"]["read"] == 10


@pytest.mark.parametrize("provider", ["ai_hub", "anthropic"])
def test_failure_without_current_key_is_the_gateway_error(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm._client.cache_clear()
    settings = NO_HUB.model_copy(update={"llm_provider": provider})
    _, to_hub = _serve(monkeypatch, lambda: httpx.Response(500))

    with pytest.raises(ProblemError) as error:
        _json(settings)
    with pytest.raises(ProblemError):
        llm.complete(settings, model="m", system="s", prompt="p")

    assert (error.value.code, error.value.retryable) == ("UPSTREAM_UNAVAILABLE", True)
    assert not to_hub


def test_unusable_answer_without_current_key_keeps_the_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda: _content(""))

    assert _json(NO_HUB) is None
    assert llm.complete(NO_HUB, model="m", system="s", prompt="p") == ""


def test_photo_stays_on_current_model_until_its_own_model_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    to_gateway, to_hub = _serve(monkeypatch)
    image: llm.Image = ("image/png", b"PNG")

    assert _json(SETTINGS, image=image) == Answer(text="지금 모델")
    assert not to_gateway

    assert _json(SETTINGS, image=image, gateway_model="x/vision") == Answer(text="루나")
    assert len(to_hub) == 1
    body = json.loads(to_gateway[0].content)
    assert body["model"] == "x/vision"
    assert body["messages"][1]["content"][0]["type"] == "image_url"


def test_clone_interview_has_its_own_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = InterviewTurn(question="살림 비결은요?", answer="수건은 바로 널어")
    replies = iter(
        ['{"finished": true, "question": null, "topic": null}']
        + ['{"lifestyleTips": [], "advice": [], "expressionTraits": []}']
    )
    to_gateway, to_hub = _serve(
        monkeypatch, lambda: _content(next(replies)), hub='{"finished": true}'
    )

    # TASK_MODEL만 켜면 부모의 말은 지금 모델로만 간다
    assert interview_next(InterviewNextRequest(turns=[turn]), SETTINGS).finished
    assert (len(to_gateway), len(to_hub)) == (0, 1)

    on = SETTINGS.model_copy(update={"task_model": "", "clone_model": "x/clone"})
    assert interview_next(InterviewNextRequest(turns=[turn]), on).finished
    profile_draft(ProfileDraftRequest(turns=[turn]), on)
    assert [json.loads(r.content)["model"] for r in to_gateway] == ["x/clone"] * 2
    assert len(to_hub) == 1


def test_gateway_answer_still_passes_the_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    to_gateway, _ = _serve(monkeypatch, lambda: _content("빨래 laundry 널자"))
    body = NagRequest.model_validate(
        {"situation": {"task": "빨래"}, "style": "gentle", "intensity": 1}
    )

    with pytest.raises(ProblemError) as error:
        create_nag(body, SETTINGS)

    assert error.value.code == "CONTENT_BLOCKED"
    assert len(to_gateway) == 2


@pytest.mark.parametrize("output", OUTPUTS, ids=lambda o: o.__name__)
def test_every_output_schema_is_valid_for_strict_mode(output: type[BaseModel]) -> None:
    """strict가 거절하는 모양: 빠진 required, 열린 객체, 설명이 붙은 $ref, 지원하지 않는 키워드."""

    def check(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                check(item)
        if not isinstance(node, dict):
            return
        assert not {"default", "oneOf", "allOf", "minLength", "maxLength"} & set(node)
        if "$ref" in node:
            assert set(node) == {"$ref"}
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
        for key, value in node.items():
            for child in value.values() if key in ("properties", "$defs") else [value]:
                check(child)

    check(ai_hub._strict_format(output)["json_schema"]["schema"])


@pytest.mark.parametrize("name", ["TASK_MODEL", "CLONE_MODEL", "VISION_MODEL"])
def test_model_without_key_is_a_clear_startup_error(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "service-secret")
    monkeypatch.setenv(name, "openai/gpt-6-luna")
    monkeypatch.delenv("OPENGATEWAY_API_KEY", raising=False)

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)

    assert name in str(error.value) and "OPENGATEWAY_API_KEY" in str(error.value)
    assert "service-secret" not in str(error.value)
