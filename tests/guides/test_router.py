import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.chat.router import get_retriever
from app.config import Settings, get_settings
from app.guides.service import GuidePlan
from app.knowledge.schemas import KnowledgeHit
from app.main import app

AUTH = {"Authorization": "Bearer token", "X-Request-Id": "req-1"}
BODY = {"question": "첫 이사 준비", "environment": "원룸", "style": "practical"}
HIT = KnowledgeHit(
    id="housing-move.md#0",
    title="이사 준비",
    category="주거",
    content="전입신고는 14일 안에 한다.",
    source_name="정부24",
    source_url="https://example.com/move",
    checked_at=date(2026, 12, 1),
    score=0.7,
)


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    app.dependency_overrides[get_retriever] = lambda: lambda query: [HIT]
    yield TestClient(app)
    app.dependency_overrides.clear()


def events(text: str) -> list[tuple[str, Any]]:
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def test_streams_delta_then_structured_done_in_camel_case(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_stream(settings: Settings, **kwargs: Any) -> Iterator[str]:
        seen["stream"] = kwargs
        yield "전입신고를 하세요."

    def fake_json(settings: Settings, **kwargs: Any) -> GuidePlan:
        seen["json"] = kwargs
        return GuidePlan.model_validate(
            {
                "supplies": ["신분증"],
                "steps": ["전입신고"],
                "checklist": ["14일 안에 신고"],
                "tasks": [{"title": "전입신고", "dueHint": "이사 후 14일 안"}],
            }
        )

    monkeypatch.setattr(llm, "stream", fake_stream)
    monkeypatch.setattr(llm, "complete_json", fake_json)

    res = client.post("/v1/guides", json=BODY, headers=AUTH)

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert events(res.text) == [
        ("delta", {"text": "전입신고를 하세요."}),
        (
            "done",
            {
                "supplies": ["신분증"],
                "steps": ["전입신고"],
                "checklist": ["14일 안에 신고"],
                "sources": [
                    {
                        "origin": "common",
                        "id": HIT.id,
                        "title": "이사 준비",
                        "category": "주거",
                        "sourceName": "정부24",
                        "sourceUrl": "https://example.com/move",
                    }
                ],
                "taskCandidates": [{"title": "전입신고", "dueHint": "이사 후 14일 안"}],
            },
        ),
    ]
    assert seen["stream"]["model"] == "claude-sonnet-5-5"
    assert (seen["json"]["model"], seen["json"]["output"]) == ("claude-haiku-5-5", GuidePlan)


def test_blocked_text_is_error_event(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "stream", lambda settings, **kw: iter(["좋아요. ", "한심하네"]))

    res = client.post("/v1/guides", json=BODY, headers=AUTH)

    name, problem = events(res.text)[-1]
    assert (name, problem["code"], problem["requestId"]) == ("error", "CONTENT_BLOCKED", "req-1")


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/guides", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [{"style": "angry"}, {"question": ""}, {"environment": "x" * 501}],
    ids=["unknown-style", "empty-question", "long-environment"],
)
def test_rejects_invalid_input_as_problem_json(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/guides", json=BODY | patch, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
