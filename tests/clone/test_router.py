from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.clone.schemas import InterviewNextResponse, ProfileDraft, ProfileItem
from app.config import Settings, get_settings
from app.main import app

AUTH = {"Authorization": "Bearer token"}
TURNS = [{"question": "자주 하는 말은요?", "answer": "밥은 꼭 챙겨 먹어라."}]


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_interview_next_returns_question_with_main_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> InterviewNextResponse:
        seen.update(kwargs)
        return InterviewNextResponse(finished=False, question="왜 그 말을 하세요?", topic="advice")

    monkeypatch.setattr(llm, "complete_json", fake)

    res = client.post("/v1/clone/interview/next", json={"turns": TURNS}, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {"finished": False, "question": "왜 그 말을 하세요?", "topic": "advice"}
    assert seen["model"] == "claude-sonnet-5-5"
    assert seen["output"] is InterviewNextResponse


def test_profile_draft_returns_camel_case_grounded_items(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = ProfileDraft(
        lifestyle_tips=[],
        advice=[
            ProfileItem(text="끼니를 챙기라고 한다", quotes=["밥은 꼭 챙겨 먹어라"]),
            ProfileItem(text="운동하라고 한다", quotes=["운동해라"]),
        ],
        expression_traits=[],
    )
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: draft)

    res = client.post("/v1/clone/profile-draft", json={"turns": TURNS}, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {
        "lifestyleTips": [],
        "advice": [{"text": "끼니를 챙기라고 한다", "quotes": ["밥은 꼭 챙겨 먹어라"]}],
        "expressionTraits": [],
    }


def test_blocked_output_is_problem_json(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: None)

    res = client.post("/v1/clone/profile-draft", json={"turns": TURNS}, headers=AUTH)

    assert res.status_code == 422
    assert res.headers["content-type"] == "application/problem+json"
    assert res.json()["code"] == "CONTENT_BLOCKED"


@pytest.mark.parametrize("path", ["/v1/clone/interview/next", "/v1/clone/profile-draft"])
def test_requires_service_token(client: TestClient, path: str) -> None:
    assert client.post(path, json={"turns": TURNS}).status_code == 401


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/clone/profile-draft", {"turns": []}),
        ("/v1/clone/interview/next", {"turns": [{"question": "q", "answer": ""}]}),
    ],
    ids=["draft-empty-transcript", "empty-answer"],
)
def test_rejects_invalid_input(client: TestClient, path: str, body: dict[str, Any]) -> None:
    res = client.post(path, json=body, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
