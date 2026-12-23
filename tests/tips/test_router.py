from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.config import Settings, get_settings
from app.main import app
from app.tips.moderation import ModerationJudgement
from app.tips.service import TipJudgement

AUTH = {"Authorization": "Bearer token"}
BODY = {"title": "문의", "body": "010-1234-5678로 연락 주세요."}
OUT = TipJudgement(reliability="verified", safety_related=False, reason="상식이다.")


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_camel_case_review_with_light_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> TipJudgement:
        seen.update(kwargs)
        return OUT

    monkeypatch.setattr(llm, "complete_json", fake)

    res = client.post("/v1/tips/review", json=BODY, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {
        "piiFindings": [{"type": "phone", "field": "body", "start": 0, "end": 13}],
        "maskedTitle": "문의",
        "maskedBody": "[전화번호]로 연락 주세요.",
        "reliability": "verified",
        "reliabilityReason": "상식이다.",
        "safetyTopics": [],
        "recommendation": "needs_review",
        "reasons": ["개인정보 1건"],
    }
    assert seen["model"] == "claude-haiku-5-5"
    assert seen["output"] is TipJudgement


def test_unusable_output_falls_back_to_needs_review(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: None)

    res = client.post("/v1/tips/review", json=BODY, headers=AUTH)

    assert res.status_code == 200
    assert res.json()["recommendation"] == "needs_review"
    assert res.json()["reliability"] == "needs_check"


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/tips/review", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [{"title": ""}, {"body": ""}, {"body": "가" * 5001}],
    ids=["empty-title", "empty-body", "body-too-long"],
)
def test_rejects_invalid_input(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/tips/review", json=BODY | patch, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"


MODERATION = {"title": "수건 냄새 없애기", "body": "바로 널어요.", "source": None}


@pytest.mark.parametrize("language", ["ko", "KO", "EN", "JA"])
def test_moderation_returns_verdict_with_light_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    seen: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> ModerationJudgement:
        seen.update(kwargs)
        return ModerationJudgement(verdict="APPROVE", categories=[], reason=None)

    monkeypatch.setattr(llm, "complete_json", fake)

    res = client.post("/v1/tips/moderation", json=MODERATION | {"language": language}, headers=AUTH)

    assert res.status_code == 200
    assert res.json() == {"verdict": "APPROVE", "reason": None, "categories": []}
    assert seen["model"] == "claude-haiku-5-5"
    assert seen["output"] is ModerationJudgement


def test_moderation_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/tips/moderation", json=MODERATION).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [{"title": "가" * 201}, {"body": "가" * 5001}, {"source": "가" * 501}, {"language": "FR"}],
    ids=["title", "body", "source", "language"],
)
def test_moderation_rejects_invalid_input(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/tips/moderation", json=MODERATION | patch, headers=AUTH)

    assert res.status_code == 422
