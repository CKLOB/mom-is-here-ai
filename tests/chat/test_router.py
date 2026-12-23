import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.chat.router import get_family_retriever
from app.chat.service import AskTaskList, ProfileAskTaskList, TaskList
from app.config import Settings, get_settings
from app.errors import ProblemError
from app.knowledge.schemas import FamilyKnowledgeHit, KnowledgeHit
from app.main import app

AUTH = {"Authorization": "Bearer token", "X-Request-Id": "req-1"}
BODY = {"message": "수건 냄새 어떡해?", "history": [], "style": "gentle"}
HIT = KnowledgeHit(
    id="laundry-care-label.md#1",
    title="수건 관리",
    category="세탁",
    content="수건은 완전히 말린다.",
    source_name="출처",
    source_url="https://example.com/towel",
    checked_at=date(2026, 12, 1),
    score=0.7,
)


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    app.dependency_overrides[get_family_retriever] = lambda: lambda query, family_id: [HIT]
    yield TestClient(app)
    app.dependency_overrides.clear()


def events(text: str) -> list[tuple[str, Any]]:
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def fake_stream(*chunks: Any, seen: dict[str, Any] | None = None) -> Any:
    def stream(settings: Settings, **kwargs: Any) -> Iterator[str]:
        if seen is not None:
            seen.update(kwargs)
        for c in chunks:
            if isinstance(c, Exception):
                raise c
            yield c

    return stream


def test_streams_delta_and_done_events_in_camel_case(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(llm, "stream", fake_stream("완전히 ", "말려요.", seen=seen))
    seen_json: dict[str, Any] = {}

    def fake_json(settings: Settings, **kwargs: Any) -> TaskList:
        seen_json.update(kwargs)
        return TaskList.model_validate({"tasks": [{"title": "수건 삶기", "dueHint": "오늘"}]})

    monkeypatch.setattr(llm, "complete_json", fake_json)

    res = client.post("/v1/chat", json=BODY, headers=AUTH)

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert events(res.text) == [
        ("delta", {"text": "완전히 "}),
        ("delta", {"text": "말려요."}),
        (
            "done",
            {
                "sources": [
                    {
                        "origin": "common",
                        "id": HIT.id,
                        "title": "수건 관리",
                        "category": "세탁",
                        "sourceName": "출처",
                        "sourceUrl": "https://example.com/towel",
                    }
                ],
                "taskCandidates": [{"title": "수건 삶기", "dueHint": "오늘"}],
                "askParent": None,
            },
        ),
    ]
    assert seen["model"] == "claude-sonnet-5-5"
    assert (seen_json["model"], seen_json["output"]) == ("claude-haiku-5-5", TaskList)


@pytest.mark.parametrize(
    ("chunks", "status", "code", "retryable"),
    [
        (["괜찮아요. ", "한심하네"], 422, "CONTENT_BLOCKED", False),
        (
            ["앞부분", ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)],
            504,
            "UPSTREAM_TIMEOUT",
            True,
        ),
        (["앞부분", RuntimeError("bug")], 500, "INTERNAL_ERROR", False),
    ],
    ids=["blocked", "upstream-timeout", "unexpected"],
)
def test_failure_mid_stream_is_problem_error_event_then_close(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[Any],
    status: int,
    code: str,
    retryable: bool,
) -> None:
    monkeypatch.setattr(llm, "stream", fake_stream(*chunks))
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: None)

    res = client.post("/v1/chat", json=BODY, headers=AUTH)

    got = events(res.text)
    assert got[0][0] == "delta"
    name, problem = got[-1]
    assert name == "error"
    assert (problem["status"], problem["code"], problem["retryable"]) == (status, code, retryable)
    assert problem["requestId"] == "req-1" and problem["type"] == "about:blank"
    assert "done" not in [n for n, _ in got]


def test_retrieval_outage_still_answers_without_sources(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(query: str, family_id: str | None) -> list[KnowledgeHit]:
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    app.dependency_overrides[get_family_retriever] = lambda: down
    monkeypatch.setattr(llm, "stream", fake_stream("말려요."))
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: None)

    res = client.post("/v1/chat", json=BODY, headers=AUTH)

    [delta, (name, done)] = events(res.text)
    assert delta == ("delta", {"text": "말려요."})
    assert name == "done" and done["sources"] == []


def test_requires_service_token(client: TestClient) -> None:
    assert client.post("/v1/chat", json=BODY).status_code == 401


@pytest.mark.parametrize(
    "patch",
    [
        {"style": "angry"},
        {"message": ""},
        {"history": [{"role": "system", "content": "x"}]},
        {"history": [{"role": "user", "content": ""}]},
    ],
    ids=["unknown-style", "empty-message", "unknown-role", "empty-turn"],
)
def test_rejects_invalid_input_as_problem_json(client: TestClient, patch: dict[str, Any]) -> None:
    res = client.post("/v1/chat", json=BODY | patch, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"


PROFILE = {
    "label": "엄마",
    "advice": [{"id": "p1", "text": "수건은 삶는다", "quotes": ["수건은 삶아라"]}],
}


def test_parent_profile_items_used_in_answer_come_back_as_sources(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "stream", fake_stream('엄마 프로필에 따르면 "수건은 삶아라"예요.'))
    seen_json: dict[str, Any] = {}

    def fake_json(settings: Settings, **kwargs: Any) -> ProfileAskTaskList:
        seen_json.update(kwargs)
        return ProfileAskTaskList.model_validate({"tasks": [], "profileItemIds": ["p1"]})

    monkeypatch.setattr(llm, "complete_json", fake_json)

    res = client.post("/v1/chat", json=BODY | {"parentProfile": PROFILE}, headers=AUTH)

    name, done = events(res.text)[-1]
    assert name == "done" and seen_json["output"] is ProfileAskTaskList
    assert done["sources"][-1] == {
        "origin": "parentProfile",
        "id": "p1",
        "label": "엄마",
        "text": "수건은 삶는다",
    }


@pytest.mark.parametrize(
    "profile",
    [
        PROFILE | {"label": "할머니"},
        PROFILE | {"advice": [{"id": "p1", "text": "x", "quotes": []}]},
    ],
    ids=["unknown-label", "no-quotes"],
)
def test_rejects_invalid_parent_profile(client: TestClient, profile: dict[str, Any]) -> None:
    res = client.post("/v1/chat", json=BODY | {"parentProfile": profile}, headers=AUTH)

    assert res.status_code == 422 and res.json()["code"] == "INVALID_INPUT"


def test_family_id_reaches_retrieval_and_done_carries_ask_parent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []

    def retrieve(query: str, family_id: str | None) -> list[KnowledgeHit]:
        seen.append(family_id)
        return [HIT]

    app.dependency_overrides[get_family_retriever] = lambda: retrieve
    monkeypatch.setattr(llm, "stream", fake_stream("완전히 말려요."))
    outputs: list[Any] = []

    def fake_json(settings: Settings, **kwargs: Any) -> Any:
        outputs.append(kwargs["output"])
        return AskTaskList(tasks=[], parent_question="엄마, 수건 냄새 어떻게 빼요?")

    monkeypatch.setattr(llm, "complete_json", fake_json)

    res = client.post("/v1/chat", json=BODY | {"familyId": "fam-a"}, headers=AUTH)

    name, done = events(res.text)[-1]
    assert seen == ["fam-a"] and outputs == [AskTaskList]
    assert name == "done"
    assert done["askParent"]["question"] == "엄마, 수건 냄새 어떻게 빼요?"
    assert "가족 지식" in done["askParent"]["reason"]


CUSTOM_PERSONA = {
    "name": "순자",
    "relationLabel": "할머니",
    "traits": "다정하고 밥 먹었는지 먼저 물어본다.",
}


def test_custom_persona_reaches_llm_system_prompt(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(llm, "stream", fake_stream("밥은 먹었니?", seen=seen))
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: TaskList(tasks=[]))

    res = client.post("/v1/chat", json=BODY | {"customPersona": CUSTOM_PERSONA}, headers=AUTH)

    assert res.status_code == 200
    assert "<페르소나>" in seen["system"]
    assert "할머니" in seen["system"] and "순자" in seen["system"]
    assert "밥 먹었는지 먼저 물어본다." in seen["system"]


@pytest.mark.parametrize(
    "persona",
    [
        CUSTOM_PERSONA | {"name": ""},
        CUSTOM_PERSONA | {"name": "   "},
        CUSTOM_PERSONA | {"name": "\x00\x07"},
        CUSTOM_PERSONA | {"name": "가" * 21},
        CUSTOM_PERSONA | {"relationLabel": ""},
        CUSTOM_PERSONA | {"relationLabel": "   "},
        CUSTOM_PERSONA | {"relationLabel": "가" * 11},
        CUSTOM_PERSONA | {"traits": "가" * 501},
    ],
    ids=[
        "empty-name",
        "blank-name",
        "control-only-name",
        "name-too-long",
        "empty-relation",
        "blank-relation",
        "relation-too-long",
        "traits-too-long",
    ],
)
def test_rejects_invalid_custom_persona(client: TestClient, persona: dict[str, Any]) -> None:
    res = client.post("/v1/chat", json=BODY | {"customPersona": persona}, headers=AUTH)

    assert res.status_code == 422 and res.json()["code"] == "INVALID_INPUT"


def test_knowledge_min_score_setting_filters_common_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), knowledge_min_score=0.8
    )
    app.dependency_overrides[get_family_retriever] = lambda: lambda query, family_id: [HIT]
    seen: dict[str, Any] = {}
    monkeypatch.setattr(llm, "stream", fake_stream("완전히 말려요.", seen=seen))
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: TaskList(tasks=[]))
    try:
        res = TestClient(app).post("/v1/chat", json=BODY, headers=AUTH)
    finally:
        app.dependency_overrides.clear()

    name, done = events(res.text)[-1]
    assert name == "done" and done["sources"] == []
    assert "<참고자료>" not in seen["system"]


@pytest.mark.parametrize(("floor", "ids"), [(0.5, ["tip-1"]), (0.7, [])])
def test_family_min_score_setting_filters_family_sources(
    monkeypatch: pytest.MonkeyPatch, floor: float, ids: list[str]
) -> None:
    hit = FamilyKnowledgeHit(
        id="tip-1", kind="tip", title="수건", content="말린다", ingredients=[], steps=[], score=0.6
    )
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), family_min_score=floor
    )
    app.dependency_overrides[get_family_retriever] = lambda: lambda query, family_id: [hit]
    monkeypatch.setattr(llm, "stream", fake_stream("완전히 말려요."))
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: TaskList(tasks=[]))
    try:
        res = TestClient(app).post("/v1/chat", json=BODY, headers=AUTH)
    finally:
        app.dependency_overrides.clear()

    assert [s["id"] for s in events(res.text)[-1][1]["sources"]] == ids


@pytest.mark.parametrize(
    ("message", "kept"),
    [("나 원룸에 살아", ["원룸"]), ("가스 냄새가 나. 나 원룸에 살아", [])],
    ids=["plain", "danger"],
)
def test_nothing_is_remembered_from_a_dangerous_chat(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, message: str, kept: list[str]
) -> None:
    monkeypatch.setattr(llm, "stream", fake_stream("그래. 위급하면 119에 전화해."))
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: None)

    res = client.post("/v1/chat", json=BODY | {"message": message, "remember": True}, headers=AUTH)

    _, done = events(res.text)[-1]
    assert [m["value"] for m in done.get("memories", [])] == kept
