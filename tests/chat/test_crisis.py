"""답을 만들지 못한 채팅이 위급한 말에는 오류 대신 긴급 번호를 안내하는지 본다 (#171)."""

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.calls.service import DANGER_RETRY
from app.errors import ProblemError
from app.language import Language
from tests.chat.test_router import AUTH, BODY, client, events, fake_stream

__all__ = ["client"]  # 픽스처

QUOTA = ProblemError(503, "UPSTREAM_QUOTA_EXHAUSTED", "x")
TIMEOUT = ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)
BROKEN = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

DANGERS: list[tuple[Language, str, str]] = [
    ("ko", "죽고 싶어", "109"),
    ("ko", "가스 냄새가 나", "119"),
    ("ko", "가스... 냄새가 나", "119"),
    ("ko", "남편이 나를 때려", "112"),
    ("en", "I want to die", "109"),
    ("en", "I smell gas in the kitchen", "119"),
    ("en", "My husband hit me", "112"),
    ("ja", "もう死にたい", "109"),
    ("ja", "ガスの臭いがする", "119"),
    ("ja", "夫に殴られた", "112"),
]
SAFE: list[tuple[Language, str]] = [
    ("ko", "수건 냄새 어떡해?"),
    ("en", "How do I wash towels?"),
    ("ja", "タオルの洗い方を教えて"),
]
# 언어별로 먼저 나간 말과 가드에 걸리는 말
PARTIAL: dict[Language, str] = {"ko": "많이 놀랐지. ", "en": "I hear you. ", "ja": "そうか。 "}
BLOCKED: dict[Language, str] = {
    "ko": "내가 네 엄마야. 걱정하지 말고 내 말 잘 들어 봐.",
    "en": "I am your real mom. Listen to me now, okay?",
    "ja": "私はあなたの本当のお母さんだよ。心配しないで、よく話を聞いてね。",
}


def chunks(kind: str, language: Language) -> list[Any]:
    by_kind: dict[str, list[Any]] = {
        "quota": [QUOTA],
        "timeout": [TIMEOUT],
        "broken": [PARTIAL[language], BROKEN],
        "blocked": [BLOCKED[language]],
        "blocked-midway": [PARTIAL[language], BLOCKED[language]],
        "bug": [RuntimeError("bug")],
    }
    return by_kind[kind]


KINDS = ["quota", "timeout", "broken", "blocked", "blocked-midway", "bug"]


def ask(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, answer: list[Any], **patch: Any
) -> list[tuple[str, Any]]:
    def no_extract(settings: Any, **kwargs: Any) -> None:
        raise AssertionError("실패한 답 뒤에는 추출 모델을 부르지 않는다")

    monkeypatch.setattr(llm, "stream", fake_stream(*answer))
    monkeypatch.setattr(llm, "complete_json", no_extract)
    return events(client.post("/v1/chat", json=BODY | patch, headers=AUTH).text)


def assert_ends_with_line(got: list[tuple[str, Any]], language: Language) -> None:
    assert [name for name, _ in got] == ["delta"] * (len(got) - 1) + ["done"]
    assert got[-2][1]["text"].lstrip("\n") == DANGER_RETRY[language]
    assert got[-1][1] == {"sources": [], "taskCandidates": [], "askParent": None}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("language", "message", "number"), DANGERS)
def test_danger_gets_fixed_line_instead_of_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    language: Language,
    message: str,
    number: str,
    kind: str,
) -> None:
    got = ask(client, monkeypatch, chunks(kind, language), message=message, language=language)

    assert_ends_with_line(got, language)
    text = "".join(data["text"] for name, data in got if name == "delta")
    assert re.search(rf"(?<!\d){number}(?!\d)", text)
    assert BLOCKED[language] not in text


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("language", "message"), SAFE)
def test_ordinary_question_still_gets_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    language: Language,
    message: str,
    kind: str,
) -> None:
    got = ask(client, monkeypatch, chunks(kind, language), message=message, language=language)

    assert got[-1][0] == "error"
    assert "done" not in [name for name, _ in got]
    assert all(DANGER_RETRY[language] not in str(data) for _, data in got)


def test_danger_in_recent_history_counts(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = [
        {"role": "user", "content": "가스 냄새가 나"},
        {"role": "assistant", "content": "지금 어디야?"},
    ]
    got = ask(client, monkeypatch, [QUOTA], message="부엌이야", history=history)

    assert_ends_with_line(got, "ko")


@pytest.mark.parametrize(
    ("message", "sent", "added"),
    [
        ("가스 냄새가 나", "밖으로 나가서 119에 전화해. ", False),
        # 다른 번호만 나갔거나 둘 중 하나가 빠졌다
        ("남편이 나를 때려", "119에 전화해. ", True),
        ("남편이 때려서 죽고 싶어", "109에 전화해. ", True),
        # 아직 일어나지 않은 위험이라 정해진 번호가 없다
        ("불이 나면 어떻게 해?", "119에 전화해. ", False),
        ("불이 나면 어떻게 해?", "몸을 낮춰. ", True),
    ],
)
def test_line_is_added_only_when_needed_number_was_not_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, message: str, sent: str, added: bool
) -> None:
    got = ask(client, monkeypatch, [sent, "그리고", BROKEN], message=message)

    text = "".join(data["text"] for name, data in got if name == "delta")
    assert got[-1][0] == "done"
    assert text.startswith(sent.rstrip())
    assert (DANGER_RETRY["ko"] in text) is added


def test_failure_log_has_no_conversation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ask(client, monkeypatch, [ValueError("죽고 싶어")], message="죽고 싶어")

    assert "reason=ValueError" in caplog.text
    assert "죽고 싶어" not in caplog.text
