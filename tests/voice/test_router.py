from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app
from app.voice import service

AUTH = {"Authorization": "Bearer token"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_transcriptions_returns_text(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def fake(
        http: httpx.Client, settings: Settings, audio: bytes, content_type: str, language: str
    ) -> str:
        seen.append((audio, content_type, language))
        return "수건 냄새 어떡해?"

    monkeypatch.setattr(service, "transcribe", fake)

    res = client.post(
        "/v1/voice/transcriptions",
        files={"audio": ("q.m4a", b"abc", "audio/mp4")},
        headers=AUTH,
    )

    assert res.status_code == 200
    assert res.json() == {"text": "수건 냄새 어떡해?"}
    assert seen == [(b"abc", "audio/mp4", "ko")]

    client.post(
        "/v1/voice/transcriptions",
        files={"audio": ("q.m4a", b"abc", "audio/mp4")},
        data={"language": "ja"},
        headers=AUTH,
    )
    assert seen[1] == (b"abc", "audio/mp4", "ja")


def test_transcriptions_rejects_unknown_language(client: TestClient) -> None:
    res = client.post(
        "/v1/voice/transcriptions",
        files={"audio": ("q.m4a", b"abc", "audio/mp4")},
        data={"language": "fr"},
        headers=AUTH,
    )

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"


def test_transcriptions_rejects_oversized_body(client: TestClient) -> None:
    big = b"\x00" * (service.MAX_AUDIO_BYTES + 1)

    res = client.post(
        "/v1/voice/transcriptions", files={"audio": ("q.m4a", big, "audio/mp4")}, headers=AUTH
    )

    assert res.status_code == 413
    assert res.headers["content-type"] == "application/problem+json"


def test_speech_returns_mp3_bytes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def fake(
        http: httpx.Client, settings: Settings, text: str, voice_id: str | None, language: str
    ) -> bytes:
        seen.append((text, voice_id, language))
        return b"ID3mp3"

    monkeypatch.setattr(service, "synthesize", fake)

    res = client.post(
        "/v1/voice/speech",
        json={"text": "30도로 돌려요.", "voiceId": "abc123", "language": "en"},
        headers=AUTH,
    )

    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/mpeg"
    assert res.headers["x-synthetic-voice"] == "true"
    assert res.headers["x-voice-source"] == "cloned"
    assert res.content == b"ID3mp3"
    assert seen == [("30도로 돌려요.", "abc123", "en")]


def test_speech_marks_default_voice_source_when_voice_id_omitted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "synthesize", lambda *args: b"ID3mp3")

    res = client.post("/v1/voice/speech", json={"text": "30도로 돌려요."}, headers=AUTH)

    assert res.status_code == 200
    assert res.headers["x-synthetic-voice"] == "true"
    assert res.headers["x-voice-source"] == "default"


def test_speech_blocks_forbidden_text_before_synthesis(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def fake(*args: Any) -> bytes:
        called.append("synthesize")
        return b""

    monkeypatch.setattr(service, "synthesize", fake)

    res = client.post("/v1/voice/speech", json={"text": "그것도 못 해?"}, headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "CONTENT_BLOCKED"
    assert called == []


def test_speech_rejects_voice_id_that_is_not_a_plain_id(client: TestClient) -> None:
    res = client.post(
        "/v1/voice/speech", json={"text": "안녕", "voiceId": "../voices"}, headers=AUTH
    )

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/v1/voice/transcriptions", {"files": {"audio": ("q.m4a", b"a", "audio/mp4")}}),
        ("POST", "/v1/voice/speech", {"json": {"text": "안녕"}}),
        ("POST", "/v1/voice/clones", {"files": {"audio": ("s.m4a", b"a", "audio/mp4")}}),
        ("DELETE", "/v1/voice/clones/v123", {}),
    ],
)
def test_voice_requires_service_token(
    client: TestClient, method: str, path: str, kwargs: Any
) -> None:
    assert client.request(method, path, **kwargs).status_code == 401


def test_create_clone_returns_201_with_voice_id(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(http: httpx.Client, settings: Settings, audio: bytes, content_type: str) -> str:
        return "v123"

    monkeypatch.setattr(service, "create_clone", fake)

    res = client.post(
        "/v1/voice/clones", files={"audio": ("s.m4a", b"abc", "audio/mp4")}, headers=AUTH
    )

    assert res.status_code == 201
    assert res.json() == {"voiceId": "v123"}


def test_delete_clone_returns_204(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        service, "delete_clone", lambda http, settings, voice_id: seen.append(voice_id)
    )

    res = client.delete("/v1/voice/clones/v123", headers=AUTH)

    assert res.status_code == 204
    assert seen == ["v123"]


def test_create_clone_rejects_oversized_and_non_audio(client: TestClient) -> None:
    big = b"\x00" * (service.MAX_AUDIO_BYTES + 1)
    assert (
        client.post(
            "/v1/voice/clones", files={"audio": ("s.m4a", big, "audio/mp4")}, headers=AUTH
        ).status_code
        == 413
    )
    assert (
        client.post(
            "/v1/voice/clones", files={"audio": ("s.png", b"abc", "image/png")}, headers=AUTH
        ).status_code
        == 415
    )


def test_delete_clone_rejects_invalid_voice_id(client: TestClient) -> None:
    res = client.delete("/v1/voice/clones/bad_id!", headers=AUTH)

    assert res.status_code == 422
    assert res.json()["code"] == "INVALID_INPUT"
