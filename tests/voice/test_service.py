import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import ProblemError
from app.voice.service import MAX_AUDIO_BYTES, parse_audio_form, synthesize, transcribe

SETTINGS = Settings(service_token=SecretStr("t"), elevenlabs_api_key=SecretStr("xi"))
BOUNDARY = "b0undary"
FORM_TYPE = f"multipart/form-data; boundary={BOUNDARY}"


def _form(data: bytes, *, name: str = "audio", content_type: str = "audio/mp4") -> bytes:
    return (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; filename="q.m4a"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode()
        + data
        + f"\r\n--{BOUNDARY}--\r\n".encode()
    )


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parse_audio_form_returns_content_type_and_bytes() -> None:
    assert parse_audio_form(FORM_TYPE, _form(b"abc")) == ("audio/mp4", b"abc")


@pytest.mark.parametrize(
    ("content_type", "body", "status"),
    [
        ("application/json", b"{}", 415),
        (FORM_TYPE, _form(b"abc", name="file"), 422),
        (FORM_TYPE, _form(b"abc", content_type="image/png"), 415),
        (FORM_TYPE, _form(b""), 422),
        (FORM_TYPE, _form(b"\x00" * (MAX_AUDIO_BYTES + 1)), 413),
    ],
)
def test_parse_audio_form_rejects_bad_input(content_type: str, body: bytes, status: int) -> None:
    with pytest.raises(ProblemError) as e:
        parse_audio_form(content_type, body)

    assert e.value.status == status
    assert e.value.code == "INVALID_INPUT"


def test_transcribe_sends_audio_and_model_and_returns_text() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "빨래 몇 도로 해?", "words": []})

    with _client(handler) as client:
        text = transcribe(client, SETTINGS, b"abc", "audio/mp4")

    assert text == "빨래 몇 도로 해?"
    request = seen[0]
    assert request.url == "https://api.elevenlabs.io/v1/speech-to-text"
    assert request.headers["xi-api-key"] == "xi"
    body = request.content
    assert b'name="model_id"\r\n\r\nscribe_v2' in body
    assert b'name="language_code"\r\n\r\nko' in body
    assert b"Content-Type: audio/mp4\r\n\r\nabc" in body


def test_synthesize_posts_text_to_voice_and_returns_mp3() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"ID3mp3", headers={"content-type": "audio/mpeg"})

    with _client(handler) as client:
        audio = synthesize(client, SETTINGS, "세탁기는 30도로 돌려요.", "voice1")

    assert audio == b"ID3mp3"
    request = seen[0]
    assert request.url.path == "/v1/text-to-speech/voice1"
    assert request.url.params["output_format"] == "mp3_44100_128"
    assert request.headers["xi-api-key"] == "xi"
    assert json.loads(request.content) == {
        "text": "세탁기는 30도로 돌려요.",
        "model_id": "eleven_v3",
    }


def test_synthesize_uses_default_voice_when_none() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"mp3")

    with _client(handler) as client:
        synthesize(client, SETTINGS, "안녕", None)

    assert seen[0].url.path == f"/v1/text-to-speech/{SETTINGS.tts_voice_id}"


def _raise(exc: Exception) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return handler


@pytest.mark.parametrize(
    ("handler", "status", "code"),
    [
        (_raise(httpx.ReadTimeout("slow")), 504, "UPSTREAM_TIMEOUT"),
        (_raise(httpx.ConnectError("down")), 503, "UPSTREAM_UNAVAILABLE"),
        (lambda r: httpx.Response(429), 503, "UPSTREAM_UNAVAILABLE"),
        (lambda r: httpx.Response(500), 503, "UPSTREAM_UNAVAILABLE"),
    ],
)
def test_upstream_failures_map_to_retryable_problems(
    handler: Callable[[httpx.Request], httpx.Response], status: int, code: str
) -> None:
    with _client(handler) as client:
        for call in (
            lambda: transcribe(client, SETTINGS, b"abc", "audio/mp4"),
            lambda: synthesize(client, SETTINGS, "안녕", None),
        ):
            with pytest.raises(ProblemError) as e:
                call()

            assert (e.value.status, e.value.code, e.value.retryable) == (status, code, True)


@pytest.mark.parametrize("status", [400, 422])
def test_transcribe_maps_unreadable_audio_to_invalid_input(status: int) -> None:
    with _client(lambda r: httpx.Response(status)) as client, pytest.raises(ProblemError) as e:
        transcribe(client, SETTINGS, b"abc", "audio/mp4")

    assert (e.value.status, e.value.code, e.value.retryable) == (422, "INVALID_INPUT", False)


@pytest.mark.parametrize("status", [401, 403])
def test_key_errors_are_not_hidden_as_client_or_upstream_problems(status: int) -> None:
    with (
        _client(lambda r: httpx.Response(status)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        transcribe(client, SETTINGS, b"abc", "audio/mp4")
