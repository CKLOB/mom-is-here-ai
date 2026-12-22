import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import ProblemError
from app.language import Language
from app.voice.service import (
    MAX_AUDIO_BYTES,
    Heard,
    create_clone,
    delete_clone,
    heard,
    parse_audio_form,
    stream_speech,
    synthesize,
    transcribe,
    transcribe_stream,
)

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
    assert parse_audio_form(FORM_TYPE, _form(b"abc")) == ("audio/mp4", b"abc", "ko")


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


def _stream_speech(handler: Callable[[httpx.Request], httpx.Response]) -> list[bytes]:
    async def run() -> list[bytes]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [c async for c in stream_speech(http, SETTINGS, "안녕", "v1")]

    return asyncio.run(run())


def test_stream_speech_posts_flash_pcm_and_yields_sample_aligned_chunks() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"abcde")

    chunks = _stream_speech(handler)

    # 16비트 샘플이 프레임 사이에서 갈리지 않게 짝수 바이트로 자른다. 마지막 홀수 바이트는 버린다
    assert all(len(c) % 2 == 0 for c in chunks) and b"".join(chunks) == b"abcd"
    req = seen[0]
    assert req.url.path == "/v1/text-to-speech/v1/stream"
    assert req.url.params["output_format"] == "pcm_16000"
    assert req.headers["xi-api-key"] == "xi"
    body = json.loads(req.content)
    assert body == {"text": "안녕", "model_id": "eleven_flash_v2_5", "language_code": "ko"}


@pytest.mark.parametrize(
    ("status", "code"), [(429, "UPSTREAM_UNAVAILABLE"), (500, "UPSTREAM_UNAVAILABLE")]
)
def test_stream_speech_maps_provider_outage(status: int, code: str) -> None:
    with pytest.raises(ProblemError) as e:
        _stream_speech(lambda r: httpx.Response(status))

    assert e.value.code == code and e.value.retryable


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"message_type": "partial_transcript", "text": "수건"}, Heard(final=False, text="수건")),
        (
            {"message_type": "committed_transcript", "text": "수건 냄새"},
            Heard(final=True, text="수건 냄새"),
        ),
        ({"message_type": "session_started", "session_id": "s"}, None),
        ({"message_type": "committed_transcript_with_timestamps", "text": "x"}, None),
    ],
)
def test_heard_reads_transcript_messages(message: dict[str, Any], expected: Heard | None) -> None:
    assert heard(message) == expected


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("rate_limited", ProblemError),
        ("transcriber_error", ProblemError),
        ("auth_error", RuntimeError),
    ],
)
def test_heard_raises_on_error_messages(kind: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        heard({"message_type": kind, "error": "x"})


def test_create_clone_sends_sample_with_anonymous_name_and_returns_voice_id() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"voice_id": "v123", "requires_verification": False})

    with _client(handler) as client:
        voice_id = create_clone(client, SETTINGS, b"abc", "audio/mp4")

    assert voice_id == "v123"
    request = seen[0]
    assert request.url == "https://api.elevenlabs.io/v1/voices/add"
    assert request.headers["xi-api-key"] == "xi"
    assert b'name="name"\r\n\r\nmom-is-here-' in request.content
    assert b'name="files"' in request.content
    assert b"Content-Type: audio/mp4\r\n\r\nabc" in request.content


@pytest.mark.parametrize("status", [400, 422])
def test_create_clone_maps_unusable_sample_to_422(status: int) -> None:
    with _client(lambda r: httpx.Response(status)) as client, pytest.raises(ProblemError) as e:
        create_clone(client, SETTINGS, b"abc", "audio/mp4")

    assert (e.value.status, e.value.code) == (422, "INVALID_INPUT")


def test_create_clone_rejects_response_without_voice_id() -> None:
    with (
        _client(lambda r: httpx.Response(200, json={})) as client,
        pytest.raises(ProblemError) as e,
    ):
        create_clone(client, SETTINGS, b"abc", "audio/mp4")

    assert e.value.code == "UPSTREAM_UNAVAILABLE"


def test_delete_clone_calls_provider_delete() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "ok"})

    with _client(handler) as client:
        delete_clone(client, SETTINGS, "v123")

    assert (seen[0].method, seen[0].url.path) == ("DELETE", "/v1/voices/v123")
    assert seen[0].headers["xi-api-key"] == "xi"


def test_delete_clone_treats_404_as_already_deleted() -> None:
    with _client(lambda r: httpx.Response(404)) as client:
        delete_clone(client, SETTINGS, "v123")


def test_delete_clone_surfaces_provider_outage() -> None:
    with _client(lambda r: httpx.Response(503)) as client, pytest.raises(ProblemError) as e:
        delete_clone(client, SETTINGS, "v123")

    assert e.value.code == "UPSTREAM_UNAVAILABLE"


def test_synthesize_maps_missing_custom_voice_to_404() -> None:
    with _client(lambda r: httpx.Response(404)) as client, pytest.raises(ProblemError) as e:
        synthesize(client, SETTINGS, "안녕", "gone")

    assert (e.value.status, e.value.code) == (404, "VOICE_NOT_FOUND")


def test_stream_speech_maps_missing_custom_voice_to_404() -> None:
    with pytest.raises(ProblemError) as e:
        _stream_speech(lambda r: httpx.Response(404))

    assert (e.value.status, e.value.code) == (404, "VOICE_NOT_FOUND")


def test_stream_speech_does_not_hide_404_for_default_voice() -> None:
    async def run() -> list[bytes]:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(404))
        ) as http:
            return [c async for c in stream_speech(http, SETTINGS, "안녕", None)]

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())


@pytest.mark.parametrize("voice_id", ["JBFqnCBsd6RMkjVDRZzb", "momDefault1", "dadDefault1"])
def test_delete_clone_rejects_configured_default_voices(voice_id: str) -> None:
    called: list[httpx.Request] = []
    settings = Settings(
        service_token=SecretStr("t"),
        elevenlabs_api_key=SecretStr("xi"),
        call_mom_voice_id="momDefault1",
        call_dad_voice_id="dadDefault1",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(200)

    with _client(handler) as client, pytest.raises(ProblemError) as e:
        delete_clone(client, settings, voice_id)

    assert (e.value.status, e.value.code) == (422, "INVALID_INPUT")
    assert called == []


@pytest.mark.parametrize(
    ("handler", "status", "code"),
    [
        (_raise(httpx.ReadTimeout("slow")), 504, "UPSTREAM_TIMEOUT"),
        (lambda r: httpx.Response(429), 503, "UPSTREAM_UNAVAILABLE"),
        (lambda r: httpx.Response(500), 503, "UPSTREAM_UNAVAILABLE"),
    ],
)
def test_delete_clone_maps_upstream_failures_to_retryable_problems(
    handler: Callable[[httpx.Request], httpx.Response], status: int, code: str
) -> None:
    with _client(handler) as client, pytest.raises(ProblemError) as e:
        delete_clone(client, SETTINGS, "v123")

    assert (e.value.status, e.value.code, e.value.retryable) == (status, code, True)


def test_clone_revocation_lifecycle_blocks_synthesis_and_streaming() -> None:
    """등록 → 합성 → 삭제(모델·샘플 제거) → 재삭제 멱등 → 삭제 후 합성·통화 404 차단."""
    voices: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/voices/add":
            voices["clone1"] = request.content
            return httpx.Response(200, json={"voice_id": "clone1"})
        if request.method == "DELETE" and path.startswith("/v1/voices/"):
            vid = path.removeprefix("/v1/voices/")
            if voices.pop(vid, None) is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "POST" and path.startswith("/v1/text-to-speech/"):
            vid = path.removeprefix("/v1/text-to-speech/").removesuffix("/stream")
            if vid not in voices:
                return httpx.Response(404)
            return httpx.Response(200, content=b"abcd")
        return httpx.Response(404)

    with _client(handler) as client:
        vid = create_clone(client, SETTINGS, b"sample-bytes", "audio/mp4")
        assert vid in voices
        assert synthesize(client, SETTINGS, "수건은 30도로 빨아요.", vid) == b"abcd"

        delete_clone(client, SETTINGS, vid)
        assert vid not in voices

        # 이미 삭제된 음색 재삭제는 멱등 성공
        delete_clone(client, SETTINGS, vid)

        with pytest.raises(ProblemError) as e:
            synthesize(client, SETTINGS, "수건은 30도로 빨아요.", vid)
        assert (e.value.status, e.value.code) == (404, "VOICE_NOT_FOUND")

    async def stream_after_delete() -> list[bytes]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [c async for c in stream_speech(http, SETTINGS, "안녕", vid)]

    with pytest.raises(ProblemError) as e:
        asyncio.run(stream_after_delete())
    assert (e.value.status, e.value.code) == (404, "VOICE_NOT_FOUND")


@pytest.mark.parametrize("language", ["en", "ja"])
def test_language_code_follows_request_language(language: Language) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "ok"})

    async def stream() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            async for _ in stream_speech(http, SETTINGS, "hi", None, language):
                pass

    with _client(handler) as client:
        transcribe(client, SETTINGS, b"abc", "audio/mp4", language)
        synthesize(client, SETTINGS, "hi", None, language)
    asyncio.run(stream())

    assert f'name="language_code"\r\n\r\n{language}'.encode() in seen[0].content
    assert json.loads(seen[1].content)["language_code"] == language
    assert json.loads(seen[2].content)["language_code"] == language


@pytest.mark.parametrize(("args", "expected"), [((), "ko"), (("en",), "en"), (("ja",), "ja")])
def test_realtime_stt_language_code(
    monkeypatch: pytest.MonkeyPatch, args: tuple[Language, ...], expected: str
) -> None:
    urls: list[str] = []

    def connect(url: str, **_: Any) -> Any:
        urls.append(url)
        raise OSError("연결하지 않는다")

    monkeypatch.setattr("app.voice.service.websockets.connect", connect)

    async def frames() -> AsyncIterator[bytes]:
        yield b""

    async def run() -> None:
        async for _ in transcribe_stream(SETTINGS, frames(), *args):
            pass

    with pytest.raises(ProblemError):
        asyncio.run(run())
    assert f"language_code={expected}&" in urls[0]


@pytest.mark.parametrize("secs", [None, 0.8])
def test_realtime_stt_silence_threshold_is_sent_only_when_set(
    monkeypatch: pytest.MonkeyPatch, secs: float | None
) -> None:
    queries: list[dict[str, list[str]]] = []

    def connect(url: str, **_: Any) -> Any:
        queries.append(parse_qs(urlsplit(url).query))
        raise OSError("연결하지 않는다")

    monkeypatch.setattr("app.voice.service.websockets.connect", connect)

    async def frames() -> AsyncIterator[bytes]:
        yield b""

    async def run() -> None:
        settings = SETTINGS.model_copy(update={"call_stt_silence_secs": secs})
        async for _ in transcribe_stream(settings, frames()):
            pass

    with pytest.raises(ProblemError):
        asyncio.run(run())
    assert queries[0]["commit_strategy"] == ["vad"]
    assert queries[0].get("vad_silence_threshold_secs") == (None if secs is None else [str(secs)])


def test_realtime_stt_filters_background_audio_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    queries: list[dict[str, list[str]]] = []

    def connect(url: str, **_: Any) -> Any:
        queries.append(parse_qs(urlsplit(url).query))
        raise OSError("연결하지 않는다")

    monkeypatch.setattr("app.voice.service.websockets.connect", connect)

    async def frames() -> AsyncIterator[bytes]:
        yield b""

    async def run() -> None:
        async for _ in transcribe_stream(SETTINGS, frames()):
            pass

    with pytest.raises(ProblemError):
        asyncio.run(run())
    assert queries[0]["filter_background_audio"] == ["true"]
    assert "min_speech_duration_ms" not in queries[0]


def test_realtime_stt_min_speech_duration_is_sent_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries: list[dict[str, list[str]]] = []

    def connect(url: str, **_: Any) -> Any:
        queries.append(parse_qs(urlsplit(url).query))
        raise OSError("연결하지 않는다")

    monkeypatch.setattr("app.voice.service.websockets.connect", connect)

    async def frames() -> AsyncIterator[bytes]:
        yield b""

    async def run() -> None:
        settings = SETTINGS.model_copy(update={"call_stt_min_speech_duration_ms": 200})
        async for _ in transcribe_stream(settings, frames()):
            pass

    with pytest.raises(ProblemError):
        asyncio.run(run())
    assert queries[0]["min_speech_duration_ms"] == ["200"]
