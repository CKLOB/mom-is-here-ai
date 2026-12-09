"""AI-04 음성 대화의 STT·TTS (ADR 0003 §3). ElevenLabs REST API를 httpx로 직접 부른다.

답변은 여기서 만들지 않는다. server가 transcriptions → /v1/chat → speech 순서로 부른다.
오디오와 전사문은 요청 안에서 메모리로만 다루고 디스크·DB·로그에 남기지 않는다 (ADR 0002 §3).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from app.config import Settings
from app.errors import ProblemError
from app.upload import parse_file_field

# ponytail: 짧은 음성 질문용 상한. 1분 m4a는 1MB 안팎이다
MAX_AUDIO_BYTES = 10 * 1024 * 1024
TIMEOUT_SECONDS = 30.0

_BASE_URL = "https://api.elevenlabs.io/v1"


def _invalid(status: int, detail: str) -> ProblemError:
    return ProblemError(status, "INVALID_INPUT", detail)


def parse_audio_form(content_type: str, body: bytes) -> tuple[str, bytes]:
    """multipart/form-data 본문에서 audio 파일 하나를 꺼내 (content type, 바이트)로 돌려준다."""
    kind, data = parse_file_field(
        content_type, body, field="audio", label="음성", max_bytes=MAX_AUDIO_BYTES
    )
    if not kind.startswith("audio/"):
        raise _invalid(415, "audio/* 형식의 음성 파일만 받습니다.")
    if not data:
        raise _invalid(422, "음성 파일이 비어 있습니다.")
    return kind, data


@contextmanager
def _upstream_errors() -> Iterator[None]:
    """app/llm.py와 같이 제공자 장애만 UPSTREAM_*로 바꾼다. 그 밖의 4xx는 우리 쪽 버그로 올린다."""
    try:
        yield
    except httpx.TimeoutException as e:
        raise ProblemError(
            504, "UPSTREAM_TIMEOUT", "음성 제공자 응답 시간이 초과되었습니다.", retryable=True
        ) from e
    except httpx.TransportError as e:
        raise ProblemError(
            503, "UPSTREAM_UNAVAILABLE", "음성 제공자를 사용할 수 없습니다.", retryable=True
        ) from e


def _post(http: httpx.Client, settings: Settings, path: str, **kwargs: Any) -> httpx.Response:
    key = settings.elevenlabs_api_key
    headers = {"xi-api-key": key.get_secret_value()} if key else {}
    with _upstream_errors():
        response = http.post(f"{_BASE_URL}{path}", headers=headers, **kwargs)
    if response.status_code == 429 or response.status_code >= 500:
        raise ProblemError(
            503, "UPSTREAM_UNAVAILABLE", "음성 제공자를 사용할 수 없습니다.", retryable=True
        )
    response.raise_for_status()
    return response


def transcribe(http: httpx.Client, settings: Settings, audio: bytes, content_type: str) -> str:
    """음성 파일 하나를 한국어 텍스트로 바꾼다 (Scribe 배치)."""
    try:
        response = _post(
            http,
            settings,
            "/speech-to-text",
            data={
                "model_id": settings.stt_model,
                "language_code": "ko",
                "tag_audio_events": "false",
            },
            files={"file": ("audio", audio, content_type)},
        )
    except httpx.HTTPStatusError as e:
        # 400·422는 디코딩할 수 없거나 지원하지 않는 음성이다. 401·403(키 문제)은 그대로 올린다
        if e.response.status_code in (400, 422):
            raise _invalid(422, "음성을 인식할 수 없는 형식입니다.") from e
        raise
    return str(response.json()["text"])


def synthesize(http: httpx.Client, settings: Settings, text: str, voice_id: str | None) -> bytes:
    """텍스트를 MP3 음성으로 만든다. voice_id가 없으면 기본 합성 음성을 쓴다."""
    response = _post(
        http,
        settings,
        f"/text-to-speech/{voice_id or settings.tts_voice_id}",
        params={"output_format": "mp3_44100_128"},
        json={"text": text, "model_id": settings.tts_model},
    )
    return response.content
