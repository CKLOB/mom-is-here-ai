"""음성 STT·TTS (ADR 0003 §3). ElevenLabs API를 httpx·websockets로 직접 부른다.

AI-04: 답변은 여기서 만들지 않는다. server가 transcriptions → /v1/chat → speech 순서로 부른다.
AI-06: 실시간 통화(app/calls)는 transcribe_stream과 stream_speech를 쓴다.
오디오와 전사문은 요청 안에서 메모리로만 다루고 디스크·DB·로그에 남기지 않는다 (ADR 0002 §3).
"""

import asyncio
import base64
import json
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, NamedTuple
from urllib.parse import urlencode

import httpx
import websockets

from app.config import Settings
from app.errors import ProblemError
from app.language import Language
from app.upload import parse_file_field

# ponytail: 짧은 음성 질문용 상한. 1분 m4a는 1MB 안팎이다
MAX_AUDIO_BYTES = 10 * 1024 * 1024
TIMEOUT_SECONDS = 30.0

_BASE_URL = "https://api.elevenlabs.io/v1"
# https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime
_REALTIME_STT_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
# 통화 오디오는 앱 ↔ AI 양방향 모두 PCM 16비트 리틀엔디언 16kHz 모노다
CALL_SAMPLE_RATE = 16000
# 제공자 장애로 보는 실시간 STT 오류. 그 밖의 오류(auth_error, invalid_request 등)는 우리 쪽 버그다
_STT_OUTAGES = {
    "error",
    "quota_exceeded",
    "commit_throttled",
    "rate_limited",
    "queue_overflow",
    "resource_exhausted",
    "session_time_limit_exceeded",
    "transcriber_error",
}


def _invalid(status: int, detail: str) -> ProblemError:
    return ProblemError(status, "INVALID_INPUT", detail)


def parse_audio_form(content_type: str, body: bytes) -> tuple[str, bytes, Language]:
    """multipart/form-data 본문에서 audio 파일을 꺼내 (content type, 바이트, 언어)로 돌려준다."""
    kind, data, language = parse_file_field(
        content_type, body, field="audio", label="음성", max_bytes=MAX_AUDIO_BYTES
    )
    if not kind.startswith("audio/"):
        raise _invalid(415, "audio/* 형식의 음성 파일만 받습니다.")
    if not data:
        raise _invalid(422, "음성 파일이 비어 있습니다.")
    return kind, data, language


@contextmanager
def _upstream_errors() -> Iterator[None]:
    """app/llm.py와 같이 제공자 장애만 UPSTREAM_*로 바꾼다. 그 밖의 4xx는 우리 쪽 버그로 올린다."""
    try:
        yield
    except httpx.TimeoutException as e:
        raise ProblemError(
            504, "UPSTREAM_TIMEOUT", "음성 제공자 응답 시간이 초과되었습니다.", retryable=True
        ) from e
    except (httpx.TransportError, OSError, websockets.WebSocketException) as e:
        raise _unavailable() from e


def _unavailable() -> ProblemError:
    return ProblemError(
        503, "UPSTREAM_UNAVAILABLE", "음성 제공자를 사용할 수 없습니다.", retryable=True
    )


def _headers(settings: Settings) -> dict[str, str]:
    key = settings.elevenlabs_api_key
    return {"xi-api-key": key.get_secret_value()} if key else {}


def _check(response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        raise _unavailable()
    response.raise_for_status()


def _post(http: httpx.Client, settings: Settings, path: str, **kwargs: Any) -> httpx.Response:
    with _upstream_errors():
        response = http.post(f"{_BASE_URL}{path}", headers=_headers(settings), **kwargs)
    _check(response)
    return response


def transcribe(
    http: httpx.Client,
    settings: Settings,
    audio: bytes,
    content_type: str,
    language: Language = "ko",
) -> str:
    """음성 파일 하나를 language 텍스트로 바꾼다 (Scribe 배치)."""
    try:
        response = _post(
            http,
            settings,
            "/speech-to-text",
            data={
                "model_id": settings.stt_model,
                "language_code": language,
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


def synthesize(
    http: httpx.Client,
    settings: Settings,
    text: str,
    voice_id: str | None,
    language: Language = "ko",
) -> bytes:
    """텍스트를 MP3 음성으로 만든다. voice_id가 없으면 기본 합성 음성을 쓴다."""
    payload = {"text": text, "model_id": settings.tts_model}
    # ko는 전부터 언어를 지정하지 않았다. 기존 음성이 바뀌지 않게 그대로 둔다
    if language != "ko":
        payload["language_code"] = language
    try:
        response = _post(
            http,
            settings,
            f"/text-to-speech/{voice_id or settings.tts_voice_id}",
            params={"output_format": "mp3_44100_128"},
            json=payload,
        )
    except httpx.HTTPStatusError as e:
        # 삭제됐거나 없는 음색이다. server는 이 코드로 기본 음성 전환을 정한다
        if voice_id and e.response.status_code == 404:
            raise ProblemError(404, "VOICE_NOT_FOUND", "등록된 음색이 없습니다.") from e
        raise
    return response.content


def create_clone(http: httpx.Client, settings: Settings, audio: bytes, content_type: str) -> str:
    """음성 샘플로 ElevenLabs 즉시 음성 클론(IVC)을 만들어 voice_id를 돌려준다 (ADR 0004).

    샘플은 제공자에 보내기만 하고 남기지 않는다. 음색 이름에는 개인정보를 넣지 않는다.
    """
    try:
        response = _post(
            http,
            settings,
            "/voices/add",
            data={"name": f"mom-is-here-{uuid.uuid4().hex[:12]}"},
            files={"files": ("sample", audio, content_type)},
        )
    except httpx.HTTPStatusError as e:
        # 400·422는 샘플이 너무 짧거나 쓸 수 없는 음성이다. 401·403(키 문제)은 그대로 올린다
        if e.response.status_code in (400, 422):
            raise _invalid(422, "음성 샘플로 음색을 만들 수 없습니다.") from e
        raise
    voice_id = response.json().get("voice_id")
    if not isinstance(voice_id, str) or not voice_id:
        raise _unavailable()
    return voice_id


def _default_voice_ids(settings: Settings) -> set[str]:
    return {
        v
        for v in (settings.tts_voice_id, settings.call_mom_voice_id, settings.call_dad_voice_id)
        if v
    }


def delete_clone(http: httpx.Client, settings: Settings, voice_id: str) -> None:
    """제공자에서 음색과 첨부 샘플을 함께 지운다. 이미 없으면(404) 지운 것으로 본다."""
    if voice_id in _default_voice_ids(settings):
        raise _invalid(422, "기본 음성은 삭제할 수 없습니다.")
    with _upstream_errors():
        response = http.delete(f"{_BASE_URL}/voices/{voice_id}", headers=_headers(settings))
    if response.status_code != 404:
        _check(response)


async def stream_speech(
    http: httpx.AsyncClient,
    settings: Settings,
    text: str,
    voice_id: str | None,
    language: Language = "ko",
    voice_settings: Mapping[str, float] | None = None,
) -> AsyncIterator[bytes]:
    """텍스트를 PCM 16kHz 음성으로 합성하며 받는 대로 낸다 (스트리밍 TTS, 통화용 Flash 모델).

    voice_settings(stability·similarity_boost·style·speed)를 주면 페르소나별 목소리 특성을
    적용한다. 없으면 제공자 기본값이다.
    청크는 짝수 바이트로 잘라 16비트 샘플이 두 프레임에 갈리지 않게 한다.
    https://elevenlabs.io/docs/api-reference/text-to-speech/stream
    """
    body: dict[str, Any] = {
        "text": text,
        "model_id": settings.call_tts_model,
        "language_code": language,
    }
    if voice_settings:
        body["voice_settings"] = dict(voice_settings)
    with _upstream_errors():
        async with http.stream(
            "POST",
            f"{_BASE_URL}/text-to-speech/{voice_id or settings.tts_voice_id}/stream",
            headers=_headers(settings),
            params={"output_format": f"pcm_{CALL_SAMPLE_RATE}"},
            json=body,
        ) as response:
            if response.is_error:
                await response.aread()
                if voice_id and response.status_code == 404:
                    raise ProblemError(404, "VOICE_NOT_FOUND", "등록된 음색이 없습니다.")
            _check(response)
            rest = b""
            async for chunk in response.aiter_bytes():
                rest += chunk
                cut = len(rest) - len(rest) % 2
                if cut:
                    yield rest[:cut]
                    rest = rest[cut:]


class Heard(NamedTuple):
    """실시간 STT 결과. final이 False면 말하는 중인 부분 전사다."""

    final: bool
    text: str


def heard(message: dict[str, Any]) -> Heard | None:
    """실시간 STT 서버 메시지를 Heard로 바꾼다. 전사가 아닌 메시지는 None, 오류는 예외다."""
    kind = message.get("message_type")
    if kind == "partial_transcript":
        return Heard(final=False, text=str(message.get("text", "")))
    if kind == "committed_transcript":
        return Heard(final=True, text=str(message.get("text", "")))
    if "error" in message:
        if kind in _STT_OUTAGES:
            raise _unavailable()
        # 오류 문구에 전사문이 섞일 수 있어 종류만 남긴다
        raise RuntimeError(f"실시간 STT 요청 오류: {kind}")
    return None


async def transcribe_stream(
    settings: Settings, audio: AsyncIterator[bytes], language: Language = "ko"
) -> AsyncIterator[Heard]:
    """audio(PCM 16kHz 프레임)를 실시간 STT로 보내고 부분·확정 전사를 받는 대로 낸다.

    확정(committed)은 제공자 VAD가 발화 끝을 감지할 때 온다 (commit_strategy=vad).
    filter_background_audio는 배경 소음·주변 말소리로 잘못 반응하는 것을 줄인다.
    https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime
    """
    params: dict[str, str | float | int] = {
        "model_id": settings.realtime_stt_model,
        "language_code": language,
        "audio_format": f"pcm_{CALL_SAMPLE_RATE}",
        "commit_strategy": "vad",
        "filter_background_audio": str(settings.call_stt_filter_background_audio).lower(),
    }
    if settings.call_stt_silence_secs is not None:
        params["vad_silence_threshold_secs"] = settings.call_stt_silence_secs
    if settings.call_stt_min_speech_duration_ms is not None:
        params["min_speech_duration_ms"] = settings.call_stt_min_speech_duration_ms
    query = urlencode(params)
    with _upstream_errors():
        async with websockets.connect(
            f"{_REALTIME_STT_URL}?{query}", additional_headers=_headers(settings)
        ) as ws:

            async def send() -> None:
                async for pcm in audio:
                    chunk = {
                        "message_type": "input_audio_chunk",
                        "audio_base_64": base64.b64encode(pcm).decode(),
                        "commit": False,
                        "sample_rate": CALL_SAMPLE_RATE,
                    }
                    await ws.send(json.dumps(chunk))

            sender = asyncio.create_task(send())
            try:
                async for raw in ws:
                    if (h := heard(json.loads(raw))) is not None:
                        yield h
            finally:
                sender.cancel()
