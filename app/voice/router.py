from typing import Any

import httpx
from fastapi import APIRouter, Depends, Path, Request, Response
from starlette.concurrency import run_in_threadpool

from app.auth import require_service_token
from app.config import SettingsDep
from app.errors import ProblemError
from app.language import FORM_PROPERTY
from app.style import find_forbidden_expressions
from app.upload import read_body
from app.voice import service
from app.voice.schemas import SpeechRequest, TranscriptionResponse, VoiceCloneResponse

router = APIRouter(prefix="/voice", tags=["voice"], dependencies=[Depends(require_service_token)])

# UploadFile은 1MB를 넘으면 디스크 임시 파일에 쓰므로 본문을 직접 메모리로 읽는다
_AUDIO_FORM = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["audio"],
                    "properties": {
                        "audio": {
                            "type": "string",
                            "format": "binary",
                            "description": "음성 질문 파일. audio/* 형식, 10MB 이하입니다. "
                            "변환 뒤 버리고 저장하지 않습니다",
                        },
                        "language": FORM_PROPERTY,
                    },
                }
            }
        },
    }
}

_SAMPLE_FORM = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["audio"],
                    "properties": {
                        "audio": {
                            "type": "string",
                            "format": "binary",
                            "description": "음성 샘플 파일 하나. audio/* 형식, 10MB 이하입니다. "
                            "제공자에 보낸 뒤 버리고 저장하지 않습니다",
                        }
                    },
                }
            }
        },
    }
}

_MP3: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"audio/mpeg": {"schema": {"type": "string", "format": "binary"}}},
        "headers": {
            "X-Synthetic-Voice": {
                "description": "AI 합성 음성 여부. 항상 `true`입니다.",
                "schema": {"type": "string", "enum": ["true"]},
            },
            "X-Voice-Source": {
                "description": (
                    "음성 출처. 복제 음색(`voiceId` 지정)이면 `cloned`, "
                    "기본 음성이면 `default`입니다."
                ),
                "schema": {"type": "string", "enum": ["cloned", "default"]},
            },
        },
    }
}


def _client() -> httpx.Client:
    return httpx.Client(timeout=service.TIMEOUT_SECONDS)


@router.post("/transcriptions", summary="음성 질문을 텍스트로 변환", openapi_extra=_AUDIO_FORM)
async def transcriptions(request: Request, settings: SettingsDep) -> TranscriptionResponse:
    content_type, audio, language = service.parse_audio_form(
        request.headers.get("content-type", ""),
        await read_body(request, label="음성", max_bytes=service.MAX_AUDIO_BYTES),
    )

    def call() -> str:
        with _client() as http:
            return service.transcribe(http, settings, audio, content_type, language)

    return TranscriptionResponse(text=await run_in_threadpool(call))


@router.post(
    "/speech",
    summary="답변 텍스트를 합성 음성으로 변환",
    description="금지 표현이 있으면 합성하지 않고 422 `CONTENT_BLOCKED`를 돌려줍니다. "
    "응답 헤더 `X-Synthetic-Voice: true`와 `X-Voice-Source`(`cloned` | `default`)로 "
    "합성 음성임을 명시합니다.",
    response_class=Response,
    responses=_MP3,
)
def speech(body: SpeechRequest, settings: SettingsDep) -> Response:
    if find_forbidden_expressions(body.text, body.language):
        raise ProblemError(422, "CONTENT_BLOCKED", "안전하지 않은 문구는 음성으로 만들지 않습니다.")
    with _client() as http:
        audio = service.synthesize(http, settings, body.text, body.voice_id, body.language)
    headers = {
        "X-Synthetic-Voice": "true",
        "X-Voice-Source": "cloned" if body.voice_id else "default",
    }
    return Response(content=audio, media_type="audio/mpeg", headers=headers)


@router.post(
    "/clones",
    status_code=201,
    summary="음성 샘플로 음색 등록",
    description="본인 확인·성인 확인·별도 동의·합성 횟수 제한은 server가 합니다. "
    "이 API는 검사하지 않습니다.",
    openapi_extra=_SAMPLE_FORM,
)
async def create_clone(request: Request, settings: SettingsDep) -> VoiceCloneResponse:
    content_type, audio, _ = service.parse_audio_form(
        request.headers.get("content-type", ""),
        await read_body(request, label="음성", max_bytes=service.MAX_AUDIO_BYTES),
    )

    def call() -> str:
        with _client() as http:
            return service.create_clone(http, settings, audio, content_type)

    return VoiceCloneResponse(voice_id=await run_in_threadpool(call))


@router.delete(
    "/clones/{voiceId}",
    status_code=204,
    summary="등록한 음색 삭제",
    description="제공자에서 삭제가 반영된 뒤 204를 돌려줍니다. 이미 없는 음색도 204입니다. "
    "삭제 뒤 그 `voiceId`로 합성하면 404 `VOICE_NOT_FOUND`입니다.",
)
def delete_clone(
    settings: SettingsDep,
    voice_id: str = Path(alias="voiceId", pattern=r"^[A-Za-z0-9]{1,64}$"),
) -> Response:
    with _client() as http:
        service.delete_clone(http, settings, voice_id)
    return Response(status_code=204)
