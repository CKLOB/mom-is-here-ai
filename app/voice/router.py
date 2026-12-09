from typing import Any

import httpx
from fastapi import APIRouter, Depends, Request, Response
from starlette.concurrency import run_in_threadpool

from app.auth import require_service_token
from app.config import SettingsDep
from app.errors import ProblemError
from app.style import find_forbidden_expressions
from app.voice import service
from app.voice.schemas import SpeechRequest, TranscriptionResponse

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
                        }
                    },
                }
            }
        },
    }
}

_MP3: dict[int | str, dict[str, Any]] = {
    200: {"content": {"audio/mpeg": {"schema": {"type": "string", "format": "binary"}}}}
}


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > service.MAX_BODY_BYTES:
            raise service.too_large()
    return bytes(body)


def _client() -> httpx.Client:
    return httpx.Client(timeout=service.TIMEOUT_SECONDS)


@router.post("/transcriptions", summary="음성 질문을 텍스트로 변환", openapi_extra=_AUDIO_FORM)
async def transcriptions(request: Request, settings: SettingsDep) -> TranscriptionResponse:
    content_type, audio = service.parse_audio_form(
        request.headers.get("content-type", ""), await _read_body(request)
    )

    def call() -> str:
        with _client() as http:
            return service.transcribe(http, settings, audio, content_type)

    return TranscriptionResponse(text=await run_in_threadpool(call))


@router.post(
    "/speech",
    summary="답변 텍스트를 합성 음성으로 변환",
    description="금지 표현이 있으면 합성하지 않고 422 `CONTENT_BLOCKED`를 돌려줍니다.",
    response_class=Response,
    responses=_MP3,
)
def speech(body: SpeechRequest, settings: SettingsDep) -> Response:
    if find_forbidden_expressions(body.text):
        raise ProblemError(422, "CONTENT_BLOCKED", "안전하지 않은 문구는 음성으로 만들지 않습니다.")
    with _client() as http:
        audio = service.synthesize(http, settings, body.text, body.voice_id)
    return Response(content=audio, media_type="audio/mpeg")
