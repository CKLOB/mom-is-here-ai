"""multipart/form-data 파일 하나를 메모리로만 읽는다.

업로드는 디스크·DB·로그에 남기지 않는다 (ADR 0002 §3).

FastAPI UploadFile은 1MB를 넘으면 디스크 임시 파일에 쓰므로 본문을 직접 읽어 파싱한다.
"""

from fastapi import Request
from pydantic import ValidationError
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import Field, File, FormParser, parse_options_header

from app.errors import ProblemError
from app.language import Language, LanguageModel

# multipart 헤더·경계 여유분
_FORM_OVERHEAD = 64 * 1024


def _invalid(status: int, detail: str) -> ProblemError:
    return ProblemError(status, "INVALID_INPUT", detail)


def _too_large(label: str, max_bytes: int) -> ProblemError:
    # label은 받침으로 끝나는 말이다 (사진, 음성)
    return _invalid(413, f"{label}은 {max_bytes // (1024 * 1024)}MB 이하여야 합니다.")


def _language(fields: list[Field]) -> Language:
    """텍스트 필드 language. 없으면 ko, 지원하지 않는 값이면 422다."""
    value = next((f.value for f in fields if f.field_name == b"language"), None)
    if value is None:
        return "ko"
    try:
        return LanguageModel.model_validate({"language": value.decode(errors="replace")}).language
    except ValidationError as e:
        raise _invalid(422, "language는 ko, en, ja 중 하나여야 합니다.") from e


async def read_body(request: Request, *, label: str, max_bytes: int) -> bytes:
    """본문을 스트림으로 읽다가 파일 상한과 multipart 여유분을 넘으면 413으로 끊는다."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > max_bytes + _FORM_OVERHEAD:
            raise _too_large(label, max_bytes)
    return bytes(body)


def parse_file_field(
    content_type: str, body: bytes, *, field: str, label: str, max_bytes: int
) -> tuple[str, bytes, Language]:
    """field 이름의 파일 하나와 language를 꺼내 (파일 content type, 바이트, 언어)로 돌려준다.

    형식 검사는 호출자가 한다. 파일이 max_bytes를 넘으면 413이다.
    """
    mime, params = parse_options_header(content_type)
    boundary = params.get(b"boundary")
    if mime != b"multipart/form-data" or not boundary:
        raise _invalid(415, f"multipart/form-data로 {field} 파일을 보내야 합니다.")
    max_body = max_bytes + _FORM_OVERHEAD
    if len(body) > max_body:
        raise _too_large(label, max_bytes)

    files: list[File] = []
    fields: list[Field] = []
    # 본문 상한보다 크게 잡아 파일이 디스크 임시 파일로 넘어가지 않게 한다
    parser = FormParser(
        "multipart/form-data",
        fields.append,
        files.append,
        boundary=boundary,
        config={"MAX_MEMORY_FILE_SIZE": max_body + 1},
    )
    try:
        parser.write(body)
        parser.finalize()
    except FormParserError as e:
        raise _invalid(422, "multipart 본문을 읽을 수 없습니다.") from e

    matches = [f for f in files if f.field_name == field.encode()]
    if len(matches) != 1:
        raise _invalid(422, f"{field} 필드에 {label} 파일 하나를 보내야 합니다.")
    upload = matches[0]
    upload.file_object.seek(0)
    data = upload.file_object.read()
    if len(data) > max_bytes:
        raise _too_large(label, max_bytes)
    return upload.content_type or "", data, _language(fields)
