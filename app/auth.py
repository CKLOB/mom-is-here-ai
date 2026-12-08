"""server → AI 서비스 토큰 인증 (ADR 0002 §2)."""

import secrets
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import SettingsDep
from app.errors import ProblemError

_bearer = HTTPBearer(auto_error=False)


def require_service_token(
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    accepted = [settings.service_token, settings.service_token_previous]
    given = credentials.credentials.encode() if credentials else b""
    # 모든 키를 비교해 일치 위치가 응답 시간으로 드러나지 않게 한다
    matches = [
        secrets.compare_digest(given, key.get_secret_value().encode()) for key in accepted if key
    ]
    if not given or not any(matches):
        raise ProblemError(
            401,
            "UNAUTHORIZED",
            "서비스 토큰이 없거나 올바르지 않습니다.",
            headers={"WWW-Authenticate": "Bearer"},
        )
