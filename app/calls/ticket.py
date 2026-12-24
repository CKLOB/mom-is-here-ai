"""통화 티켓 검증 (ADR 0002 §2, ADR 0003 §2).

server가 `call_ticket_secret`으로 HS256 서명한 1회용 JWT다. JWT 라이브러리 없이 표준 라이브러리로
서명·만료·클레임을 검사한다. alg는 HS256만 받는다 (`none`이나 다른 알고리즘 거부).
"""

import base64
import binascii
import hashlib
import hmac
import json
import logging
from typing import Literal

from pydantic import Field, ValidationError, ValidatorFunctionWrapHandler, field_validator

from app.calls.wake_up import WakeUpProposal
from app.errors import ProblemError
from app.language import LanguageModel

logger = logging.getLogger(__name__)


class CallTicket(LanguageModel):
    """티켓 클레임. 모르는 클레임(iat 등)은 무시한다."""

    sub: str = Field(min_length=1, max_length=100, description="사용자 ID (내부 가명 ID)")
    sid: str = Field(min_length=1, max_length=100, description="통화 세션 ID")
    jti: str = Field(min_length=1, max_length=100, description="1회용 검사 키")
    exp: float = Field(description="만료 시각 (Unix 초)")
    ctx_hash: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="첫 메시지 UTF-8 바이트의 SHA-256 (소문자 hex)"
    )
    voice_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9]{1,64}$",
        description="통화에 쓸 ElevenLabs 음성 ID. persona 기본 음성보다 우선한다",
    )
    voice_source: Literal["cloned", "default"] | None = Field(
        default=None,
        description=(
            "voiceId의 출처. cloned는 동의받고 등록한 복제 음색이고 default는 사용자가 고른 "
            "기본 음성이다. default가 아니면(없어도) 복제 음색으로 보고 시작 안내에서 "
            "합성 음성임을 밝힌다"
        ),
    )
    persona: Literal["mom", "dad"] | None = Field(
        default=None,
        description="통화 페르소나. 기본 음성과 말투를 정한다. 없으면 기본 합성 음성",
    )
    check_in: bool = Field(
        default=False,
        description="안부 전화로 시작한 통화. true면 시작 안내 뒤 AI가 먼저 안부를 묻는다",
    )
    keep_memo: bool = Field(
        default=False,
        description=(
            "true면 통화가 끝나거나 끊긴 뒤 요약과 정한 일을 만들어 "
            "server가 가져갈 때까지 잠시 둔다"
        ),
    )
    remember: bool = Field(
        default=False,
        description="keepMemo와 함께 true면 사용자가 말한 오래가는 생활 사실도 요약과 함께 둔다",
    )

    can_act: bool = Field(
        default=False,
        description=(
            "true면 사용자가 말로 시킨 일을 AI가 server에 실행해 달라고 한다. AI에 server 주소와 "
            "비밀값이 없으면 false와 같다"
        ),
    )
    can_lookup: bool = Field(
        default=False,
        description=(
            "true면 사용자가 말할 때마다 AI가 그 말에 필요한 기록을 server에서 찾는다. AI에 server "
            "주소와 비밀값이 없으면 false와 같다"
        ),
    )

    can_search: bool = Field(
        default=False,
        description=(
            "true면 밖의 사실을 물은 말에 AI가 웹에서 찾아 답한다. 통화 하나에 3번까지다. AI의 "
            "WEB_SEARCH가 꺼져 있으면 false와 같다"
        ),
    )

    device_capabilities: list[str] | None = Field(
        default=None,
        description=(
            "폰이 할 수 있다고 앱이 알린 일. 없으면 폰이 실행하는 명령을 만들지 않는다. 빈 "
            "목록이어도 만들어 server에 보내고 server의 안내를 말한다. canAct가 있을 때만 쓴다"
        ),
    )

    wake_up_proposal: WakeUpProposal | None = Field(
        default=None,
        description=(
            "통화에서 한 번 꺼낼 깨워주기 제안. canAct와 deviceCapabilities의 ALARM이 있을 때만 "
            "쓴다. 모양이 틀리면 제안 없이 통화한다"
        ),
    )

    @field_validator("wake_up_proposal", mode="wrap")
    @classmethod
    def _without_broken_proposal(
        cls, value: object, read: ValidatorFunctionWrapHandler
    ) -> WakeUpProposal | None:
        try:
            proposal: WakeUpProposal | None = read(value)
        except ValidationError:  # 오류 메시지에는 일정 제목이 들어 있어 남기지 않는다
            logger.warning("통화 티켓의 wakeUpProposal을 읽을 수 없어 쓰지 않는다")
            return None
        return proposal

    @property
    def cloned_voice(self) -> bool:
        """복제 음색 통화인지. 기본 음성이 확실할 때만 False다 (합성 음성 안내 누락 방지)."""
        return self.voice_id is not None and self.voice_source != "default"


def _unauthorized(detail: str) -> ProblemError:
    return ProblemError(401, "UNAUTHORIZED", detail)


def _b64(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def verify(token: str, secret: bytes, now: float) -> CallTicket:
    """서명과 만료를 확인하고 클레임을 돌려준다. 실패하면 401 UNAUTHORIZED."""
    try:
        head, payload, sig = token.split(".")
        header = json.loads(_b64(head))
        given = _b64(sig)
    except (ValueError, binascii.Error) as e:
        raise _unauthorized("통화 티켓 형식이 올바르지 않습니다.") from e
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise _unauthorized("통화 티켓 서명 알고리즘이 올바르지 않습니다.")
    expected = hmac.new(secret, f"{head}.{payload}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(given, expected):
        raise _unauthorized("통화 티켓 서명이 올바르지 않습니다.")
    try:
        claims = CallTicket.model_validate_json(_b64(payload))
    except (ValidationError, binascii.Error) as e:
        raise _unauthorized("통화 티켓 클레임이 올바르지 않습니다.") from e
    if claims.exp <= now:
        raise _unauthorized("통화 티켓이 만료되었습니다.")
    return claims


class UsedTickets:
    """사용한 jti를 만료 시각까지 기억해 재사용을 막는다.

    ponytail: 프로세스 메모리라 인스턴스 하나에서만 1회용을 보장한다. AI 서비스를 여러 인스턴스로
    늘리면 Redis `SET jti 1 NX EXAT exp` 같은 공유 저장소로 옮긴다. 정리는 claim마다 O(n)이다.
    """

    def __init__(self) -> None:
        self._exp: dict[str, float] = {}

    def claim(self, jti: str, *, exp: float, now: float) -> bool:
        """처음 쓰는 jti면 기록하고 True, 이미 쓴 jti면 False."""
        self._exp = {j: e for j, e in self._exp.items() if e > now}
        if jti in self._exp:
            return False
        self._exp[jti] = exp
        return True
