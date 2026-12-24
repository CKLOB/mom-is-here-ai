"""실시간 통화 WebSocket 텍스트 메시지 (ADR 0002 §4). 오디오는 바이너리 프레임으로 따로 오간다."""

from typing import Any, Literal

from pydantic import ConfigDict, Field

from app.chat.schemas import ChatTurn, CustomPersona, ParentProfile, TaskCandidate
from app.errors import Problem
from app.life import LifeContext
from app.schemas import CamelModel
from app.style import StyleId
from app.web_search import WebPage


class CallContext(CamelModel):
    """앱이 연결 직후 첫 메시지로 보내는 통화 맥락. /v1/chat 요청에서 message를 뺀 모양이다.

    server가 만들어 앱에 주고, 보낼 UTF-8 바이트의 SHA-256을 티켓 `ctxHash`에 넣는다.
    """

    history: list[ChatTurn] = Field(
        default=[],
        max_length=20,
        description=(
            "지난 채팅. 오래된 것부터. server가 고른다. 참고로만 쓰고 다시 답하거나 요약하지 않는다"
        ),
    )
    style: StyleId = Field(description="안내 스타일 (AI-02)")
    parent_profile: ParentProfile | None = Field(
        default=None, description="부모가 승인한 프로필 (AI-03). 없으면 기본 엄빠 AI로 말한다"
    )
    custom_persona: CustomPersona | None = Field(
        default=None,
        description=(
            "사용자 지정 페르소나. parentProfile과 함께 오면 캐릭터 설정은 customPersona가 우선한다"
        ),
    )
    family_id: str | None = Field(
        default=None, min_length=1, max_length=100, description="가족 지식(KNW-03) 검색 범위"
    )
    life_context: LifeContext | None = Field(
        default=None,
        description="사용자 본인의 생활 정보. 채팅과 같은 모양이다. 없으면 쓰지 않는다",
    )


class CallControl(CamelModel):
    """앱 → AI 제어 메시지."""

    type: Literal["mute", "unmute", "interrupt", "end", "deviceResult"]
    action_id: int | None = Field(
        default=None,
        description=(
            "deviceResult일 때 폰이 끝낸 일. 앱이 server에 결과를 알린 뒤에 보낸다. AI는 이 신호만 "
            "믿지 않고 server에서 결과를 읽는다"
        ),
    )


class _Outgoing(CamelModel):
    """AI → 앱 메시지. 기본값이 있는 type도 항상 보내므로 스키마에서 필수로 표시한다."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class Listening(_Outgoing):
    """AI → 앱. 시작 안내를 다 보냈고 이제 사용자 음성을 듣는다."""

    type: Literal["listening"] = "listening"


class Interrupt(_Outgoing):
    """AI → 앱. 끼어들기로 AI 발화를 멈췄다. 앱은 재생 버퍼를 비운다."""

    type: Literal["interrupt"] = "interrupt"


class DeviceMessage(_Outgoing):
    """AI → 앱. 폰이 할 일. 앱이 실행하고 server에 결과를 알린 뒤 deviceResult를 보낸다."""

    type: Literal["device"] = "device"
    action_id: int
    text: str = Field(description="server가 준 글. 아직 하지 않았다는 말이다")
    device: dict[str, Any] = Field(description="server가 준 그대로다 (server의 ai-action.md)")


class WebSourcesMessage(_Outgoing):
    """AI → 앱. 웹에서 찾은 글의 출처. 찾기가 끝나고 답을 말하기 전에 보낸다. 티켓 canSearch가
    true일 때만 온다. 앱은 누를 수 있는 링크로 보여 준다."""

    type: Literal["sources"] = "sources"
    sources: list[WebPage] = Field(
        description=(
            "최대 3개. 찾지 못했거나, 날씨와 환율처럼 출처가 없는 전용 자료로 찾았으면 비어 있다"
        )
    )


class Latency(_Outgoing):
    """AI → 앱. 이번 턴의 STT 확정 → 첫 AI 음성 프레임 전송까지 걸린 시간."""

    type: Literal["latency"] = "latency"
    stt_final_to_first_audio_ms: int


class CallSummaryMessage(_Outgoing):
    """AI → 앱. end를 받으면 마지막으로 보내고 정상(1000) 닫는다. 연결이 끊기면 보내지 않는다.

    안전 안내를 들려주지 못하고 오류로 닫을 때는 그 안내를 담아 CallError 바로 앞에 보낸다.
    """

    type: Literal["summary"] = "summary"
    summary: str = Field(description="이번 통화 요약. 사용자 발화가 없거나 실패하면 빈 문자열")
    task_candidates: list[TaskCandidate] = Field(
        description="작업 후보. 앱이 사용자 확인 뒤 server에 등록한다. 자동 등록하지 않는다"
    )


class CallError(_Outgoing):
    """AI → 앱. 이 메시지 뒤 연결을 닫는다 (ADR 0002 §6). 닫기 코드는 4000 + problem.status.

    안전 안내를 들려주지 못했으면 problem.detail이 통화 언어의 그 안내다.
    """

    type: Literal["error"] = "error"
    problem: Problem
