"""위험 신호가 있는 대화에서 답을 만들지 못했을 때 오류 대신 긴급 번호를 안내한다 (#171).

app.calls.service가 app.chat.service를 쓰므로, 순환 import가 생기지 않게 따로 둔다.
"""

import logging
from collections.abc import Iterator

from app.calls.service import (
    _HOTLINE,
    DANGER_RETRY,
    emergency_line,
    emergency_numbers,
    expose_danger,
    has_danger,
)
from app.chat.schemas import ChatDelta, ChatDone, ChatRequest, ChatTurn
from app.errors import ProblemError
from app.safety import heard_words

logger = logging.getLogger(__name__)


def _turns(req: ChatRequest) -> list[ChatTurn]:
    return [
        ChatTurn(role=t.role, content=expose_danger(t.content))
        for t in [*req.history, ChatTurn(role="user", content=req.message)]
    ]


def in_danger(req: ChatRequest) -> bool:
    """이번 메시지나 최근 대화에 위험 신호가 있는지."""
    return has_danger(_turns(req))


def _needed(turns: list[ChatTurn]) -> set[str]:
    return {n for t in turns if t.role == "user" for n in emergency_numbers(t.content)}


def _told(text: str) -> set[str]:
    return set(_HOTLINE.findall(heard_words(text)))


def lost_line(req: ChatRequest, before: str, after: str) -> str | None:
    """위급한 대화의 답 before를 after로 바꿀 때 사라지는 긴급 번호를 채울 고정 문장."""
    turns = _turns(req)
    if not has_danger(turns):
        return None
    numbers = _needed(turns) | (_told(before) & {"109", "112", "119"})
    return emergency_line(numbers - _told(after), req.language)


def with_crisis_line(
    req: ChatRequest, events: Iterator[ChatDelta | ChatDone]
) -> Iterator[ChatDelta | ChatDone]:
    """events를 그대로 내보낸다. 도중에 실패했고 대화에 위험 신호가 있으면 통화와 같은 고정 문장과
    빈 ChatDone으로 끝낸다. 위험 신호가 없으면 오류를 그대로 올린다.

    필요한 번호를 이미 보냈으면 문장을 더하지 않는다. 그때도 오류로 끝내지 않는다. 오류를 받으면
    server가 보낸 조각을 버려 번호까지 사라진다.
    """
    sent = ""
    try:
        for event in events:
            if isinstance(event, ChatDelta):
                sent += event.text
            yield event
    except Exception as e:  # 무엇이 실패하든 위급한 사람에게 오류만 보내지 않는다
        turns = _turns(req)
        if not has_danger(turns):
            raise
        # 예외 본문과 traceback에는 대화가 섞일 수 있어 코드나 예외 종류만 남긴다
        reason = e.code if isinstance(e, ProblemError) else type(e).__name__
        logger.error("답변이 실패해 고정 안내로 끝낸다 reason=%s", reason)
        told = _told(sent)
        if not told or _needed(turns) - told:
            gap = "\n" if sent and not sent.endswith("\n") else ""
            yield ChatDelta(text=gap + DANGER_RETRY[req.language])
        yield ChatDone(sources=[], task_candidates=[])
