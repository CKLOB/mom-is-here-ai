"""통화 중에 시킨 일을 server에 실행해 달라고 한다 (#226).

계약은 server의 docs/spec/ai-action.md다. 로그에는 kind, status, 걸린 시간만 남긴다. 주소에는
통화 ID가, 오류 메시지에는 주소가 섞일 수 있어 오류는 종류만 적는다.
"""

import asyncio
import datetime as dt
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from urllib.parse import quote
from uuid import uuid4

import httpx

from app.actions.results import ActionResult, agrees
from app.actions.schemas import ActionCommand
from app.actions.when import (
    Unclear,
    clock,
    day,
    every,
    named_days,
    weekly_runs,
    without_weekly,
)
from app.config import Settings
from app.prompt import clean_user_text
from app.schemas import CamelModel

logger = logging.getLogger(__name__)

# (통화 ID, 명령) → 결과. 했는지 알 수 없으면 None이다. 예외를 던지지 않는다
Act = Callable[[str, Sequence[ActionCommand]], Awaitable[list[ActionResult] | None]]
# (통화 ID, actionId) → 폰에 맡긴 일의 지금 결과 (#238). 읽지 못하면 None이다. 예외를 던지지 않는다
ReadResult = Callable[[str, int], Awaitable[ActionResult | None]]

# 결과를 기다리는 상한. 한 번 더 보내므로 가장 길면 두 배다
ACT_SECONDS = 3.0
# 하지 않은 것이 확실할 때의 결과. 무엇을 못 했는지는 말하지 않는다
NOT_DONE = ActionResult(kind="", status="FAILED")


class _Results(CamelModel):
    results: list[ActionResult]


@asynccontextmanager
async def open_server(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[Act | None]:
    """통화 하나가 쓰는 실행 함수. 주소나 비밀값이 없으면 None이다."""
    secret = settings.ai_action_token
    if not settings.server_base_url or not secret:
        yield None
        return
    base = settings.server_base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {secret.get_secret_value()}"}
    async with httpx.AsyncClient(timeout=ACT_SECONDS, headers=headers, transport=transport) as http:

        async def act(sid: str, commands: Sequence[ActionCommand]) -> list[ActionResult] | None:
            url = f"{base}/internal/ai-calls/{quote(sid, safe='')}/actions"
            sent = [c.model_dump(mode="json", by_alias=True, exclude_none=True) for c in commands]
            # 다시 보낼 때도 같은 값이라 server가 두 번 실행하지 않는다
            body = {"requestId": str(uuid4()), "commands": sent}
            for retried in (False, True):
                began = time.perf_counter()
                try:
                    async with asyncio.timeout(ACT_SECONDS):
                        response = await http.post(url, json=body)
                    response.raise_for_status()
                    results = _Results.model_validate_json(response.content).results
                    if len(results) < len(commands):
                        raise ValueError("빠진 결과가 있습니다")
                except Exception as e:  # noqa: BLE001 - 무엇이 실패하든 통화는 이어진다
                    code = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else 0
                    _log(
                        began,
                        [(c.kind, f"HTTP {code}" if code else type(e).__name__) for c in commands],
                    )
                    if 400 <= code < 500 and not retried:
                        return [NOT_DONE]  # server가 받지 않았다. 다시 보내도 같다
                else:
                    _log(began, [(r.kind, r.status) for r in results])
                    return results
            return None

        yield act


@asynccontextmanager
async def open_results(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[ReadResult | None]:
    """폰에 맡긴 일의 결과를 읽는 함수. 주소나 비밀값이 없으면 None이다."""
    secret = settings.ai_action_token
    if not settings.server_base_url or not secret:
        yield None
        return
    base = settings.server_base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {secret.get_secret_value()}"}
    async with httpx.AsyncClient(timeout=ACT_SECONDS, headers=headers, transport=transport) as http:

        async def read(sid: str, action_id: int) -> ActionResult | None:
            url = f"{base}/internal/ai-calls/{quote(sid, safe='')}/actions/{action_id}"
            for _ in range(2):
                began = time.perf_counter()
                try:
                    async with asyncio.timeout(ACT_SECONDS):
                        response = await http.get(url)
                    response.raise_for_status()
                    result = ActionResult.model_validate_json(response.content)
                except Exception as e:  # noqa: BLE001 - 무엇이 실패하든 통화는 이어진다
                    code = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else 0
                    _log(began, [("폰결과", f"HTTP {code}" if code else type(e).__name__)])
                    if 400 <= code < 500:
                        return None
                else:
                    _log(began, [(result.kind, result.status)])
                    return result
            return None

        yield read


def _log(began: float, outcomes: Sequence[tuple[str, str]]) -> None:
    ms = round((time.perf_counter() - began) * 1000)
    logger.info("통화 명령 %dms %s", ms, " ".join(f"{k}={s}" for k, s in outcomes))


_NAME = re.compile(r"'([^']+)'")
_CLOCK = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def names(result: ActionResult) -> list[str]:
    """결과가 말하는 일이나 물건의 이름. server는 이름을 작은따옴표로 감싼다."""
    return [
        n for n in (clean_user_text(n, max_length=100) for n in _NAME.findall(result.text)) if n
    ]


def readable(text: str) -> str:
    """server 글의 15:00~16:00을 소리 내어 읽을 말로 바꾼다."""

    def spoken(m: re.Match[str]) -> str:
        hour, minute = int(m[1]), int(m[2])
        half = "오전" if hour < 12 else "저녁" if 18 <= hour < 22 else "오후"
        return f"{half} {hour % 12 or 12}시" + (f" {minute}분" if minute else "")

    text = re.sub(rf"({_CLOCK.pattern})\s*~\s*({_CLOCK.pattern})", r"\1부터 \4까지", text)
    return _CLOCK.sub(spoken, text)


# 따옴표 없이 적은 장소: "장소: 강남역"
_PLACE = re.compile(r"장소(?:는|:)\s*([^(),.]+?)\s*(?:이에요|예요|[(),.]|$)")


def _flat(text: str) -> str:
    return "".join(text.split()).casefold()


def tells(
    answer: str, results: Sequence[ActionResult], now: dt.datetime, *, truncated: bool = False
) -> bool:
    """답이 결과와 어긋나지 않고, 한 일과 물어볼 일의 이름, 날짜, 시각, 장소를 모두 말하는지. 반복은
    요일이나 며칠마다인지를 말하면 되고, 다음 예정일은 말하지 않아도 된다.

    통화는 잘못 알아들을 수 있다. 사용자가 듣고 바로잡을 수 있게 빠진 것이 있어도 False다. 견줄 수
    없는 글(날짜가 둘)도 False라 고정 문장을 쓴다.
    """
    today = now.date()
    if not agrees(answer, results, today, truncated=truncated):
        return False
    said = answer
    checked = [r for r in results if r.status in ("DONE", "NEEDS_CONFIRM")]
    for name in (n for r in checked for n in names(r)):
        if _flat(name) not in _flat(answer):
            return False
        said = said.replace(name, " ")
    for r in checked:
        text = _NAME.sub(" ", r.text)
        if any(_flat(place) not in _flat(answer) for place in _PLACE.findall(text)):
            return False
        weekly = frozenset().union(*weekly_runs(text))
        if not weekly <= named_days(said):
            return False
        repeats = weekly or (every(text) and every(text) == every(said))
        try:
            on = day(without_weekly(text), today, "find")
            told = day(without_weekly(said), today, "find")
            if on and told != on and not (repeats and told is None):
                return False
        except Unclear:
            return False
        if (at := clock(text)) and clock(said) != at:
            return False
        if not names(r) and not set(re.findall(r"\d+", text)) <= set(re.findall(r"\d+", said)):
            return False
    return True
