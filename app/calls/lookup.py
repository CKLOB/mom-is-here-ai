"""통화 중에 이번 말이 물은 앱의 기록을 server에서 찾는다 (#241).

계약은 server의 docs/adr/0028-ask-app-records.md다. 로그에는 찾았는지와 걸린 시간만 남긴다. 주소에는
통화 ID가, 오류 메시지에는 주소나 기록이 섞일 수 있어 오류는 종류만 적는다.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from urllib.parse import quote

import httpx

from app.config import Settings
from app.life import LifeLookup
from app.schemas import CamelModel

logger = logging.getLogger(__name__)

# (통화 ID, 이번 말, 앞말) → 찾은 기록. 찾을 것이 없거나 실패하면 None이다. 예외를 던지지 않는다
LookUp = Callable[[str, str, str | None], Awaitable[LifeLookup | None]]

# 답의 첫 소리가 이만큼까지 늦어질 수 있어 짧게 두고 다시 보내지 않는다
LOOKUP_SECONDS = 1.0
# server가 받는 말의 길이
_MAX_QUESTION = 1000


class _Found(CamelModel):
    lookup: LifeLookup | None = None


@asynccontextmanager
async def open_lookup(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[LookUp | None]:
    """통화 하나가 쓰는 찾기 함수. 주소나 비밀값이 없으면 None이다."""
    secret = settings.ai_action_token
    if not settings.server_base_url or not secret:
        yield None
        return
    base = settings.server_base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {secret.get_secret_value()}"}
    async with httpx.AsyncClient(
        timeout=LOOKUP_SECONDS, headers=headers, transport=transport
    ) as http:

        async def look_up(sid: str, question: str, previous: str | None) -> LifeLookup | None:
            body = {"question": question[-_MAX_QUESTION:]}
            if previous:
                body["previousQuestion"] = previous[-_MAX_QUESTION:]
            began = time.perf_counter()
            found = None
            try:
                async with asyncio.timeout(LOOKUP_SECONDS):
                    response = await http.post(
                        f"{base}/internal/ai-calls/{quote(sid, safe='')}/lookup", json=body
                    )
                response.raise_for_status()
                found = _Found.model_validate_json(response.content).lookup
                outcome = "찾음" if found else "없음"
            except httpx.HTTPStatusError as e:
                outcome = f"HTTP {e.response.status_code}"
            except Exception as e:  # noqa: BLE001 - 무엇이 실패하든 찾은 것 없이 답한다
                outcome = type(e).__name__
            ms = round((time.perf_counter() - began) * 1000)
            logger.info("통화 기록 찾기 %dms %s", ms, outcome)
            return found

        yield look_up
