"""규칙이 명령이 아니라고 한 말이 정말 아닌지 jev-omni(OpenGateway)에 묻는다 (#225).

이번 말만 보낸다. 요청과 응답 형식은 통화의 판단(app.calls.turn_end)과 같이 쓴다. 전사와 키는 로그에
남기지 않는다. 문턱값을 고르는 법: docs/bench/action-plan.md
"""

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from app import ai_hub
from app.actions.groups import NO_GROUPS, Groups, english_names
from app.calls import turn_end
from app.config import Settings

logger = logging.getLogger(__name__)

# 이번 말 → 명령일 수 있으면 True, 아니면 False. 늦거나 실패하면 예외 없이 None이라 규칙의 결정대로
# 한다
IsOrder = Callable[[str], bool | None]

# 문구를 바꾸면 evals/action_plan.py --judge로 다시 잰다
IS_ORDER = turn_end.Question(
    "is_order",
    "`user_so_far` is one message a user typed or said to a home-life assistant app, in Korean, "
    "English, or Japanese. It may be casual, incomplete, or a speech transcript with errors. The "
    "app keeps the user's calendar events, to-dos, shopping list, and items at home. Is the user "
    "telling the app to change any of these, or reporting that something on them is done?",
    "At least part of the message asks, even indirectly or in a fragment, to add, move, change, "
    "postpone, check off, delete, or undo an event, to-do, shopping item, or item at home, or "
    "reports that a chore or errand is finished or something was bought",
    "The message only asks a question, asks for advice or information, shares feelings or small "
    "talk, or repeats what someone else said, and nothing in the app would change",
)


def question(groups: Groups = NO_GROUPS) -> turn_end.Question:
    """켠 묶음까지 묻는 말 (#237). 묶음을 켜면 문턱값을 그 묶음으로 다시 잰다."""
    if not groups:
        return IS_ORDER
    names = english_names(groups)
    return turn_end.Question(
        IS_ORDER.name,
        IS_ORDER.instructions.replace("items at home.", f"items at home, and also {names}."),
        f"{IS_ORDER.true}. Asking the app to post, save, send, pay, or edit any of the listed "
        "things also counts",
        IS_ORDER.false,
    )


# 놓치지 않는 쪽으로 낮게 둔다. 잘못 넘긴 말은 plan 모델이 다시 거른다. 0.2에서는 처음 보는
# 명령 44개 가운데 4개를 놓쳤고 0.1은 두 번 모두 놓치지 않았다 (docs/bench/action-plan.md)
THRESHOLD = 0.1
# 넘으면 규칙대로 한다. 같은 모델의 말 끝 판단은 운영에서 p50 109ms, p95 124ms였다
WAIT_SECONDS = 0.3
# 기다리기를 그만둔 요청도 여기까지는 둔다. 중간에 끊으면 연결이 닫혀 다음 판단도 늦어진다
_REQUEST_SECONDS = 3.0
# ponytail: 한꺼번에 8개까지 묻는다. 더 몰리면 자리를 기다리다 규칙대로 한다. 로그에 timeout이
# 자주 보이면 늘린다
_POOL = ThreadPoolExecutor(8, thread_name_prefix="order-judge")


def _request(key: str, message: str, asked: turn_end.Question) -> float | str:
    with ai_hub.http_client() as http:
        return turn_end.ask(http, key, message, asked, _REQUEST_SECONDS)


def probability(
    settings: Settings,
    message: str,
    wait: float = WAIT_SECONDS,
    asked: turn_end.Question | None = None,
) -> float | None:
    """앱을 바꾸라는 말일 확률. asked가 있으면 그 물음의 확률이다. 키가 없거나 늦거나 실패하면
    None이다."""
    if not settings.opengateway_api_key:
        return None
    started = time.perf_counter()
    key = settings.opengateway_api_key.get_secret_value()
    asked = asked or question(settings.action_groups)
    request = _POOL.submit(_request, key, message, asked)
    try:
        result = request.result(wait)
    except FutureTimeout:
        # 아직 시작하지 않았으면 보내지 않는다
        request.cancel()
        result = "timeout"
    ms = round((time.perf_counter() - started) * 1000)
    name = "명령" if asked.name == IS_ORDER.name else asked.name
    if isinstance(result, str):
        logger.warning("%s 판단 실패 %dms %s", name, ms, result)
        return None
    logger.info("%s 판단 %dms p=%.3f", name, ms, result)
    return result


def order_judge(settings: Settings) -> IsOrder | None:
    """plan에 넘길 판단. 키가 없으면 None이라 규칙만 쓴다."""
    if not settings.opengateway_api_key:
        return None

    def is_order(message: str) -> bool | None:
        p = probability(settings, message)
        return None if p is None else p >= THRESHOLD

    return is_order
