import json
import logging
import threading
import time
from collections.abc import Callable, Iterator

import httpx
import pytest
from pydantic import SecretStr

from app import ai_hub
from app.actions import judge
from app.calls import turn_end
from app.config import Settings

SETTINGS = Settings(service_token=SecretStr("token"), opengateway_api_key=SecretStr("secret-key"))
SAID = "세제 거의 다 썼네 장바구니행"


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., list[httpx.Request]]]:
    """OpenGateway 대신 답하는 공유 연결. 받은 요청들을 돌려준다."""
    released = threading.Event()

    def start(
        probability: float = 0.9, *, status: int = 200, stuck: bool = False
    ) -> list[httpx.Request]:
        requests: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if stuck:
                released.wait(5)
            answer = {"answers": {judge.IS_ORDER.name: {"noul": probability}}}
            return httpx.Response(status, json=answer)

        client = httpx.Client(transport=httpx.MockTransport(handle))
        monkeypatch.setattr(ai_hub, "_shared", client)
        return requests

    yield start
    released.set()


def test_asks_only_about_this_message(serve: Callable[..., list[httpx.Request]]) -> None:
    requests = serve(0.42)

    assert judge.probability(SETTINGS, SAID) == 0.42

    [request] = requests
    body = json.loads(request.content)
    assert str(request.url) == turn_end.URL and body["model"] == turn_end.MODEL
    assert body["state"] == {"user_so_far": SAID}
    assert request.headers["authorization"] == "Bearer secret-key"


def test_threshold_leans_toward_asking_the_model(
    serve: Callable[..., list[httpx.Request]],
) -> None:
    is_order = judge.order_judge(SETTINGS)
    assert is_order is not None

    serve(judge.THRESHOLD)
    assert is_order(SAID)
    serve(judge.THRESHOLD - 0.01)
    assert not is_order(SAID)
    # 놓침이 없던 가장 높은 값(0.3)에서 같은 말이 0.28~0.58로 흔들렸다
    assert judge.THRESHOLD == 0.2


def test_changed_plan_is_news_not_an_order() -> None:
    assert "plan changed" not in str(judge.IS_ORDER)


def test_no_key_means_rules_only() -> None:
    assert (
        judge.order_judge(Settings(service_token=SecretStr("token"), opengateway_api_key=None))
        is None
    )


def test_failure_follows_the_rules_without_leaking(
    serve: Callable[..., list[httpx.Request]], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    is_order = judge.order_judge(SETTINGS)
    assert is_order is not None

    serve(status=500)
    assert not is_order(SAID)
    serve(1.5)
    assert not is_order(SAID)

    assert "HTTP 500" in caplog.text
    assert SAID not in caplog.text and "secret-key" not in caplog.text


def test_slow_answer_is_not_waited_for(serve: Callable[..., list[httpx.Request]]) -> None:
    serve(stuck=True)

    started = time.monotonic()

    assert judge.probability(SETTINGS, SAID, wait=0.05) is None
    assert time.monotonic() - started < 1
    assert judge.WAIT_SECONDS == 0.3
