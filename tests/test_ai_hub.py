import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app import ai_hub
from app.config import Settings
from app.errors import ProblemError
from app.knowledge.embedding import ai_hub_embedder

SETTINGS = Settings(service_token=SecretStr("service"), ai_hub_api_key=SecretStr("test"))


class Answer(BaseModel):
    text: str


def _client(monkeypatch: pytest.MonkeyPatch, handler: httpx.MockTransport) -> None:
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real(transport=handler, **kwargs))


def test_completion_and_strict_json(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"text":"안녕"}'}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    assert ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert ai_hub.complete_json(
        SETTINGS,
        model="flash-next",
        system="s",
        prompt="p",
        output=Answer,
        max_tokens=50,
        timeout=5,
        image=("image/png", b"PNG"),
    ) == Answer(text="안녕")
    assert "response_format" not in bodies[1]
    assert bodies[1]["messages"][1]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_malformed_json_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _client(
        monkeypatch,
        httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"choices": [{"message": {"content": "```json\n{}\n```"}}]}
            )
        ),
    )
    assert (
        ai_hub.complete_json(
            SETTINGS,
            model="flash-next",
            system="s",
            prompt="p",
            output=Answer,
            max_tokens=50,
            timeout=5,
            image=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "body, retryable", [("daily quota exhausted", False), ("one concurrent request", True)]
)
def test_429_distinguishes_quota(
    monkeypatch: pytest.MonkeyPatch, body: str, retryable: bool
) -> None:
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(429, text=body)))
    with pytest.raises(ProblemError) as error:
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert error.value.retryable is retryable


def test_sync_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    content = 'data: {"choices":[{"delta":{"content":"안녕"}}]}\n\ndata: [DONE]\n\n'
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(200, text=content)))
    assert list(
        ai_hub.stream(SETTINGS, model="flash-next", system="s", messages=[], max_tokens=50)
    ) == ["안녕"]


def test_async_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    content = 'data: {"choices":[{"delta":{"content":"안녕"}}]}\n\ndata: [DONE]\n\n'
    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=content)),
            **kwargs,
        ),
    )

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in ai_hub.astream(
                SETTINGS, model="flash-next", system="s", messages=[], max_tokens=50
            )
        ]

    assert asyncio.run(collect()) == ["안녕"]


def test_embedding_dimensions_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    _client(
        monkeypatch,
        httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})
        ),
    )
    with pytest.raises(ProblemError) as error:
        ai_hub_embedder(SETTINGS)(["synthetic"], "query")
    assert error.value.code == "UPSTREAM_INVALID_RESPONSE"


def test_transient_429_retries_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="one concurrent request")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert (
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
        == "hello"
    )
    assert calls == 2


def test_quota_429_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="daily quota exhausted")

    _client(monkeypatch, httpx.MockTransport(respond))
    with pytest.raises(ProblemError) as error:
        ai_hub.complete(SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50)
    assert error.value.code == "UPSTREAM_QUOTA_EXHAUSTED"
    assert calls == 1


def test_concurrent_completions_use_one_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    maximum = 0
    guard = threading.Lock()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: ai_hub.complete(
                    SETTINGS, model="flash-next", system="s", prompt="p", max_tokens=50
                ),
                range(2),
            )
        )
    assert results == ["hello", "hello"]
    assert maximum == 1


def test_concurrency_limit_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """AI_HUB_MAX_CONCURRENCY를 올리면 그만큼 동시에 들어간다."""
    active = 0
    maximum = 0
    guard = threading.Lock()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    _client(monkeypatch, httpx.MockTransport(respond))
    settings = Settings(
        service_token=SecretStr("service"),
        ai_hub_api_key=SecretStr("test"),
        ai_hub_max_concurrency=2,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: ai_hub.complete(
                    settings, model="flash-next", system="s", prompt="p", max_tokens=50
                ),
                range(2),
            )
        )
    assert results == ["hello", "hello"]
    assert maximum == 2


ANSWERS = [
    ("안녕. 반가워", "안녕. 반가워"),
    ("<think>속마음</think>\n\n답이야", "답이야"),
    ("\n<THINK>속마음</Think> 답이야", "답이야"),
    ("<think>가</think>\n<think>나</think>\nIt's ok", "It's ok"),
    ("먼저.<think>속마음</think> 다음.", "먼저. 다음."),
    ("먼저. <think>속마음</think> 다음.", "먼저. 다음."),
    ("大丈夫。<think>内心 < 3 </thin </think>ゆっくりね", "大丈夫。ゆっくりね"),
    ("먼저. <think>끝나지 않은 속마음 </thin", "먼저. "),
    ("1 < 2, <b>, <thin, <thinking>, <3 <", "1 < 2, <b>, <thin, <thinking>, <3 <"),
    ("<<think>속마음</think>답", "<답"),
]


def _sse(chunks: list[str]) -> str:
    lines = [json.dumps({"choices": [{"delta": {"content": c}}]}) for c in chunks]
    return "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"])


def _streams(monkeypatch: pytest.MonkeyPatch, *answers: list[str]) -> list[httpx.Request]:
    """요청마다 answers를 차례로 스트림한다. 받은 요청 목록을 돌려준다."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=_sse(answers[len(requests) - 1]))

    transport = httpx.MockTransport(respond)
    _client(monkeypatch, transport)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(transport=transport, **kwargs))
    return requests


def _collect(kind: str) -> list[str]:
    if kind == "stream":
        return list(ai_hub.stream(SETTINGS, model="m", system="s", messages=[], max_tokens=50))

    async def collect() -> list[str]:
        chunks = ai_hub.astream(SETTINGS, model="m", system="s", messages=[], max_tokens=50)
        return [chunk async for chunk in chunks]

    return asyncio.run(collect())


@pytest.mark.parametrize(("raw", "answer"), ANSWERS)
def test_think_filter_is_independent_of_chunk_boundaries(raw: str, answer: str) -> None:
    cuts = range(len(raw) + 1)
    splits = [[raw[:i], raw[i:j], raw[j:]] for i in cuts for j in cuts[i:]]
    for chunks in [[raw], list(raw), *splits]:
        think = ai_hub._ThinkFilter()
        assert "".join([*map(think.feed, chunks), think.flush()]) == answer, chunks


def test_think_filter_does_not_delay_plain_answer() -> None:
    think = ai_hub._ThinkFilter()
    assert [think.feed(c) for c in ("안", "녕 <", "3")] == ["안", "녕 ", "<3"]


@pytest.mark.parametrize("kind", ["stream", "astream"])
def test_streams_drop_reasoning_and_log_only_the_fact(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    logs: list[str] = []
    monkeypatch.setattr(ai_hub.logger, "warning", lambda msg, *args: logs.append(msg % args))
    requests = _streams(monkeypatch, ["<th", "ink>속마", "음</thi", "nk>\n", "괜찮아", "?"])
    assert _collect(kind) == ["괜찮아", "?"]
    assert len(requests) == 1
    assert len(logs) == 1
    assert "속마" not in logs[0]


@pytest.mark.parametrize("kind", ["stream", "astream"])
@pytest.mark.parametrize("empty", [["<think>109에 ", "전화하라고"], ["\n"], []])
def test_empty_stream_is_requested_once_more(
    monkeypatch: pytest.MonkeyPatch, kind: str, empty: list[str]
) -> None:
    requests = _streams(monkeypatch, empty, ["109에 전화해"])
    assert _collect(kind) == ["109에 전화해"]
    assert len(requests) == 2


@pytest.mark.parametrize("kind", ["stream", "astream"])
def test_stream_empty_twice_is_retryable_failure(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    requests = _streams(monkeypatch, ["<think>가"], ["<think>나"])
    with pytest.raises(ProblemError) as error:
        _collect(kind)
    assert (error.value.code, error.value.retryable) == ("UPSTREAM_UNAVAILABLE", True)
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        # 닫히지 않은 추론은 스트림과 달리 앞부분까지 버린다
        *[(raw, "" if "끝나지 않은" in raw else answer) for raw, answer in ANSWERS],
        ("여는 태그 없는 속마음</think>\n답이야", "답이야"),
        ("<think>가</think>나</think> 답이야", "답이야"),
        ("<think>끝나지 않은 속마음", ""),
    ],
)
def test_complete_drops_reasoning(monkeypatch: pytest.MonkeyPatch, raw: str, answer: str) -> None:
    payload = {"choices": [{"message": {"content": raw}}]}
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
    assert ai_hub.complete(SETTINGS, model="m", system="s", prompt="p", max_tokens=50) == answer


@pytest.mark.parametrize(
    ("raw", "finish", "answer", "reason"),
    [
        ("냉장고 정리, <think>속마음", {"finish_reason": "stop"}, "", "unclosed_reasoning"),
        ("냉장고 정리, <think>속마음", {}, "", "unclosed_reasoning"),
        ("냉장고 정리,", {"finish_reason": "length"}, "", "length"),
        ("냉장고 정리하자.", {"finish_reason": "stop"}, "냉장고 정리하자.", None),
        ("냉장고 정리하자.", {"finish_reason": None}, "냉장고 정리하자.", None),
        ("냉장고 정리하자.", {}, "냉장고 정리하자.", None),
    ],
)
def test_complete_discards_truncated_answer(
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    finish: dict[str, str | None],
    answer: str,
    reason: str | None,
) -> None:
    logs: list[str] = []
    monkeypatch.setattr(ai_hub.logger, "warning", lambda msg, *args: logs.append(msg % args))
    payload = {"choices": [{"message": {"content": raw}, **finish}]}
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
    assert ai_hub.complete(SETTINGS, model="m", system="s", prompt="p", max_tokens=50) == answer
    assert [log for log in logs if "truncated" in log] == (
        [f"AI Hub truncated answer reason={reason} model=m request_id="] if reason else []
    )
    assert not any("냉장고" in log or "속마음" in log for log in logs)


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        ('{"text":"답"}<think>속마음', Answer(text="답")),
        ('<think>{"text":"속마음"}</think>\n{"text":"답"}', Answer(text="답")),
        ('<think>{"text":"속마음"}', None),
    ],
)
def test_complete_json_drops_reasoning(
    monkeypatch: pytest.MonkeyPatch, raw: str, answer: Answer | None
) -> None:
    payload = {"choices": [{"message": {"content": raw}, "finish_reason": "length"}]}
    _client(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
    result = ai_hub.complete_json(
        SETTINGS,
        model="m",
        system="s",
        prompt="p",
        output=Answer,
        max_tokens=50,
        timeout=5,
        image=None,
    )
    assert result == answer
