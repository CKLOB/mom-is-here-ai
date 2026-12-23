"""OpenGateway 임베딩 (#168). 실제 API는 부르지 않는다."""

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import ProblemError
from app.knowledge.embedding import get_embedder, get_next_embedder

MODEL = "sionic-ai/comsat-embed-ko-8b-preview"
SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("service"),
    ai_hub_api_key=SecretStr("hub"),
    opengateway_api_key=SecretStr("gate"),
    embedding_provider="opengateway",
    embedding_model=MODEL,
    embedding_dimensions=2,
)


def answer(request: httpx.Request) -> httpx.Response:
    """입력 번호를 벡터에 담아 순서를 뒤집어 돌려준다."""
    texts = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(texts)]
    return httpx.Response(200, json={"data": data[::-1]})


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    return serve(monkeypatch, answer)


def serve(monkeypatch: pytest.MonkeyPatch, respond: Any) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response: httpx.Response = respond(request)
        return response

    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handle), **kwargs)
    )
    return requests


@pytest.mark.parametrize("input_type", ["query", "document"])
def test_sends_documented_request(sent: list[httpx.Request], input_type: Any) -> None:
    assert get_embedder(SETTINGS)(["가", "나나"], input_type) == [[1.0, 1.0], [2.0, 1.0]]

    [request] = sent
    assert str(request.url) == "https://apis.opengateway.ai/v1/embeddings"
    assert request.headers["authorization"] == "Bearer gate"
    assert json.loads(request.content) == {
        "model": MODEL,
        "input": ["가", "나나"],
        "dimensions": 2,
        "extra": {"input_type": input_type},
    }


def test_splits_batches_of_128_in_order(sent: list[httpx.Request]) -> None:
    texts = ["a" * (n + 1) for n in range(300)]

    vectors = get_embedder(SETTINGS)(texts, "document")

    assert [len(json.loads(r.content)["input"]) for r in sent] == [128, 128, 44]
    assert [v[0] for v in vectors] == [float(n + 1) for n in range(300)]


def test_cuts_long_input_below_the_token_limit(sent: list[httpx.Request]) -> None:
    get_embedder(SETTINGS)(["된장" * 5000, "짧다"], "document")

    long, short = json.loads(sent[0].content)["input"]
    # 토큰 하나는 1바이트 이상이라 바이트 수가 한도보다 작으면 토큰 수도 작다
    assert 7_900 < len(long.encode()) < 8_192
    assert set(long) == {"된", "장"} and short == "짧다"


def test_no_balance_is_not_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = serve(monkeypatch, lambda _: httpx.Response(402, json={"error": {"code": "x"}}))

    with pytest.raises(ProblemError) as error:
        get_embedder(SETTINGS)(["글"], "query")

    assert (error.value.code, error.value.retryable) == ("UPSTREAM_QUOTA_EXHAUSTED", False)
    assert len(sent) == 1


def test_wrong_dimensions_are_rejected(sent: list[httpx.Request]) -> None:
    settings = SETTINGS.model_copy(update={"embedding_dimensions": 3})

    with pytest.raises(ProblemError) as error:
        get_embedder(settings)(["글"], "query")

    assert error.value.code == "UPSTREAM_INVALID_RESPONSE"


def test_next_embedder_is_off_by_default_and_uses_its_own_model(sent: list[httpx.Request]) -> None:
    assert get_next_embedder(SETTINGS) is None

    # 전환한 뒤에는 옛 모델이 '다음 모델' 자리에 온다 (되돌리기용)
    embed = get_next_embedder(
        SETTINGS.model_copy(
            update={
                "embedding_next_provider": "ai_hub",
                "embedding_next_model": "embeddinggemma-2",
                "embedding_next_dimensions": 2,
            }
        )
    )
    assert embed is not None
    embed(["글"], "document")

    assert sent[0].url.host == "jeb.https.gsmsv.site"
    assert json.loads(sent[0].content) == {"model": "embeddinggemma-2", "input": ["글"]}
