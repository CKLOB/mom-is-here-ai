"""임베딩 호출은 이 모듈 하나에만 둔다 (ADR 0001). 테스트는 get_embedder를 가짜로 바꾼다."""

import logging
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal

import httpx
import voyageai.error
from fastapi import Depends
from pydantic import SecretStr
from voyageai.client import Client

from app.ai_hub import http_client, request_id
from app.config import Settings, SettingsDep
from app.errors import ProblemError
from app.privacy import redact

EmbedInput = Literal["document", "query"]
Embed = Callable[[list[str], EmbedInput], list[list[float]]]
logger = logging.getLogger(__name__)


def create_voyage_embedder(model: str, api_key: str | None = None) -> Embed:
    client = Client(api_key=api_key, max_retries=2)

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        try:
            result = client.embed(texts, model=model, input_type=input_type)
        except voyageai.error.VoyageError as e:
            raise ProblemError(
                503, "UPSTREAM_UNAVAILABLE", "임베딩 제공자 호출에 실패했습니다.", retryable=True
            ) from e
        return [[float(x) for x in v] for v in result.embeddings]

    return embed


def voyage_embedder(settings: Settings) -> Embed:
    key = settings.voyage_api_key
    return create_voyage_embedder(settings.embedding_model, key.get_secret_value() if key else None)


def get_embedder(settings: SettingsDep) -> Embed:
    """개인정보를 가리고 임베딩한다 (#257). 저장하는 글은 그대로다."""
    embed = _embedder(settings)
    return lambda texts, input_type: embed([redact(t) for t in texts], input_type)


def _embedder(settings: Settings) -> Embed:
    match settings.embedding_provider:
        case "ai_hub":
            return ai_hub_embedder(settings)
        case "opengateway":
            return opengateway_embedder(settings)
        case "voyage":
            return voyage_embedder(settings)


def get_next_embedder(settings: SettingsDep) -> Embed | None:
    """옮길 모델의 임베딩 함수. EMBEDDING_NEXT_MODEL이 비어 있으면 None이다 (#168)."""
    if not settings.embedding_next_model:
        return None
    return get_embedder(
        settings.model_copy(
            update={
                "embedding_provider": settings.embedding_next_provider,
                "embedding_model": settings.embedding_next_model,
                "embedding_dimensions": settings.embedding_next_dimensions,
            }
        )
    )


def ai_hub_embedder(settings: Settings) -> Embed:
    key = settings.ai_hub_api_key
    if not key:
        raise ValueError("AI_HUB_API_KEY is required")
    url = f"{settings.ai_hub_base_url.rstrip('/')}/embeddings"

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        body = {"model": settings.embedding_model, "input": texts}
        return _request("AI Hub", url, key, body, settings.embedding_dimensions)

    return embed


# https://opengateway.ai/docs/reference/endpoints/embeddings (2026-12-23 확인)
_OPENGATEWAY_URL = "https://apis.opengateway.ai/v1/embeddings"
OPENGATEWAY_BATCH = 128
# 입력 하나의 한도는 8,192토큰이고 넘으면 묶음 전체가 400이다. 토크나이저가 없어 바이트로 자른다.
# 토큰 하나는 1바이트 이상이라 한도를 넘지 않는다. 192는 검색어 앞에 붙는 지시문 몫이다
# ponytail: 한글은 약 2,600자에서 잘려 긴 레시피의 뒷단계는 검색에 덜 걸린다(저장된 글은 그대로다).
# 문제가 되면 토크나이저로 세거나 나눠 임베딩한다
_OPENGATEWAY_MAX_BYTES = 8_000


def opengateway_embedder(settings: Settings) -> Embed:
    key = settings.opengateway_api_key
    if not key:
        raise ValueError("OPENGATEWAY_API_KEY is required")

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        inputs = [t.encode()[:_OPENGATEWAY_MAX_BYTES].decode(errors="ignore") for t in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), OPENGATEWAY_BATCH):
            body = {
                "model": settings.embedding_model,
                "input": inputs[start : start + OPENGATEWAY_BATCH],
                "dimensions": settings.embedding_dimensions,
                # 검색어에 query를 빠뜨리면 오류 없이 검색 품질만 떨어진다
                "extra": {"input_type": input_type},
            }
            vectors += _request(
                "OpenGateway", _OPENGATEWAY_URL, key, body, settings.embedding_dimensions
            )
        return vectors

    return embed


def _quota(response: httpx.Response) -> bool:
    # OpenGateway는 선불 잔액이 없으면 402다
    return response.status_code == 402 or (
        response.status_code == 429
        and any(word in response.text.lower() for word in ("quota", "daily", "credit"))
    )


def _request(
    name: str, url: str, key: SecretStr, body: dict[str, Any], dimensions: int
) -> list[list[float]]:
    texts = body["input"]
    if not texts:
        return []
    try:
        with http_client() as client:
            for attempt in range(2):
                started = time.monotonic()
                response = client.post(
                    url,
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json=body,
                    timeout=20,
                )
                logger.info(
                    "%s embedding status=%s model=%s count=%d "
                    "duration_ms=%d request_id=%s upstream_request_id=%s",
                    name,
                    response.status_code,
                    body["model"],
                    len(texts),
                    int((time.monotonic() - started) * 1000),
                    request_id.get(),
                    response.headers.get("x-request-id", ""),
                )
                if response.status_code == 429 and attempt == 0 and not _quota(response):
                    time.sleep(0.5)
                    continue
                break
            response.raise_for_status()
            try:
                rows = sorted(response.json()["data"], key=lambda row: row["index"])
                vectors = [[float(x) for x in row["embedding"]] for row in rows]
                if len(vectors) != len(texts) or any(len(v) != dimensions for v in vectors):
                    raise ValueError("unexpected vector count or dimensions")
                return vectors
            except (ValueError, KeyError, TypeError) as e:
                raise ProblemError(
                    502, "UPSTREAM_INVALID_RESPONSE", "Invalid embedding response"
                ) from e
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise ProblemError(
            503, "UPSTREAM_UNAVAILABLE", "Embedding provider unavailable", retryable=True
        ) from e
    except httpx.HTTPStatusError as e:
        quota = _quota(e.response)
        raise ProblemError(
            503,
            "UPSTREAM_QUOTA_EXHAUSTED" if quota else "UPSTREAM_UNAVAILABLE",
            "Embedding provider rejected request",
            retryable=e.response.status_code == 429 and not quota,
        ) from e


EmbedderDep = Annotated[Embed, Depends(get_embedder)]
NextEmbedderDep = Annotated[Embed | None, Depends(get_next_embedder)]
