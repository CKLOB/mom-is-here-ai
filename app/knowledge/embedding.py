"""임베딩 호출은 이 모듈 하나에만 둔다 (ADR 0001). 테스트는 get_embedder를 가짜로 바꾼다."""

import logging
import time
from collections.abc import Callable
from typing import Annotated, Literal

import httpx
import voyageai.error
from fastapi import Depends
from voyageai.client import Client

from app.ai_hub import http_client, request_id
from app.config import Settings, SettingsDep
from app.errors import ProblemError

EmbedInput = Literal["document", "query"]
Embed = Callable[[list[str], EmbedInput], list[list[float]]]
logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False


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
    return (
        ai_hub_embedder(settings)
        if settings.embedding_provider == "ai_hub"
        else voyage_embedder(settings)
    )


def ai_hub_embedder(settings: Settings) -> Embed:
    key = settings.ai_hub_api_key
    if not key:
        raise ValueError("AI_HUB_API_KEY is required")

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        if not texts:
            return []
        try:
            with http_client() as client:
                for attempt in range(2):
                    started = time.monotonic()
                    response = client.post(
                        f"{settings.ai_hub_base_url.rstrip('/')}/embeddings",
                        headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                        json={"model": settings.embedding_model, "input": texts},
                        timeout=20,
                    )
                    logger.info(
                        "AI Hub embedding status=%s model=%s count=%d "
                        "duration_ms=%d request_id=%s upstream_request_id=%s",
                        response.status_code,
                        settings.embedding_model,
                        len(texts),
                        int((time.monotonic() - started) * 1000),
                        request_id.get(),
                        response.headers.get("x-request-id", ""),
                    )
                    if (
                        response.status_code == 429
                        and attempt == 0
                        and not any(
                            word in response.text.lower() for word in ("quota", "daily", "credit")
                        )
                    ):
                        time.sleep(0.5)
                        continue
                    break
                response.raise_for_status()
                try:
                    rows = sorted(response.json()["data"], key=lambda row: row["index"])
                    vectors = [[float(x) for x in row["embedding"]] for row in rows]
                    if len(vectors) != len(texts) or any(
                        len(v) != settings.embedding_dimensions for v in vectors
                    ):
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
            quota = e.response.status_code == 429 and any(
                word in e.response.text.lower() for word in ("quota", "daily", "credit")
            )
            raise ProblemError(
                503,
                "UPSTREAM_QUOTA_EXHAUSTED" if quota else "UPSTREAM_UNAVAILABLE",
                "Embedding provider rejected request",
                retryable=e.response.status_code == 429 and not quota,
            ) from e

    return embed


EmbedderDep = Annotated[Embed, Depends(get_embedder)]
