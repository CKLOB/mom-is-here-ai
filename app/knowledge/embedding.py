"""임베딩 호출은 이 모듈 하나에만 둔다 (ADR 0001). 테스트는 get_embedder를 가짜로 바꾼다."""

from collections.abc import Callable
from typing import Annotated, Literal

import voyageai.error
from fastapi import Depends
from voyageai.client import Client

from app.config import Settings, SettingsDep
from app.errors import ProblemError

EmbedInput = Literal["document", "query"]
Embed = Callable[[list[str], EmbedInput], list[list[float]]]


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
    return voyage_embedder(settings)


EmbedderDep = Annotated[Embed, Depends(get_embedder)]
