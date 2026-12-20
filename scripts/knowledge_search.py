"""evals.retrieval에 넘길 검색 함수. 색인된 DB와 Voyage API를 그대로 쓴다.

실행: uv run python -m evals.retrieval scripts.knowledge_search:chunk_ids
"""

import psycopg

from app.config import get_settings
from app.knowledge.embedding import ai_hub_embedder, voyage_embedder
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest
from app.knowledge.service import search


def hits(query: str, limit: int = 5) -> list[KnowledgeHit]:
    settings = get_settings()
    req = KnowledgeSearchRequest(query=query, limit=limit)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        embedder = (
            ai_hub_embedder(settings)
            if settings.embedding_provider == "ai_hub"
            else voyage_embedder(settings)
        )
        return search(conn, req, embedder, settings.embedding_model)


def chunk_ids(query: str) -> list[str]:
    return [h.id for h in hits(query)]
