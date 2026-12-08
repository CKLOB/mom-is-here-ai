"""evals.retrieval에 넘길 검색 함수. 색인된 DB와 Voyage API를 그대로 쓴다.

실행: uv run python -m evals.retrieval scripts.knowledge_search:categories
"""

import psycopg

from app.config import get_settings
from app.knowledge.embedding import voyage_embedder
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest, SearchHit
from app.knowledge.service import search


def hits(query: str, limit: int = 5) -> list[SearchHit]:
    settings = get_settings()
    req = KnowledgeSearchRequest(query=query, limit=limit)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        return search(conn, req, voyage_embedder(settings), settings.embedding_model)


def categories(query: str) -> list[str]:
    return [h.category for h in hits(query) if isinstance(h, KnowledgeHit)]
