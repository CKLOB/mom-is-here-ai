"""knowledge/*.md를 청크로 나눠 임베딩하고 pgvector에 upsert한다. 다시 돌려도 결과가 같다."""

from pathlib import Path

import psycopg

from app.config import get_settings
from app.knowledge.embedding import ai_hub_embedder, voyage_embedder
from app.knowledge.service import ensure_schema, ingest
from app.knowledge.sources import load_sources

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def main() -> None:
    settings = get_settings()
    chunks = load_sources(KNOWLEDGE_DIR)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        ensure_schema(conn)
        embedder = (
            ai_hub_embedder(settings)
            if settings.embedding_provider == "ai_hub"
            else voyage_embedder(settings)
        )
        ingest(conn, chunks, embedder, settings.embedding_model)
    print(f"{len(chunks)}개 청크를 {settings.embedding_model} 모델로 색인했습니다.")


if __name__ == "__main__":
    main()
