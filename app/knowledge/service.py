"""공통 지식 청크의 색인과 검색. pgvector를 plain SQL로 쓴다."""

import json

import psycopg

from app.knowledge.embedding import Embed
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest
from app.knowledge.sources import Chunk

# ponytail: 벡터 차원을 고정하지 않아 모델을 바꿔도 마이그레이션이 없다. 대신 ANN 인덱스가 없어
# 전수 비교한다. 청크가 수만 건을 넘으면 차원을 고정하고 HNSW 인덱스를 만든다
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id text NOT NULL,
    embedding_model text NOT NULL,
    title text NOT NULL,
    category text NOT NULL,
    content text NOT NULL,
    source_name text NOT NULL,
    source_url text NOT NULL,
    checked_at date NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (id, embedding_model)
);
"""

UPSERT = """
INSERT INTO knowledge_chunks
    (id, embedding_model, title, category, content, source_name, source_url, checked_at, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (id, embedding_model) DO UPDATE SET
    title = EXCLUDED.title, category = EXCLUDED.category, content = EXCLUDED.content,
    source_name = EXCLUDED.source_name, source_url = EXCLUDED.source_url,
    checked_at = EXCLUDED.checked_at, embedding = EXCLUDED.embedding
"""

SEARCH = """
SELECT id, title, category, content, source_name, source_url, checked_at,
       1 - (embedding <=> %(v)s::vector) AS score
FROM knowledge_chunks
WHERE embedding_model = %(model)s AND (%(category)s::text IS NULL OR category = %(category)s)
ORDER BY embedding <=> %(v)s::vector
LIMIT %(limit)s
"""


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def ingest(conn: psycopg.Connection, chunks: list[Chunk], embed: Embed, model: str) -> None:
    """청크 id로 upsert하고, 원본에서 사라진 청크는 지운다. 다시 돌려도 결과가 같다."""
    # ponytail: 한 번에 임베딩한다. 청크가 Voyage 배치 한도(1000건)를 넘으면 나눠 보낸다
    vectors = embed([f"{c.title}\n{c.content}" for c in chunks], "document") if chunks else []
    with conn.cursor() as cur:
        cur.executemany(
            UPSERT,
            [
                (
                    c.id,
                    model,
                    c.title,
                    c.category,
                    c.content,
                    c.source_name,
                    c.source_url,
                    c.checked_at,
                    json.dumps(v),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        cur.execute(
            "DELETE FROM knowledge_chunks WHERE embedding_model = %s AND id <> ALL(%s)",
            (model, [c.id for c in chunks]),
        )


def search(
    conn: psycopg.Connection, req: KnowledgeSearchRequest, embed: Embed, model: str
) -> list[KnowledgeHit]:
    [vector] = embed([req.query], "query")
    params = {"v": json.dumps(vector), "model": model, "category": req.category, "limit": req.limit}
    rows = conn.execute(SEARCH, params).fetchall()
    return [
        KnowledgeHit(
            id=r[0],
            title=r[1],
            category=r[2],
            content=r[3],
            source_name=r[4],
            source_url=r[5],
            checked_at=r[6],
            score=r[7],
        )
        for r in rows
    ]
