"""공통 지식 청크와 가족 지식의 색인과 검색. pgvector를 plain SQL로 쓴다."""

import json

import psycopg

from app.knowledge.embedding import Embed
from app.knowledge.schemas import (
    FamilyItem,
    FamilyKnowledgeHit,
    FamilyRecipe,
    Ingredient,
    KnowledgeHit,
    KnowledgeSearchRequest,
    SearchHit,
)
from app.knowledge.sources import Chunk, chunk_text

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
-- 가족 지식은 server 원본의 파생물이다 (ADR 0002 §3). 항목마다 현재 임베딩 모델 벡터 하나만 둔다.
-- 임베딩 모델을 바꾸면 server가 가족 지식을 다시 upsert해야 검색된다
CREATE TABLE IF NOT EXISTS family_knowledge_items (
    family_id text NOT NULL,
    item_id text NOT NULL,
    embedding_model text NOT NULL,
    kind text NOT NULL,
    title text NOT NULL,
    content text NOT NULL,
    ingredients jsonb NOT NULL,
    steps jsonb NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (family_id, item_id)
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


FAMILY_UPSERT = """
INSERT INTO family_knowledge_items
    (family_id, item_id, embedding_model, kind, title, content, ingredients, steps, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::vector)
ON CONFLICT (family_id, item_id) DO UPDATE SET
    embedding_model = EXCLUDED.embedding_model, kind = EXCLUDED.kind, title = EXCLUDED.title,
    content = EXCLUDED.content, ingredients = EXCLUDED.ingredients, steps = EXCLUDED.steps,
    embedding = EXCLUDED.embedding
"""

FAMILY_SEARCH = """
SELECT item_id, kind, title, content, ingredients, steps,
       1 - (embedding <=> %(v)s::vector) AS score
FROM family_knowledge_items
WHERE family_id = %(family)s AND embedding_model = %(model)s
ORDER BY embedding <=> %(v)s::vector
LIMIT %(limit)s
"""


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def ingest(conn: psycopg.Connection, chunks: list[Chunk], embed: Embed, model: str) -> None:
    """청크 id로 upsert하고, 원본에서 사라진 청크는 지운다. 다시 돌려도 결과가 같다."""
    # ponytail: 한 번에 임베딩한다. 청크가 Voyage 배치 한도(1000건)를 넘으면 나눠 보낸다
    vectors = embed([chunk_text(c) for c in chunks], "document") if chunks else []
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


def upsert_family_item(
    conn: psycopg.Connection,
    family_id: str,
    item_id: str,
    item: FamilyItem,
    embed: Embed,
    model: str,
) -> None:
    recipe = item if isinstance(item, FamilyRecipe) else None
    ingredients = [i.model_dump() for i in recipe.ingredients] if recipe else []
    steps = recipe.steps if recipe else []
    # 재료 이름도 임베딩해 "두부 요리"처럼 재료로 찾아도 걸리게 한다
    text = "\n".join([item.title, item.content, *(i["name"] for i in ingredients), *steps])
    [vector] = embed([text], "document")
    conn.execute(
        FAMILY_UPSERT,
        (
            family_id,
            item_id,
            model,
            item.kind,
            item.title,
            item.content,
            json.dumps(ingredients, ensure_ascii=False),
            json.dumps(steps, ensure_ascii=False),
            json.dumps(vector),
        ),
    )
    conn.commit()


def delete_family_item(conn: psycopg.Connection, family_id: str, item_id: str) -> None:
    conn.execute(
        "DELETE FROM family_knowledge_items WHERE family_id = %s AND item_id = %s",
        (family_id, item_id),
    )
    # 동의 철회 삭제는 응답 전에 확정해야 한다 (ADR 0002 §3). 연결 종료 시 커밋에 맡기지 않는다
    conn.commit()


def delete_family(conn: psycopg.Connection, family_id: str) -> None:
    conn.execute("DELETE FROM family_knowledge_items WHERE family_id = %s", (family_id,))
    conn.commit()


def search(
    conn: psycopg.Connection, req: KnowledgeSearchRequest, embed: Embed, model: str
) -> list[KnowledgeHit]:
    """공통 지식만 찾는다. req.family_id는 보지 않는다."""
    [vector] = embed([req.query], "query")
    return _search_common(conn, req, json.dumps(vector), model)


def search_with_family(
    conn: psycopg.Connection, req: KnowledgeSearchRequest, embed: Embed, model: str
) -> list[SearchHit]:
    """가족 지식을 먼저, 공통 지식을 뒤에 두고 limit만큼 자른다. familyId가 없으면 공통 지식만."""
    [vector] = embed([req.query], "query")
    v = json.dumps(vector)
    family: list[SearchHit] = []
    if req.family_id is not None:
        params = {"v": v, "family": req.family_id, "model": model, "limit": req.limit}
        family = [
            FamilyKnowledgeHit(
                id=r[0],
                kind=r[1],
                title=r[2],
                content=r[3],
                ingredients=[Ingredient.model_validate(i) for i in r[4]],
                steps=r[5],
                score=r[6],
            )
            for r in conn.execute(FAMILY_SEARCH, params).fetchall()
        ]
    return [*family, *_search_common(conn, req, v, model)][: req.limit]


def _search_common(
    conn: psycopg.Connection, req: KnowledgeSearchRequest, v: str, model: str
) -> list[KnowledgeHit]:
    params = {"v": v, "model": model, "category": req.category, "limit": req.limit}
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
