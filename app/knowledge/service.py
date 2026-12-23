"""공통 지식 청크와 가족 지식의 색인과 검색. pgvector를 plain SQL로 쓴다."""

import json
import logging
from collections.abc import Sequence
from typing import Any

import psycopg

from app.errors import ProblemError
from app.knowledge.embedding import OPENGATEWAY_BATCH, Embed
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
-- 여러 곳에서 동시에 시작해도 한 번씩 차례로 확인하고 바꾼다
SELECT pg_advisory_xact_lock(hashtextextended('knowledge schema', 0));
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
-- 가족 지식은 server 원본의 파생물이다 (ADR 0002 §3). 항목마다 현재 임베딩 모델의 행 하나를 두고,
-- 모델을 옮기는 동안(EMBEDDING_NEXT_MODEL)만 다음 모델의 행을 함께 둔다 (#168)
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
    PRIMARY KEY (family_id, item_id, embedding_model)
);
-- 기본 키가 (family_id, item_id)이던 테이블의 키만 바꾼다. 행은 그대로 둔다 (#168)
DO $$
DECLARE
    old_key text;
BEGIN
    SELECT conname INTO old_key FROM pg_constraint
    WHERE conrelid = 'family_knowledge_items'::regclass AND contype = 'p'
      AND cardinality(conkey) = 2;
    IF old_key IS NOT NULL THEN
        EXECUTE format(
            'ALTER TABLE family_knowledge_items DROP CONSTRAINT %I, '
            'ADD PRIMARY KEY (family_id, item_id, embedding_model)', old_key);
    END IF;
END $$;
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
ON CONFLICT (family_id, item_id, embedding_model) DO UPDATE SET
    kind = EXCLUDED.kind, title = EXCLUDED.title,
    content = EXCLUDED.content, ingredients = EXCLUDED.ingredients, steps = EXCLUDED.steps,
    embedding = EXCLUDED.embedding
"""

# 저장·삭제·채우기를 가족마다 한 줄로 세운다. 행 잠금만으로는 부족하다. 삭제가 원래 행을 기다리는
# 동안 새로 들어온 다음 모델의 행은 그 삭제문에 보이지 않아, 동의를 철회한 글이 남는다
FAMILY_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"

FAMILY_MISSING = """
SELECT family_id, item_id, title, content, ingredients, steps
FROM family_knowledge_items AS source
WHERE embedding_model = %(model)s
  AND (%(family)s::text IS NULL OR family_id = %(family)s)
  AND (%(item)s::text IS NULL OR item_id = %(item)s)
  AND NOT EXISTS (
      SELECT 1 FROM family_knowledge_items AS filled
      WHERE filled.family_id = source.family_id AND filled.item_id = source.item_id
        AND filled.embedding_model = %(next)s
  )
ORDER BY family_id, item_id
"""

FAMILY_SOURCE = """
SELECT title, content, ingredients, steps FROM family_knowledge_items
WHERE family_id = %s AND item_id = %s AND embedding_model = %s
FOR UPDATE
"""

FAMILY_COPY = """
INSERT INTO family_knowledge_items
    (family_id, item_id, embedding_model, kind, title, content, ingredients, steps, embedding)
SELECT family_id, item_id, %s, kind, title, content, ingredients, steps, %s::vector
FROM family_knowledge_items
WHERE family_id = %s AND item_id = %s AND embedding_model = %s
ON CONFLICT (family_id, item_id, embedding_model) DO NOTHING
"""

logger = logging.getLogger(__name__)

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


def _family_text(
    title: str, content: str, ingredients: Sequence[dict[str, Any]], steps: Sequence[str]
) -> str:
    # 재료 이름도 임베딩해 "두부 요리"처럼 재료로 찾아도 걸리게 한다
    return "\n".join([title, content, *(i["name"] for i in ingredients), *steps])


def upsert_family_item(
    conn: psycopg.Connection,
    family_id: str,
    item_id: str,
    item: FamilyItem,
    embed: Embed,
    model: str,
) -> None:
    """현재 모델의 행을 저장하고 다른 모델의 행은 지운다. 고치기 전 글의 벡터가 남지 않는다."""
    recipe = item if isinstance(item, FamilyRecipe) else None
    ingredients = [i.model_dump() for i in recipe.ingredients] if recipe else []
    steps = recipe.steps if recipe else []
    [vector] = embed([_family_text(item.title, item.content, ingredients, steps)], "document")
    conn.execute(FAMILY_LOCK, (family_id,))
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
    conn.execute(
        "DELETE FROM family_knowledge_items "
        "WHERE family_id = %s AND item_id = %s AND embedding_model <> %s",
        (family_id, item_id, model),
    )
    conn.commit()


def backfill_family(
    conn: psycopg.Connection,
    embed: Embed,
    model: str,
    next_model: str,
    *,
    only: tuple[str, str] | None = None,
) -> tuple[int, int]:
    """model 행의 글로 비어 있는 next_model 행을 채운다. (채운 수, 건너뛴 수)를 돌려준다.

    임베딩하는 사이 지워지거나 고쳐진 항목은 건너뛴다. 항목마다 커밋하므로 멈춰도 다시 돌리면 된다.
    only는 (family_id, item_id) 하나만 채운다.
    """
    family, item = only or (None, None)
    params = {"model": model, "next": next_model, "family": family, "item": item}
    # ponytail: 빠진 항목의 글을 한꺼번에 읽는다. 수만 건을 넘으면 나눠 읽는다
    missing = conn.execute(FAMILY_MISSING, params).fetchall()
    conn.commit()  # 임베딩을 기다리는 동안 트랜잭션을 열어 두지 않는다
    filled = 0
    for start in range(0, len(missing), OPENGATEWAY_BATCH):
        batch = missing[start : start + OPENGATEWAY_BATCH]
        texts = [_family_text(*row[2:]) for row in batch]
        vectors = embed(texts, "document")
        for (family_id, item_id, *_), text, vector in zip(batch, texts, vectors, strict=True):
            conn.execute(FAMILY_LOCK, (family_id,))
            source = conn.execute(FAMILY_SOURCE, (family_id, item_id, model)).fetchone()
            if source is not None and _family_text(*source) == text:
                key = (next_model, json.dumps(vector), family_id, item_id, model)
                filled += conn.execute(FAMILY_COPY, key).rowcount
            conn.commit()
    return filled, len(missing) - filled


def add_next_vector(
    conn: psycopg.Connection,
    family_id: str,
    item_id: str,
    embed: Embed,
    model: str,
    next_model: str,
) -> None:
    """방금 저장한 항목에 다음 모델의 벡터를 더한다. 실패해도 저장은 유지한다.

    검색은 현재 모델만 쓰므로 옮길 곳의 장애가 저장을 막지 않게 한다. 빠진 벡터는
    scripts.backfill_family_embeddings가 채운다.
    """
    try:
        backfill_family(conn, embed, model, next_model, only=(family_id, item_id))
    except ProblemError as e:
        logger.warning(
            "다음 모델의 가족 지식 벡터를 넣지 못했다 model=%s code=%s", next_model, e.code
        )


def delete_family_item(conn: psycopg.Connection, family_id: str, item_id: str) -> None:
    """모든 모델의 행을 지운다."""
    conn.execute(FAMILY_LOCK, (family_id,))
    conn.execute(
        "DELETE FROM family_knowledge_items WHERE family_id = %s AND item_id = %s",
        (family_id, item_id),
    )
    # 동의 철회 삭제는 응답 전에 확정해야 한다 (ADR 0002 §3). 연결 종료 시 커밋에 맡기지 않는다
    conn.commit()


def delete_family(conn: psycopg.Connection, family_id: str) -> None:
    """모든 모델의 행을 지운다."""
    conn.execute(FAMILY_LOCK, (family_id,))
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
