import math
import os
import zlib
from collections.abc import Iterator
from datetime import date

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.db import get_conn
from app.knowledge.embedding import EmbedInput, get_embedder
from app.knowledge.service import ensure_schema, ingest
from app.knowledge.sources import Category, Chunk
from app.main import app

MODEL = "fake-embedder"
TOKEN = {"Authorization": "Bearer token"}


def fake_embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
    """단어 해시 bag-of-words. 같은 단어를 많이 공유할수록 가깝다."""
    vectors = []
    for text in texts:
        v = [0.0] * 64
        for word in text.split():
            v[zlib.crc32(word.encode()) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


def chunk(id: str, category: Category, content: str) -> Chunk:
    url = "https://example.go.kr/"
    return Chunk(id, f"{id} 제목", category, content, "출처", url, date(2026, 12, 8))


CHUNKS = [
    chunk("laundry#0", "세탁", "흰 옷 은 따로 빤다"),
    chunk("cleaning#0", "청소", "락스 는 식초 와 섞지 않는다"),
    chunk("cooking#0", "요리", "고기 는 속까지 익힌다"),
]


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    try:
        c = psycopg.connect(url, connect_timeout=2)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres(pgvector)에 연결할 수 없어 DB 테스트를 건너뜁니다.")
    with c:
        ensure_schema(c)
        c.execute("DELETE FROM knowledge_chunks WHERE embedding_model = %s", (MODEL,))
        yield c
        c.rollback()


@pytest.fixture
def client(conn: psycopg.Connection) -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), embedding_model=MODEL
    )
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[get_embedder] = lambda: fake_embed
    yield TestClient(app)
    app.dependency_overrides.clear()


def stored(conn: psycopg.Connection) -> list[tuple[str, str]]:
    rows = conn.execute(
        "SELECT id, content FROM knowledge_chunks WHERE embedding_model = %s ORDER BY id", (MODEL,)
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def test_ingest_is_idempotent_and_drops_removed_chunks(conn: psycopg.Connection) -> None:
    ingest(conn, CHUNKS, fake_embed, MODEL)
    ingest(conn, CHUNKS, fake_embed, MODEL)
    assert len(stored(conn)) == 3

    edited = chunk("cooking#0", "요리", "달걀 은 속까지 익힌다")
    ingest(conn, [CHUNKS[0], edited], fake_embed, MODEL)

    assert stored(conn) == [
        ("cooking#0", "달걀 은 속까지 익힌다"),
        ("laundry#0", "흰 옷 은 따로 빤다"),
    ]


def test_ingest_keeps_vectors_of_other_models(conn: psycopg.Connection) -> None:
    ingest(conn, CHUNKS, fake_embed, "other-model")
    ingest(conn, CHUNKS[:1], fake_embed, MODEL)

    count = conn.execute(
        "SELECT count(*) FROM knowledge_chunks WHERE embedding_model = 'other-model'"
    ).fetchone()
    assert count == (3,)


def test_search_returns_closest_chunk_with_source(
    conn: psycopg.Connection, client: TestClient
) -> None:
    ingest(conn, CHUNKS, fake_embed, MODEL)

    res = client.post("/v1/knowledge/search", headers=TOKEN, json={"query": "락스 와 식초"})

    assert res.status_code == 200
    top = res.json()["results"][0]
    assert top["id"] == "cleaning#0"
    assert top["title"] == "cleaning#0 제목"
    assert top["category"] == "청소"
    assert top["sourceName"] == "출처"
    assert top["sourceUrl"] == "https://example.go.kr/"
    assert top["checkedAt"] == "2026-12-08"


def test_search_filters_by_category_and_limit(conn: psycopg.Connection, client: TestClient) -> None:
    ingest(conn, CHUNKS, fake_embed, MODEL)

    res = client.post(
        "/v1/knowledge/search",
        headers=TOKEN,
        json={"query": "락스 와 식초", "category": "요리", "limit": 1},
    )

    assert [r["category"] for r in res.json()["results"]] == ["요리"]
