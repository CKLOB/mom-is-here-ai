"""앱 시작(lifespan) 때 지식 테이블을 만든다 (#47)."""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.knowledge.embedding import EmbedInput, get_embedder
from app.knowledge.service import ensure_schema
from app.main import app

URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
# 기존 테이블을 건드리지 않도록 빈 스키마를 따로 만들어 빈 DB처럼 쓴다
SCHEMA = "knw03_startup_test"
EMPTY_DB_URL = f"{URL}?options=-csearch_path%3D{SCHEMA},public"


def fake_embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
    return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def empty_db() -> Iterator[None]:
    try:
        conn = psycopg.connect(URL, connect_timeout=2, autocommit=True)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres(pgvector)에 연결할 수 없어 DB 테스트를 건너뜁니다.")
    with conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        yield
        conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


def test_family_put_succeeds_right_after_startup_on_empty_db(empty_db: None) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), database_url=SecretStr(EMPTY_DB_URL)
    )
    app.dependency_overrides[get_embedder] = lambda: fake_embed
    try:
        with TestClient(app) as client:
            res = client.put(
                "/v1/knowledge/family/fam-1/items/item-1",
                json={"kind": "tip", "title": "수건", "content": "완전히 말린다"},
                headers={"Authorization": "Bearer token"},
            )
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 204, res.text


# 기본 키가 (family_id, item_id)이던 때의 테이블 (#168 이전)
LEGACY = """
CREATE TABLE family_knowledge_items (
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
INSERT INTO family_knowledge_items
SELECT 'fam-' || n % 3, 'item-' || n, 'old', 'tip', '제목', '내용 ' || n, '[]', '[]', '[1,0]'
FROM generate_series(1, 50) n;
"""


def test_existing_table_gets_the_new_key_and_keeps_rows(empty_db: None) -> None:
    """데이터가 있는 DB에서 여러 번, 동시에 시작해도 키만 바뀐다."""
    rows = "SELECT * FROM family_knowledge_items ORDER BY family_id, item_id"
    with psycopg.connect(EMPTY_DB_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(LEGACY)
        before = conn.execute(rows).fetchall()

    def start(_: int) -> None:
        with psycopg.connect(EMPTY_DB_URL) as conn:
            ensure_schema(conn)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(start, range(8)))
    start(0)

    with psycopg.connect(EMPTY_DB_URL) as conn:
        assert conn.execute(rows).fetchall() == before
        key = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid = 'family_knowledge_items'::regclass AND contype = 'p'"
        ).fetchall()
    assert key == [("PRIMARY KEY (family_id, item_id, embedding_model)",)]


def test_startup_skips_db_without_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connect(*args: object, **kwargs: object) -> None:
        raise AssertionError("database_url이 없으면 DB에 연결하지 않는다")

    monkeypatch.setattr(psycopg, "connect", no_connect)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"), _env_file=None
    )
    try:
        with TestClient(app) as client:
            assert client.get("/v1/health").status_code == 200
    finally:
        app.dependency_overrides.clear()
