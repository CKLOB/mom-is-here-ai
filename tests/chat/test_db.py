"""실제 get_conn과 pgvector로 /v1/chat을 끝까지 호출한다. 검색은 SSE 제너레이터 안에서 돈다.

임베딩과 LLM만 가짜다. yield 의존성(get_conn)의 연결이 스트림 본문 실행 중에도 살아 있는지 확인한다.
"""

import json
import os
from collections.abc import Iterator
from datetime import date
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm
from app.config import Settings, get_settings
from app.knowledge.embedding import EmbedInput, get_embedder
from app.knowledge.service import ensure_schema, ingest
from app.knowledge.sources import Chunk
from app.main import app

MODEL = "chat-db-test-embedder"
URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
CHUNK = Chunk(
    "laundry-towel#0",
    "수건 관리",
    "세탁",
    "수건은 완전히 말린다",
    "출처",
    "https://example.go.kr/",
    date(2026, 12, 8),
)


def fake_embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
    return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def indexed() -> Iterator[None]:
    # get_conn은 자기 연결을 새로 연다. 그 연결이 보도록 색인을 커밋하고 끝나면 지운다
    try:
        conn = psycopg.connect(URL, connect_timeout=2)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres(pgvector)에 연결할 수 없어 DB 테스트를 건너뜁니다.")
    with conn:
        ensure_schema(conn)
        ingest(conn, [CHUNK], fake_embed, MODEL)
        conn.commit()
        yield
        conn.execute("DELETE FROM knowledge_chunks WHERE embedding_model = %s", (MODEL,))


def test_chat_retrieves_with_real_connection_inside_stream(
    indexed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"),
        database_url=SecretStr(URL),
        embedding_model=MODEL,
    )
    app.dependency_overrides[get_embedder] = lambda: fake_embed

    def fake_stream(settings: Settings, **kwargs: Any) -> Iterator[str]:
        yield "완전히 말려요."

    monkeypatch.setattr(llm, "stream", fake_stream)
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kwargs: None)
    try:
        res = TestClient(app).post(
            "/v1/chat",
            json={"message": "수건 냄새", "style": "gentle"},
            headers={"Authorization": "Bearer token"},
        )
    finally:
        app.dependency_overrides.clear()

    last = res.text.strip().split("\n\n")[-1].splitlines()
    assert last[0] == "event: done", res.text
    done = json.loads(last[1].removeprefix("data: "))
    assert [s["id"] for s in done["sources"]] == ["laundry-towel#0"]
