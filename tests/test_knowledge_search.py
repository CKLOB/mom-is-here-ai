import math
import os
import threading
import time
import zlib
from collections.abc import Iterator
from datetime import date

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.db import get_conn
from app.errors import ProblemError
from app.knowledge import service
from app.knowledge.embedding import EmbedInput, get_embedder, get_next_embedder
from app.knowledge.schemas import FamilyTip
from app.knowledge.service import ensure_schema, ingest
from app.knowledge.sources import Category, Chunk
from app.main import app

MODEL = "fake-embedder"
NEXT = "fake-next-embedder"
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
        clear = "DELETE FROM family_knowledge_items WHERE embedding_model = ANY(%s)"
        c.execute(clear, ([MODEL, NEXT],))
        c.commit()
        yield c
        c.rollback()
        c.execute(clear, ([MODEL, NEXT],))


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


TIP: dict[str, object] = {
    "title": "김치찌개 비법",
    "kind": "tip",
    "content": "김치찌개 는 신 김치 로 끓인다",
}
RECIPE: dict[str, object] = {
    "title": "엄마 된장찌개",
    "kind": "recipe",
    "content": "된장찌개 는 멸치 육수 로 끓인다",
    "ingredients": [{"name": "된장", "amount": "2큰술"}, {"name": "두부"}],
    "steps": ["멸치 육수 를 낸다", "된장 을 풀고 두부 를 넣는다"],
}


def put_item(client: TestClient, family: str, item: str, body: dict[str, object]) -> int:
    url = f"/v1/knowledge/family/{family}/items/{item}"
    return client.put(url, headers=TOKEN, json=body).status_code


def family_rows(conn: psycopg.Connection, family: str) -> list[str]:
    rows = conn.execute(
        "SELECT item_id FROM family_knowledge_items WHERE family_id = %s ORDER BY item_id",
        (family,),
    ).fetchall()
    return [r[0] for r in rows]


def search_hits(client: TestClient, body: dict[str, object]) -> list[dict[str, object]]:
    res = client.post("/v1/knowledge/search", headers=TOKEN, json=body)
    assert res.status_code == 200
    hits: list[dict[str, object]] = res.json()["results"]
    return hits


def test_family_upsert_replaces_item(conn: psycopg.Connection, client: TestClient) -> None:
    assert put_item(client, "fam-a", "tip-1", TIP) == 204
    assert (
        put_item(client, "fam-a", "tip-1", {**TIP, "content": "김치찌개 는 돼지고기 를 넣는다"})
        == 204
    )

    [hit] = search_hits(client, {"query": "돼지고기", "familyId": "fam-a", "limit": 1})
    assert hit["origin"] == "family"
    assert hit["id"] == "tip-1"
    assert hit["content"] == "김치찌개 는 돼지고기 를 넣는다"
    assert family_rows(conn, "fam-a") == ["tip-1"]


def test_family_recipe_keeps_ingredients_and_steps(client: TestClient) -> None:
    put_item(client, "fam-a", "recipe-1", RECIPE)

    [hit] = search_hits(client, {"query": "된장찌개", "familyId": "fam-a", "limit": 1})
    assert hit["kind"] == "recipe"
    assert hit["ingredients"] == [
        {"name": "된장", "amount": "2큰술"},
        {"name": "두부", "amount": None},
    ]
    assert hit["steps"] == RECIPE["steps"]


def test_recipe_without_ingredients_is_rejected(client: TestClient) -> None:
    assert put_item(client, "fam-a", "recipe-1", {**RECIPE, "ingredients": []}) == 422


def test_search_ranks_family_first_and_labels_origin(
    conn: psycopg.Connection, client: TestClient
) -> None:
    ingest(conn, CHUNKS, fake_embed, MODEL)
    put_item(client, "fam-a", "tip-1", TIP)

    hits = search_hits(client, {"query": "락스 와 식초", "familyId": "fam-a"})

    assert [(h["origin"], h["id"]) for h in hits[:2]] == [
        ("family", "tip-1"),
        ("common", "cleaning#0"),
    ]


def test_search_without_family_id_never_returns_family_items(
    conn: psycopg.Connection, client: TestClient
) -> None:
    ingest(conn, CHUNKS, fake_embed, MODEL)
    put_item(client, "fam-a", "tip-1", TIP)

    hits = search_hits(client, {"query": "김치찌개 는 신 김치 로 끓인다"})

    assert {h["origin"] for h in hits} == {"common"}


def test_search_isolates_families(client: TestClient) -> None:
    put_item(client, "fam-a", "tip-1", TIP)
    put_item(client, "fam-b", "recipe-1", RECIPE)

    hits = search_hits(client, {"query": "된장찌개 김치찌개", "familyId": "fam-a"})

    assert [h["id"] for h in hits] == ["tip-1"]


def test_delete_item_removes_only_that_item(conn: psycopg.Connection, client: TestClient) -> None:
    put_item(client, "fam-a", "tip-1", TIP)
    put_item(client, "fam-a", "recipe-1", RECIPE)

    res = client.delete("/v1/knowledge/family/fam-a/items/tip-1", headers=TOKEN)

    assert res.status_code == 204
    assert family_rows(conn, "fam-a") == ["recipe-1"]
    again = client.delete("/v1/knowledge/family/fam-a/items/tip-1", headers=TOKEN)
    assert again.status_code == 204


def test_delete_family_wipes_only_that_family(conn: psycopg.Connection, client: TestClient) -> None:
    put_item(client, "fam-a", "tip-1", TIP)
    put_item(client, "fam-a", "recipe-1", RECIPE)
    put_item(client, "fam-b", "tip-1", TIP)

    res = client.delete("/v1/knowledge/family/fam-a", headers=TOKEN)

    assert res.status_code == 204
    assert family_rows(conn, "fam-a") == []
    assert family_rows(conn, "fam-b") == ["tip-1"]


# --- 임베딩 모델을 옮기는 동안 (#168) ---


def fake_next_embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
    return [[1.0, 2.0] for _ in texts]


def failing_embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
    raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "down", retryable=True)


@pytest.fixture
def next_client(client: TestClient) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr("token"),
        embedding_model=MODEL,
        embedding_next_model=NEXT,
        opengateway_api_key=SecretStr("key"),
    )
    app.dependency_overrides[get_next_embedder] = lambda: fake_next_embed
    return client


def vectors(conn: psycopg.Connection, family: str) -> list[tuple[str, str, str]]:
    """(item_id, 모델, 본문)"""
    rows = conn.execute(
        "SELECT item_id, embedding_model, content FROM family_knowledge_items "
        "WHERE family_id = %s ORDER BY item_id, embedding_model",
        (family,),
    ).fetchall()
    conn.commit()
    return [(r[0], r[1], r[2]) for r in rows]


def tip(content: str) -> FamilyTip:
    return FamilyTip(kind="tip", title="제목", content=content)


def test_next_model_off_stores_one_vector(conn: psycopg.Connection, client: TestClient) -> None:
    put_item(client, "fam-a", "tip-1", TIP)

    assert vectors(conn, "fam-a") == [("tip-1", MODEL, TIP["content"])]


def test_next_model_stores_both_vectors_and_search_uses_current_model_only(
    conn: psycopg.Connection, next_client: TestClient
) -> None:
    assert put_item(next_client, "fam-a", "tip-1", TIP) == 204

    assert vectors(conn, "fam-a") == [
        ("tip-1", MODEL, TIP["content"]),
        ("tip-1", NEXT, TIP["content"]),
    ]
    hits = search_hits(next_client, {"query": "김치찌개", "familyId": "fam-a"})
    assert [h["id"] for h in hits if h["origin"] == "family"] == ["tip-1"]


def test_delete_removes_vectors_of_every_model(
    conn: psycopg.Connection, next_client: TestClient
) -> None:
    for item in ("tip-1", "tip-2"):
        put_item(next_client, "fam-a", item, TIP)

    next_client.delete("/v1/knowledge/family/fam-a/items/tip-1", headers=TOKEN)
    assert {v[0] for v in vectors(conn, "fam-a")} == {"tip-2"}
    next_client.delete("/v1/knowledge/family/fam-a", headers=TOKEN)
    assert vectors(conn, "fam-a") == []


def test_next_model_failure_keeps_the_save_and_drops_its_stale_vector(
    conn: psycopg.Connection, next_client: TestClient
) -> None:
    put_item(next_client, "fam-a", "tip-1", TIP)
    app.dependency_overrides[get_next_embedder] = lambda: failing_embed

    assert put_item(next_client, "fam-a", "tip-1", {**TIP, "content": "고친 글"}) == 204

    # 옛 글의 벡터를 남기면 전환 뒤 고치기 전 글이 검색된다. 비워 두면 채우기 스크립트가 넣는다
    assert vectors(conn, "fam-a") == [("tip-1", MODEL, "고친 글")]


def test_backfill_fills_only_missing_vectors_and_is_repeatable(
    conn: psycopg.Connection, client: TestClient
) -> None:
    put_item(client, "fam-a", "tip-1", TIP)
    put_item(client, "fam-a", "recipe-1", RECIPE)
    seen: list[str] = []

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        assert input_type == "document"
        seen.extend(texts)
        return fake_next_embed(texts, input_type)

    assert service.backfill_family(conn, embed, MODEL, NEXT) == (2, 0)
    assert service.backfill_family(conn, embed, MODEL, NEXT) == (0, 0)

    # 저장할 때와 같은 글(재료 이름·단계 포함)을 임베딩한다
    assert len(seen) == 2 and "두부" in seen[0] and "멸치 육수 를 낸다" in seen[0]
    assert [v[:2] for v in vectors(conn, "fam-a")] == [
        ("recipe-1", MODEL),
        ("recipe-1", NEXT),
        ("tip-1", MODEL),
        ("tip-1", NEXT),
    ]
    copied = conn.execute(
        "SELECT count(DISTINCT (kind, title, content, ingredients, steps)) "
        "FROM family_knowledge_items WHERE family_id = 'fam-a' AND item_id = 'recipe-1'"
    ).fetchone()
    assert copied == (1,)


def test_backfill_does_not_restore_items_deleted_or_edited_meanwhile(
    conn: psycopg.Connection, client: TestClient
) -> None:
    for item in ("deleted", "edited", "kept"):
        put_item(client, "fam-a", item, TIP)

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        with psycopg.connect(conn.info.dsn, password=conn.info.password) as other:
            service.delete_family_item(other, "fam-a", "deleted")
            service.upsert_family_item(other, "fam-a", "edited", tip("새 글"), fake_embed, MODEL)
        return fake_next_embed(texts, input_type)

    assert service.backfill_family(conn, embed, MODEL, NEXT) == (1, 2)

    assert vectors(conn, "fam-a") == [
        ("edited", MODEL, "새 글"),
        ("kept", MODEL, TIP["content"]),
        ("kept", NEXT, TIP["content"]),
    ]


class PausingConnection(psycopg.Connection):
    """커밋하기 직전에 끼어들 일을 끼워 넣는다."""

    commits = 0

    def commit(self) -> None:
        self.commits += 1
        if self.commits == 2:  # 첫 커밋은 읽기, 두 번째가 새 벡터다
            self.interrupt()
        super().commit()

    def interrupt(self) -> None:
        raise NotImplementedError


@pytest.mark.parametrize("whole_family", [False, True])
def test_delete_arriving_before_the_new_vector_commits_removes_it_too(
    conn: psycopg.Connection, client: TestClient, whole_family: bool
) -> None:
    """행 잠금만 쓰면 삭제문이 방금 들어온 행을 보지 못해 동의를 철회한 글이 남는다."""
    put_item(client, "fam-a", "tip-1", TIP)
    dsn, password = conn.info.dsn, conn.info.password
    with (
        psycopg.connect(dsn, password=password) as deleting,
        psycopg.connect(dsn, password=password, autocommit=True) as watching,
        PausingConnection.connect(dsn, password=password) as filling,
    ):
        args = (deleting, "fam-a") if whole_family else (deleting, "fam-a", "tip-1")
        target = service.delete_family if whole_family else service.delete_family_item
        thread = threading.Thread(target=target, args=args)

        def interrupt() -> None:
            thread.start()
            for _ in range(500):
                waiting = watching.execute(
                    "SELECT wait_event_type FROM pg_stat_activity WHERE pid = %s",
                    (deleting.info.backend_pid,),
                ).fetchone()
                if waiting == ("Lock",):
                    return
                time.sleep(0.01)
            raise AssertionError("삭제가 저장을 기다리지 않는다")

        filling.interrupt = interrupt  # type: ignore[method-assign]
        assert service.backfill_family(filling, fake_next_embed, MODEL, NEXT) == (1, 0)
        thread.join(10)

    assert vectors(conn, "fam-a") == []


def test_concurrent_saves_and_deletes_leave_no_orphan_or_mixed_vectors(
    conn: psycopg.Connection,
) -> None:
    """저장 중에 온 삭제가 방금 넣은 다음 모델 행을 놓치면 동의를 철회한 글이 남는다."""
    errors: list[Exception] = []

    def run(work: int) -> None:
        try:
            with psycopg.connect(conn.info.dsn, password=conn.info.password) as c:
                for i in range(25):
                    if work < 3:
                        service.upsert_family_item(
                            c, "fam-a", "x", tip(f"{work}-{i}"), fake_embed, MODEL
                        )
                        service.backfill_family(
                            c, fake_next_embed, MODEL, NEXT, only=("fam-a", "x")
                        )
                    elif work == 3:
                        service.delete_family_item(c, "fam-a", "x")
                    elif work == 4:
                        service.delete_family(c, "fam-a")
                    else:
                        service.backfill_family(c, fake_next_embed, MODEL, NEXT)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert errors == []
    rows = vectors(conn, "fam-a")
    models = {r[1] for r in rows}
    assert models in (set(), {MODEL}, {MODEL, NEXT})
    assert len({r[2] for r in rows}) <= 1
