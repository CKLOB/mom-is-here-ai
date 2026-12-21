from contextlib import AbstractContextManager
from datetime import date
from typing import Any

import psycopg
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.knowledge.schemas import KnowledgeHit
from evals import search_live
from evals.cases import Case


def _hit(chunk_id: str, score: float) -> KnowledgeHit:
    return KnowledgeHit(
        id=chunk_id,
        title="제목",
        category="세탁",
        content="내용",
        source_name="출처",
        source_url="https://example.com",
        checked_at=date(2026, 12, 1),
        score=score,
    )


def _case(case_id: str, chunks: list[str]) -> Case:
    return Case.model_validate(
        {"id": case_id, "category": "세탁", "question": case_id, "chunks": chunks}
    )


def test_search_uses_app_settings_embedder_and_returns_ranked_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_settings = Settings(
        service_token=SecretStr("token"),
        embedding_provider="ai_hub",
        embedding_model="embeddinggemma-2",
        ai_hub_api_key=SecretStr("hub-key"),
    )
    seen: dict[str, Any] = {}

    class FakeConn(AbstractContextManager[object]):
        def __enter__(self) -> object:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    fake_embed = object()
    monkeypatch.setattr(search_live, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(search_live, "get_embedder", lambda s: fake_embed)
    monkeypatch.setattr(psycopg, "connect", lambda url: FakeConn())

    def fake_search(conn: Any, req: Any, embed: Any, model: str) -> list[KnowledgeHit]:
        seen.update({"query": req.query, "limit": req.limit, "embed": embed, "model": model})
        return [_hit("a#0", 0.82), _hit("b#1", 0.61)]

    monkeypatch.setattr(search_live, "knowledge_search", fake_search)

    ids = search_live.search("니트 세탁기 돌려도 돼?", limit=10)

    assert ids == ["a#0", "b#1"]
    assert seen == {
        "query": "니트 세탁기 돌려도 돼?",
        "limit": 10,
        "embed": fake_embed,
        "model": "embeddinggemma-2",
    }


def test_diagnose_and_format_report_cover_hit_miss_and_skipped() -> None:
    cases = [
        _case("q1", ["a#0"]),
        _case("q2", ["b#0", "b#1"]),
        _case("q3", ["c#0"]),
        _case("q4", []),
    ]
    results = {
        "q1": [_hit("a#0", 0.85), _hit("x#0", 0.40)],
        "q2": [_hit("x#0", 0.72), _hit("b#1", 0.68)],
        "q3": [_hit("x#0", 0.45)],
        "q4": [_hit("x#0", 0.31)],
    }

    rows = search_live.diagnose(cases, lambda q: results[q])

    assert [(r.case_id, r.top1_score, r.gold_rank, r.gold_score) for r in rows] == [
        ("q1", 0.85, 1, 0.85),
        ("q2", 0.72, 2, 0.68),
        ("q3", 0.45, None, None),
        ("q4", 0.31, None, None),
    ]
    report = search_live.format_report(rows, k=5)
    assert "q1" in report and "0.8500" in report
    assert "q2" in report and "0.6800" in report
    assert "miss" in report and "skip" in report
    assert "hit@5: 0.667 (2/3)" in report
    assert "정답 청크 점수 (n=2): min=0.6800" in report
    assert "정답 없는 질문 top1 점수 (n=1): min=0.3100" in report
