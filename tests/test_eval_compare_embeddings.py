from datetime import date
from pathlib import Path

import pytest

from app.errors import ProblemError
from app.knowledge.embedding import Embed, EmbedInput
from app.knowledge.sources import Category, Chunk
from evals.cases import Case
from evals.compare_embeddings import compare_models, evaluate_model, format_markdown_table, main


def _chunk(id: str, category: Category, title: str, content: str) -> Chunk:
    return Chunk(id, title, category, content, "출처", "https://example.go.kr/", date(2026, 12, 8))


def _case(id: str, question: str, chunks: list[str]) -> Case:
    return Case.model_validate(
        {"id": id, "category": "요리", "question": question, "chunks": chunks}
    )


CHUNKS = [
    _chunk("a#0", "요리", "김치찌개", "돼지고기와 김치를 볶는다"),
    _chunk("b#0", "세탁", "니트 세탁", "중성세제로 손세탁한다"),
]

CASES = [
    _case("q1", "김치찌개 끓이는 법", ["a#0"]),
    _case("q2", "니트 세탁 방법", ["b#0"]),
    _case("q3", "출처 없는 질문", []),
]


def _make_embedder(vectors: dict[str, list[float]], seen: list[EmbedInput]) -> Embed:
    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        seen.append(input_type)
        return [vectors[t] for t in texts]

    return embed


def test_evaluate_model_ranks_by_cosine_similarity_and_uses_input_types() -> None:
    seen: list[EmbedInput] = []
    vectors = {
        "김치찌개\n돼지고기와 김치를 볶는다": [1.0, 0.0],
        "니트 세탁\n중성세제로 손세탁한다": [0.0, 1.0],
        "김치찌개 끓이는 법": [0.9, 0.1],  # a#0 1위
        "니트 세탁 방법": [0.8, 0.2],  # a#0 1위, b#0 2위
    }

    result = evaluate_model("model-a", CHUNKS, CASES, _make_embedder(vectors, seen), k=2)

    assert seen == ["document", "query"]
    assert result.dimensions == 2
    assert result.report.hit_at_k == pytest.approx(1.0)
    assert result.report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert result.report.misses == []
    assert result.report.skipped == ["q3"]


def test_compare_models_collects_results_and_continues_after_error() -> None:
    good_vectors = {
        "김치찌개\n돼지고기와 김치를 볶는다": [1.0, 0.0],
        "니트 세탁\n중성세제로 손세탁한다": [0.0, 1.0],
        "김치찌개 끓이는 법": [1.0, 0.0],
        "니트 세탁 방법": [0.0, 1.0],
    }

    def factory(model: str) -> Embed:
        if model == "broken":

            def fail(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
                raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "임베딩 실패", retryable=True)

            return fail
        return _make_embedder(good_vectors, [])

    results, errors = compare_models(["broken", "good"], CHUNKS, CASES, factory, k=1)

    assert [r.model for r in results] == ["good"]
    assert results[0].report.hit_at_k == 1.0
    assert results[0].report.mrr == 1.0
    assert errors == [("broken", "UPSTREAM_UNAVAILABLE: 임베딩 실패")]


def test_format_markdown_table_includes_metrics_and_misses() -> None:
    vectors = {
        "김치찌개\n돼지고기와 김치를 볶는다": [1.0, 0.0],
        "니트 세탁\n중성세제로 손세탁한다": [0.0, 1.0],
        "김치찌개 끓이는 법": [1.0, 0.0],
        "니트 세탁 방법": [1.0, 0.0],  # k=1에서 b#0 놓침
    }
    result = evaluate_model("voyage-4", CHUNKS, CASES, _make_embedder(vectors, []), k=1)

    table = format_markdown_table([result], k=1)

    assert "| 모델 | 차원 | hit@1 | MRR@1 |" in table
    assert "`voyage-4`" in table
    assert "| 2 | 0.500 | 0.500 |" in table
    assert "| q2 |" in table


def test_main_fails_without_voyage_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    code = main(["--models", "voyage-4"])

    assert code == 1
    assert "VOYAGE_API_KEY" in capsys.readouterr().err
