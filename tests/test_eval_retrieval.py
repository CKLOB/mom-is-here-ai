import pytest

from evals.cases import Case
from evals.retrieval import score_retrieval


def case(id: str, chunks: list[str]) -> Case:
    return Case.model_validate({"id": id, "category": "요리", "question": id, "chunks": chunks})


def test_hit_at_k_and_mrr_use_rank_of_first_gold_chunk() -> None:
    cases = [case("a", ["x#0"]), case("b", ["y#0", "y#1"]), case("c", ["z#0"])]
    ranked = {
        "a": ["x#0", "y#0"],  # 1위 적중
        "b": ["x#0", "z#0", "y#1"],  # 3위 적중
        "c": ["x#0", "y#0", "y#1"],  # 없음
    }

    report = score_retrieval(cases, lambda q: ranked[q], k=3)

    assert report.hit_at_k == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert report.misses == ["c"]


def test_results_below_k_do_not_count() -> None:
    report = score_retrieval([case("a", ["x#0"])], lambda q: ["y#0", "x#0"], k=1)

    assert report.hit_at_k == 0
    assert report.mrr == 0
    assert report.misses == ["a"]


def test_cases_without_gold_chunks_are_skipped() -> None:
    cases = [case("a", ["x#0"]), case("b", [])]

    report = score_retrieval(cases, lambda q: ["x#0"], k=5)

    assert report.hit_at_k == 1
    assert report.mrr == 1
    assert report.skipped == ["b"]
