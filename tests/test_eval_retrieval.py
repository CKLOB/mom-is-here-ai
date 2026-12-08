import pytest

from evals.cases import Case
from evals.retrieval import score_retrieval


def case(id: str, category: str) -> Case:
    return Case.model_validate({"id": id, "category": category, "question": id})


def test_hit_at_k_and_mrr_use_rank_of_first_matching_category() -> None:
    cases = [case("a", "요리"), case("b", "세탁"), case("c", "청소")]
    ranked = {
        "a": ["요리", "세탁"],  # 1위 적중
        "b": ["요리", "주거", "세탁"],  # 3위 적중
        "c": ["요리", "세탁", "주거"],  # 없음
    }

    report = score_retrieval(cases, lambda q: ranked[q], k=3)

    assert report.hit_at_k == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert report.misses == ["c"]


def test_results_below_k_do_not_count() -> None:
    report = score_retrieval([case("a", "요리")], lambda q: ["세탁", "요리"], k=1)

    assert report.hit_at_k == 0
    assert report.mrr == 0
    assert report.misses == ["a"]
