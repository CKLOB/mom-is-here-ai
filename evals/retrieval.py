"""검색 평가: hit@k, MRR@k. 임베딩 모델 비교용 (ADR 0001, #11).

실행: uv run python -m evals.retrieval <module>:<function> [--k 5]
함수는 질문을 받아 검색 결과 청크 id를 순위대로 돌려준다.
정답 청크(`chunks`)가 없는 질문은 채점하지 않고 `skipped`에 남긴다.
"""

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from evals.cases import Case, load_cases

Search = Callable[[str], Sequence[str]]


@dataclass(frozen=True)
class RetrievalReport:
    hit_at_k: float
    mrr: float
    misses: list[str]
    skipped: list[str]


def score_retrieval(cases: Sequence[Case], search: Search, k: int = 5) -> RetrievalReport:
    scored = [c for c in cases if c.chunks]
    reciprocal_ranks: list[float] = []
    misses: list[str] = []
    for case in scored:
        top = list(search(case.question))[:k]
        rank = next((i for i, chunk_id in enumerate(top, 1) if chunk_id in case.chunks), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if rank is None:
            misses.append(case.id)
    n = len(scored) or 1
    return RetrievalReport(
        hit_at_k=(len(scored) - len(misses)) / n,
        mrr=sum(reciprocal_ranks) / n,
        misses=misses,
        skipped=[c.id for c in cases if not c.chunks],
    )


def _load_search(spec: str) -> Search:
    module, _, name = spec.partition(":")
    search: Search = getattr(importlib.import_module(module), name)
    return search


def main() -> int:
    parser = argparse.ArgumentParser(description="평가셋으로 검색 함수의 hit@k·MRR을 잰다")
    parser.add_argument("search", help="검색 함수 경로 (<module>:<function>)")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    report = score_retrieval(load_cases(), _load_search(args.search), args.k)
    print(f"hit@{args.k}: {report.hit_at_k:.3f}")
    print(f"MRR@{args.k}: {report.mrr:.3f}")
    if report.misses:
        print("놓친 질문:", ", ".join(report.misses))
    if report.skipped:
        print("정답 청크가 없어 뺀 질문:", ", ".join(report.skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
