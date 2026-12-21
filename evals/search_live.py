"""운영 임베딩 제공자와 지식 DB(ai-db)로 공통 지식 검색을 평가·진단한다.

검색 평가: python -m evals.retrieval evals.search_live:search [--k 5]
점수 진단: python -m evals.search_live [--k 5] [--limit 20]
"""

import argparse
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import psycopg

from app.config import get_settings
from app.knowledge.embedding import get_embedder
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest
from app.knowledge.service import search as knowledge_search
from evals.cases import Case, load_cases

HitSearch = Callable[[str], Sequence[KnowledgeHit]]


@dataclass(frozen=True)
class CaseDiagnosis:
    case_id: str
    has_gold: bool
    top1_id: str | None
    top1_score: float | None
    gold_rank: int | None
    gold_score: float | None


def search_hits(query: str, limit: int = 20) -> list[KnowledgeHit]:
    """앱 설정의 임베딩 제공자와 DB로 공통 지식을 검색해 점수 포함 결과를 돌려준다."""
    settings = get_settings()
    embed = get_embedder(settings)
    req = KnowledgeSearchRequest(query=query[:500], limit=limit)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        return knowledge_search(conn, req, embed, settings.embedding_model)


def search(query: str, limit: int = 20) -> list[str]:
    """evals.retrieval용 검색 함수. 질문에 대한 공통 지식 청크 id를 순위대로 돌려준다."""
    return [hit.id for hit in search_hits(query, limit=limit)]


def diagnose(cases: Sequence[Case], fetch_hits: HitSearch) -> list[CaseDiagnosis]:
    """각 질문의 top1 점수와 정답 청크 순위·점수를 모은다."""
    rows: list[CaseDiagnosis] = []
    for case in cases:
        hits = list(fetch_hits(case.question))
        top1 = hits[0] if hits else None
        gold_set = set(case.chunks)
        gold_matches = [(i, h) for i, h in enumerate(hits, 1) if h.id in gold_set]
        gold_rank = gold_matches[0][0] if gold_matches else None
        gold_score = max((h.score for _, h in gold_matches), default=None)
        rows.append(
            CaseDiagnosis(
                case_id=case.id,
                has_gold=bool(case.chunks),
                top1_id=top1.id if top1 else None,
                top1_score=top1.score if top1 else None,
                gold_rank=gold_rank,
                gold_score=gold_score,
            )
        )
    return rows


def _fmt_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "-"


def _fmt_summary(label: str, values: list[float]) -> str:
    if not values:
        return f"{label}: 없음"
    return (
        f"{label} (n={len(values)}): "
        f"min={min(values):.4f}, median={statistics.median(values):.4f}, max={max(values):.4f}"
    )


def format_report(rows: Sequence[CaseDiagnosis], k: int = 5) -> str:
    """질문별 top1·정답 점수와 최소 점수 기준 보정용 요약을 표로 만든다."""
    lines = [
        f"{'id':<12} {'top1':>8} {'gold':>8} {'rank':>5}  top1_id",
        "-" * 64,
    ]
    for row in rows:
        rank_str = (
            str(row.gold_rank)
            if row.gold_rank is not None
            else ("skip" if not row.has_gold else "miss")
        )
        lines.append(
            f"{row.case_id:<12} {_fmt_score(row.top1_score):>8} "
            f"{_fmt_score(row.gold_score):>8} {rank_str:>5}  {row.top1_id or '-'}"
        )

    scored = [r for r in rows if r.has_gold]
    n = len(scored) or 1
    hits_at_k = sum(1 for r in scored if r.gold_rank is not None and r.gold_rank <= k)
    mrr = (
        sum(
            1 / r.gold_rank if r.gold_rank is not None and r.gold_rank <= k else 0.0 for r in scored
        )
        / n
    )

    gold_scores = [r.gold_score for r in scored if r.gold_score is not None]
    unmatched_top1 = [r.top1_score for r in rows if not r.has_gold and r.top1_score is not None]
    lines.extend(
        [
            "-" * 64,
            f"hit@{k}: {hits_at_k / n:.3f} ({hits_at_k}/{len(scored)}), MRR@{k}: {mrr:.3f}",
            _fmt_summary("정답 청크 점수", gold_scores),
            _fmt_summary("정답 없는 질문 top1 점수", unmatched_top1),
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="운영 임베딩·지식 DB로 평가셋 질문별 top1·정답 점수를 진단한다"
    )
    parser.add_argument("--k", type=int, default=5, help="hit@k·MRR@k 기준 순위")
    parser.add_argument("--limit", type=int, default=20, help="질문당 검색 결과 수 (1~20)")
    args = parser.parse_args()

    settings = get_settings()
    embed = get_embedder(settings)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:

        def fetch(query: str) -> list[KnowledgeHit]:
            req = KnowledgeSearchRequest(query=query[:500], limit=args.limit)
            return knowledge_search(conn, req, embed, settings.embedding_model)

        rows = diagnose(load_cases(), fetch)
    print(format_report(rows, k=args.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
