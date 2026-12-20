"""Voyage 후보 임베딩 모델을 한 번에 비교 평가한다 (ADR 0005, #31).

실행: VOYAGE_API_KEY=<키> uv run python -m evals.compare_embeddings [--models ...] [--k 5]
DB 없이 메모리 코사인 유사도로 pgvector(`<=>`) 전수 검색과 같은 순위를 낸다.
"""

import argparse
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.errors import ProblemError
from app.knowledge.embedding import Embed, create_voyage_embedder
from app.knowledge.sources import Chunk, chunk_text, load_sources
from evals.cases import QUESTIONS, Case, load_cases
from evals.retrieval import RetrievalReport, score_retrieval

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"

DEFAULT_MODELS: tuple[str, ...] = (
    "voyage-4-large",
    "voyage-4",
    "voyage-4-lite",
    "voyage-3.5",
    "voyage-3.5-lite",
)


class _VoyageEnv(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    voyage_api_key: SecretStr | None = None


@dataclass(frozen=True)
class ModelResult:
    model: str
    dimensions: int
    report: RetrievalReport
    doc_embed_ms: float
    query_embed_ms: float


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def evaluate_model(
    model: str,
    chunks: Sequence[Chunk],
    cases: Sequence[Case],
    embed: Embed,
    k: int = 5,
) -> ModelResult:
    """청크와 평가셋 질문을 임베딩하고 코사인 유사도 순위로 hit@k·MRR@k를 잰다."""
    doc_start = time.perf_counter()
    doc_vectors = embed([chunk_text(c) for c in chunks], "document") if chunks else []
    doc_embed_ms = (time.perf_counter() - doc_start) * 1000

    scored_cases = [c for c in cases if c.chunks]
    query_start = time.perf_counter()
    query_vectors = embed([c.question for c in scored_cases], "query") if scored_cases else []
    query_embed_ms = (time.perf_counter() - query_start) * 1000

    ranked_by_question: dict[str, list[str]] = {}
    for case, q_vec in zip(scored_cases, query_vectors, strict=True):
        scored_chunks = [
            (_cosine_similarity(q_vec, d_vec), chunk.id)
            for chunk, d_vec in zip(chunks, doc_vectors, strict=True)
        ]
        # 동점일 때 청크 id 오름차순으로 고정해 재현성을 지킨다
        scored_chunks.sort(key=lambda item: (-item[0], item[1]))
        ranked_by_question[case.question] = [chunk_id for _, chunk_id in scored_chunks]

    report = score_retrieval(cases, lambda q: ranked_by_question.get(q, []), k=k)
    dimensions = len(doc_vectors[0]) if doc_vectors else 0
    return ModelResult(
        model=model,
        dimensions=dimensions,
        report=report,
        doc_embed_ms=doc_embed_ms,
        query_embed_ms=query_embed_ms,
    )


def compare_models(
    models: Sequence[str],
    chunks: Sequence[Chunk],
    cases: Sequence[Case],
    embedder_factory: Callable[[str], Embed],
    k: int = 5,
) -> tuple[list[ModelResult], list[tuple[str, str]]]:
    """후보 모델을 차례로 평가한다. 실패한 모델은 오류 목록에 남기고 나머지를 계속 돈다."""
    results: list[ModelResult] = []
    errors: list[tuple[str, str]] = []
    for model in models:
        try:
            results.append(evaluate_model(model, chunks, cases, embedder_factory(model), k=k))
        except ProblemError as e:
            errors.append((model, f"{e.code}: {e.detail}"))
    return results, errors


def format_markdown_table(results: Sequence[ModelResult], k: int) -> str:
    """ADR 0005에 바로 붙일 수 있는 마크다운 표로 정리한다."""
    lines = [
        f"| 모델 | 차원 | hit@{k} | MRR@{k} | 문서 임베딩(ms) | 질의 임베딩(ms) | 놓친 질문 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        misses = ", ".join(r.report.misses) if r.report.misses else "-"
        lines.append(
            f"| `{r.model}` | {r.dimensions} | {r.report.hit_at_k:.3f} | {r.report.mrr:.3f} "
            f"| {r.doc_embed_ms:.0f} | {r.query_embed_ms:.0f} | {misses} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Voyage 후보 임베딩 모델의 검색 품질(hit@k·MRR@k)과 지연을 한 번에 비교한다"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help=f"비교할 모델 목록 (기본: {' '.join(DEFAULT_MODELS)})",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--knowledge-dir", type=Path, default=KNOWLEDGE_DIR)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    args = parser.parse_args(argv)

    env = _VoyageEnv()
    if env.voyage_api_key is None or not env.voyage_api_key.get_secret_value().strip():
        print(
            "VOYAGE_API_KEY가 설정되지 않았습니다. 환경변수 또는 .env에 키를 넣은 뒤 실행하세요.",
            file=sys.stderr,
        )
        return 1

    api_key = env.voyage_api_key.get_secret_value()
    chunks = load_sources(args.knowledge_dir)
    cases = load_cases(args.questions)
    scored_count = sum(1 for c in cases if c.chunks)
    skipped = [c.id for c in cases if not c.chunks]

    results, errors = compare_models(
        args.models,
        chunks,
        cases,
        embedder_factory=lambda m: create_voyage_embedder(m, api_key=api_key),
        k=args.k,
    )

    print(f"대상: 청크 {len(chunks)}건, 채점 문항 {scored_count}건 (제외 {len(skipped)}건)")
    if results:
        print()
        print(format_markdown_table(results, args.k))
    if skipped:
        print()
        print("정답 청크가 없어 뺀 질문:", ", ".join(skipped))
    for model, detail in errors:
        print(f"실패 [{model}]: {detail}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
