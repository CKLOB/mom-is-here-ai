"""지금 임베딩 모델(AI Hub)과 옮길 모델(OpenGateway)의 hit@k, MRR, 지연을 비교한다 (#168).

실행: uv run python -m evals.embedding_migration [--dry-run] [--dimensions 2048 4096]
공통 지식 원본과 evals/questions.jsonl만 보내고 DB는 쓰지 않는다. AI Hub는 운영과 하루 한도를
나눠 쓴다.
"""

import argparse
import signal
import statistics
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import FrameType

from pydantic import SecretStr

from app.config import Settings
from app.errors import ProblemError
from app.knowledge.embedding import Embed, EmbedInput, get_embedder
from app.knowledge.sources import chunk_text, load_sources
from evals.cases import load_cases
from evals.compare_embeddings import KNOWLEDGE_DIR, evaluate_model

NEW_MODEL = "sionic-ai/comsat-embed-ko-8b-preview"
# 100만 토큰당 USD (https://apis.opengateway.ai/v1/models, 2026-12-23 확인)
NEW_PRICE = 0.08
# 검색어 앞에 붙는 지시문의 토큰 몫
_PREFIX_TOKENS = 192


class _TimeUp(Exception):
    pass


@contextmanager
def _time_limit(seconds: float) -> Iterator[None]:
    """응답을 기다리는 중에도 끊는다."""

    def stop(signum: int, frame: FrameType | None) -> None:
        raise _TimeUp

    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@dataclass
class _OneByOne:
    """검색어를 앱처럼 하나씩 보내고 걸린 시간을 모은다."""

    embed: Embed
    query_ms: list[float] = field(default_factory=list)

    def __call__(self, texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        if input_type == "document":
            return self.embed(texts, input_type)
        vectors = []
        for text in texts:
            started = time.perf_counter()
            vectors += self.embed([text], input_type)
            self.query_ms.append((time.perf_counter() - started) * 1000)
        return vectors


def _settings() -> Settings:
    return Settings(service_token=SecretStr("eval"))


def _has(key: SecretStr | None) -> bool:
    return bool(key and key.get_secret_value())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="임베딩 모델 이전 비교 (#168)")
    parser.add_argument("--dimensions", type=int, nargs="+", choices=(2048, 4096))
    parser.add_argument("--no-baseline", action="store_true", help="AI Hub를 부르지 않는다")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-cost", type=float, default=0.05, help="비용 상한(USD)")
    parser.add_argument("--max-seconds", type=float, default=55, help="전체 시간 상한(초)")
    parser.add_argument("--dry-run", action="store_true", help="계획만 출력한다. 키가 없어도 된다")
    args = parser.parse_args(argv)

    chunks, cases = load_sources(KNOWLEDGE_DIR), load_cases()
    questions = [c.question for c in cases if c.chunks]
    base = _settings()

    def variant(provider: str, model: str, dimensions: int) -> Settings:
        return base.model_copy(
            update={
                "embedding_provider": provider,
                "embedding_model": model,
                "embedding_dimensions": dimensions,
            }
        )

    plan: list[Settings] = []
    if not args.no_baseline:
        if args.dry_run or _has(base.ai_hub_api_key):
            plan.append(variant("ai_hub", "embeddinggemma-2", 768))
        else:
            print("SKIP: AI_HUB_API_KEY가 없어 지금 모델을 건너뜁니다.")
    if args.dry_run or _has(base.opengateway_api_key):
        plan += [variant("opengateway", NEW_MODEL, d) for d in args.dimensions or (2048, 4096)]
    else:
        print("SKIP: OPENGATEWAY_API_KEY가 없어 새 모델을 건너뜁니다.")
    if not plan:
        return 0

    # 토큰 하나는 1바이트 이상이라 바이트 수가 토큰 수의 상한이다
    tokens = sum(len(chunk_text(c).encode()) for c in chunks)
    tokens += sum(len(q.encode()) + _PREFIX_TOKENS for q in questions)
    paid = sum(s.embedding_provider == "opengateway" for s in plan)
    cost = paid * tokens * NEW_PRICE / 1_000_000
    for s in plan:
        print(f"{s.embedding_model} {s.embedding_dimensions}차원")
    print(f"모델마다 문서 {len(chunks)}건을 묶어서, 질문 {len(questions)}건을 하나씩 보냅니다.")
    print(f"최대 비용 ${cost:.4f} (AI Hub 제외), 상한 ${args.max_cost:g}")
    if cost > args.max_cost:
        print("최대 비용이 상한을 넘어 부르지 않습니다.")
        return 1
    if args.dry_run:
        return 0

    rows, failures = [], []
    try:
        with _time_limit(args.max_seconds):
            for s in plan:
                name = f"`{s.embedding_model}` {s.embedding_dimensions}"
                embed = _OneByOne(get_embedder(s))
                try:
                    result = evaluate_model(name, chunks, cases, embed, k=args.k)
                except ProblemError as e:
                    failures.append(f"실패: {name}: {e.code}")
                    continue
                p90 = statistics.quantiles(embed.query_ms, n=10)[-1]
                rows.append(
                    f"| {name} | {result.report.hit_at_k:.3f} | {result.report.mrr:.3f} "
                    f"| {statistics.median(embed.query_ms):.0f} | {p90:.0f} "
                    f"| {result.doc_embed_ms:.0f} | {', '.join(result.report.misses) or '-'} |"
                )
    except _TimeUp:
        failures.append(f"{args.max_seconds:g}초 상한에 닿아 멈췄습니다. 끝난 모델만 보여 줍니다.")
    if rows:
        k = args.k
        print(
            f"\n| 모델·차원 | hit@{k} | MRR@{k} | 질의 p50(ms) | p90(ms) | 문서(ms) | 놓친 질문 |"
        )
        print("|---|---:|---:|---:|---:|---:|---|", *rows, sep="\n")
    print(*failures, sep="\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
