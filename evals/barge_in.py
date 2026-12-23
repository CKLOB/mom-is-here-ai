"""끼어든 말인지 판단하는 모델의 문턱값 고르기 (#219).

evals/barge_in.jsonl의 지어낸 말을 통화와 같은 질문으로 jev-omni에 하나씩 묻고, 문턱값마다 잘못 멈춘
비율과 놓친 비율, 응답 시간을 잰다. 절차와 읽는 법: docs/bench/barge-in.md

실행: uv run python -m evals.barge_in [--threshold 0.5] [--max-calls 20]
키(환경변수 또는 .env): OPENGATEWAY_API_KEY. 없으면 건너뛴다. 60초에 멈춘다.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.calls import turn_end
from app.language import Language
from evals.call_latency import percentile

CASES = Path(__file__).resolve().parent / "barge_in.jsonl"
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_MAX_SECONDS = 60.0
# 이만큼 연속으로 실패하면 키나 서비스 문제로 보고 그만 부른다
_MAX_CONSECUTIVE_FAILURES = 5

# 앞의 넷은 멈춰야 하는 말, 뒤의 셋은 계속 말해야 하는 말이다
Kind = Literal["question", "correction", "topic", "unfinished", "backchannel", "self_talk", "aside"]
_CUTS_IN: tuple[Kind, ...] = ("question", "correction", "topic", "unfinished")


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    language: Language
    kind: Kind
    text: str

    @property
    def cuts_in(self) -> bool:
        return self.kind in _CUTS_IN


@dataclass(frozen=True)
class Outcome:
    case: Case
    # 실패하면 None
    probability: float | None
    ms: float
    error: str | None = None

    def stops(self, threshold: float) -> bool:
        """통화가 멈추는지. 문항은 모두 규칙이 새 말로 보므로, 늦거나 실패하면 멈춘다."""
        late = self.ms > turn_end.CUT_IN_WAIT_SECONDS * 1000
        return self.probability is None or late or self.probability >= threshold


def load_cases() -> list[Case]:
    lines = CASES.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines]


def ask(client: httpx.Client, key: str, case: Case) -> Outcome:
    """오류 메시지에는 키나 본문이 섞일 수 있어 종류만 남긴다."""
    began = time.perf_counter()
    probability, error = None, None
    try:
        response = client.post(
            turn_end.URL,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": turn_end.MODEL,
                **turn_end.decision({"user_so_far": case.text}, turn_end.CUTS_IN),
            },
        )
        response.raise_for_status()
        probability = turn_end.read_probability(response.json(), turn_end.CUTS_IN)
    except httpx.HTTPStatusError as e:
        error = f"HTTP {e.response.status_code}"
    except Exception as e:  # noqa: BLE001 - 한 문항이 실패해도 나머지를 잰다
        error = type(e).__name__
    return Outcome(case, probability, (time.perf_counter() - began) * 1000, error)


def rates(outcomes: Sequence[Outcome], threshold: float) -> tuple[float | None, float | None]:
    """(잘못 멈춘 비율, 놓친 비율)."""
    wrong = [o.stops(threshold) for o in outcomes if not o.case.cuts_in]
    missed = [not o.stops(threshold) for o in outcomes if o.case.cuts_in]
    return fmean(wrong) if wrong else None, fmean(missed) if missed else None


def format_report(outcomes: Sequence[Outcome], threshold: float) -> str:
    def row(name: object, of: Sequence[Outcome], at: float) -> str:
        cells = ("-" if r is None else f"{r:.0%}" for r in rates(of, at))
        return f"| {name} | {len(of)} | {' | '.join(cells)} |"

    def table(title: str, rows: Sequence[str]) -> str:
        head = f"| {title} | 문항 | 잘못 멈춤 | 놓침 |\n|---|---|---|---|"
        return "\n".join([head, *rows])

    def grouped(key: Callable[[Case], str]) -> list[str]:
        names = dict.fromkeys(key(o.case) for o in outcomes)
        return [row(n, [o for o in outcomes if key(o.case) == n], threshold) for n in names]

    # 첫 요청은 새 연결이라 시간에서 뺀다
    times = [o.ms for o in outcomes[1:] if o.error is None]
    p50, p95 = (percentile(times, p) for p in (50, 95)) if times else (0.0, 0.0)
    limit = turn_end.CUT_IN_WAIT_SECONDS * 1000
    late = sum(o.error is None and o.ms > limit for o in outcomes)
    errors = [o.error for o in outcomes if o.error]
    return "\n\n".join(
        [
            table("문턱값", [row(t, outcomes, t) for t in THRESHOLDS]),
            f"문턱값 {threshold}에서:",
            table("언어", grouped(lambda c: c.language)),
            table("종류", grouped(lambda c: c.kind)),
            f"응답 p50 {p50:.0f}ms, p95 {p95:.0f}ms, {limit:.0f}ms 넘음 {late}, "
            f"실패 {len(errors)} {sorted(set(errors))}",
        ]
    )


class _Env(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    opengateway_api_key: SecretStr = SecretStr("")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="끼어든 말 판단의 문턱값 고르기 (#219)")
    parser.add_argument("--threshold", type=float, default=turn_end.CUT_IN_THRESHOLD)
    parser.add_argument("--max-calls", type=int, help="호출 수 상한 (기본: 전체)")
    args = parser.parse_args(argv)
    key = _Env().opengateway_api_key.get_secret_value()
    if not key:
        print("SKIP: OPENGATEWAY_API_KEY가 없어 건너뜁니다.")
        return 0
    # 앞에서 잘라도 언어와 종류가 섞이게 문항 번호 순으로 부른다
    cases = sorted(load_cases(), key=lambda c: c.id.rpartition("-")[2])[: args.max_calls]
    outcomes: list[Outcome] = []
    deadline = time.perf_counter() + _MAX_SECONDS
    with httpx.Client(timeout=3.0) as client:
        for case in cases:
            recent = outcomes[-_MAX_CONSECUTIVE_FAILURES:]
            failing = len(recent) == _MAX_CONSECUTIVE_FAILURES and all(o.error for o in recent)
            if failing or time.perf_counter() > deadline:
                print(f"주의: 연속 실패나 시간 상한으로 {len(outcomes)}문항만 쟀습니다.")
                break
            outcomes.append(ask(client, key, case))
    print(format_report(outcomes, args.threshold))
    return 1 if outcomes and all(o.error for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
