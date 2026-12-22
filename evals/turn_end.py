"""말이 끝났는지 판단하는 판정기 비교 (#108).

후보는 jev-omni(OpenGateway)와 Jev(Vercel·Cloudflare), 기준선은 지금 LLM과 간단한 규칙이다.

evals/turn_end.jsonl의 지어낸 전사 문장을 판정기마다 하나씩 물어
정확도, 말 끊김 비율, 응답 시간을 잰다.
통화 코드는 쓰지 않는다. 절차와 결과 읽는 법: docs/bench/turn-end-detection.md

실행:
  uv run python -m evals.turn_end --quick
  uv run python -m evals.turn_end --out out/turn_end.json

키(환경변수 또는 .env): OPENGATEWAY_API_KEY / AI_GATEWAY_API_KEY /
  CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN /
  LLM_PROVIDER에 맞는 LLM 키. 없으면 그 판정기만 건너뛴다.
"""

import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import ai_hub, llm
from app.config import Settings
from app.errors import ProblemError
from app.language import Language
from evals.call_latency import percentile

CASES = Path(__file__).resolve().parent / "turn_end.jsonl"

Tag = Literal[
    "question",
    "statement",
    "request",
    "backchannel",
    "filler",
    "connective",
    "particle",
    "list",
    "number",
    "echo",
    "repair",
    "emergency",
]

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
# 지금 통화가 말 끝으로 보는 침묵(제공자 기본값, docs/bench/voice-listening-and-latency.md §3-3)
FALLBACK_MS = 1500
# 잘못된 키나 장애로 계속 실패하는 판정기는 여기서 그만 부른다
_MAX_CONSECUTIVE_FAILURES = 5
_QUICK_CALLS = 24
_PUNCTUATION = re.compile(r"[.,?!…。、？！]")

# 모델 ID·주소·요청 형식의 출처는 docs/bench/turn-end-detection.md에 있다
VERCEL_URL = "https://ai-gateway.vercel.sh/typesafe/v1/systemone"
VERCEL_MODEL = "typesafe-ai/jev"
CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run"
CLOUDFLARE_MODEL = "typesafe/jev"

# Sionic AI의 모델이다. 이름이 비슷할 뿐 TypeSafe의 Jev와 같은 모델이라고 보지 않는다
OPENGATEWAY_URL = "https://apis.opengateway.ai/v1/decisions"
OPENGATEWAY_MODEL = "sionic-ai/jev-omni"

# 입력 100만 토큰당 USD. 출력은 모두 무료다. 2026-12-22 확인, 바뀌면 --price로 덮어쓴다.
#   jev-omni: https://opengateway.ai/models/sionic-ai/jev-omni (정가 $0.126에서 90% 할인한 값)
#   Vercel: https://vercel.com/ai-gateway/models/typesafe-ai/jev
#   Cloudflare: https://developers.cloudflare.com/ai/models/typesafe/jev/
# MAIN_MODEL 단가는 확인하지 못해 비워 둔다
PRICES = {"rule": 0.0, "jev-omni": 0.0126, "jev-vercel": 0.042, "jev-cloudflare": 0.042}

# 판정 모델과 LLM에 같은 기준을 준다
_INSTRUCTIONS = (
    "A user on a phone call with an AI assistant has just paused. `user_so_far` is the live "
    "speech transcript of the user's current turn, in Korean, English, or Japanese. Punctuation "
    "comes from speech recognition and may be missing or wrong. `assistant_said`, if present, is "
    "what the assistant said right before. Has the user finished this turn, so that the "
    "assistant should reply now?"
)
_TRUE = "The utterance is complete as a reply, question, request, or statement in this context"
_FALSE = "The user is hesitating, listing, correcting themselves, or stopped mid-sentence"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    language: Language
    # 침묵이 생긴 순간까지의 전사
    text: str
    finished: bool
    tags: list[Tag]
    # 사람마다 판단이 다를 수 있는 문장. 정확도를 따로 낸다
    ambiguous: bool = False
    # 바로 앞에 AI가 한 말
    prev: str | None = None

    @property
    def punctuated(self) -> bool:
        return _PUNCTUATION.search(self.text) is not None


@dataclass(frozen=True)
class Answer:
    # 말이 끝났을 확률(0~1)
    probability: float
    # 응답의 usage. 없으면 None
    input_tokens: int | None = None


@dataclass(frozen=True)
class Judge:
    name: str
    model: str
    # False면 답이 0과 1뿐이라 문턱값 표를 내지 않는다
    probabilistic: bool
    # 실패는 예외로 알린다
    ask: Callable[[Case], Answer]


@dataclass(frozen=True)
class Outcome:
    case: Case
    # 실패하면 None
    probability: float | None
    ms: float
    # 새 연결로 보낸 요청. 시간 통계에서 뺀다
    cold: bool
    error: str | None = None
    input_tokens: int | None = None


@dataclass(frozen=True)
class RunResult:
    outcomes: dict[str, list[Outcome]]
    # 연속 실패로 그만 부른 판정기
    stopped: list[str]
    time_limit_hit: bool


@dataclass(frozen=True)
class Score:
    """비율은 답을 받은 문장만 센다. 셀 문장이 없으면 None이다."""

    answered: int
    accuracy: float | None
    # 덜 끝났는데 끝났다고 한 비율 (말 끊김)
    cut_rate: float | None
    # 끝났는데 아니라고 한 비율 (더 기다림)
    wait_rate: float | None


@dataclass(frozen=True)
class Latency:
    count: int
    p50_ms: float
    p90_ms: float
    p95_ms: float


@dataclass(frozen=True)
class Cost:
    usd_per_10k: float
    mean_input_tokens: float
    # usage가 없는 답이 섞여 글자 수로 어림한 토큰이 들어 있다
    estimated: bool


@dataclass(frozen=True)
class ThresholdRow:
    threshold: float
    score: Score
    saving_ms: dict[int, float | None]


@dataclass(frozen=True)
class JudgeReport:
    name: str
    model: str
    threshold: float
    clear: Score
    ambiguous: Score
    by_language: dict[str, Score]
    by_tag: dict[str, Score]
    by_punctuation: dict[str, Score]
    latency: Latency | None
    cold_ms: list[float]
    timeouts: int
    failures: int
    errors: dict[str, int]
    thresholds: list[ThresholdRow]
    # 추정값. 침묵 시간(ms) → 끝난 말 하나당 아끼는 평균 시간(ms)
    saving_ms: dict[int, float | None]
    # 단가를 모르면 None
    cost: Cost | None
    outcomes: list[Outcome] = field(repr=False)


# --- 시험 문장 ---


def load_cases(path: Path = CASES) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: 중복된 id가 있습니다")
    return cases


def order_cases(cases: Sequence[Case]) -> list[Case]:
    """앞에서 몇 개를 잘라도 언어·정답 비율이 전체와 비슷한 고정 순서로 섞는다."""
    groups: dict[tuple[str, bool, bool], list[Case]] = defaultdict(list)
    for case in cases:
        groups[(case.language, case.finished, case.ambiguous)].append(case)
    rng = random.Random(108)
    placed: list[tuple[float, str, Case]] = []
    for group in groups.values():
        rng.shuffle(group)
        placed += [((i + 0.5) / len(group), c.id, c) for i, c in enumerate(group)]
    return [case for _, _, case in sorted(placed, key=lambda p: p[:2])]


# --- 판정기 ---


def _state(case: Case) -> dict[str, str]:
    said = {"assistant_said": case.prev} if case.prev else {}
    return {**said, "user_so_far": case.text}


def _decision_input(case: Case) -> dict[str, Any]:
    question = {
        "type": "noul",
        "instructions": _INSTRUCTIONS,
        "criteria": {"true": _TRUE, "false": _FALSE},
    }
    return {"state": _state(case), "questions": {"finished": question}}


def _decide(client: httpx.Client, url: str, key: str, body: dict[str, Any]) -> Answer:
    """세 게이트웨이의 질문(noul)·응답 형식이 같다. 주소와 본문 봉투만 다르다."""
    response = client.post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
    response.raise_for_status()
    payload = response.json()
    # Cloudflare 모델 문서의 응답 예시에는 result 봉투가 없고 REST 안내의 예시에는 있어 둘 다 받는다
    payload = payload.get("result", payload)
    noul = payload["answers"]["finished"]["noul"]
    if isinstance(noul, bool) or not isinstance(noul, int | float) or not 0 <= noul <= 1:
        raise ValueError("noul이 0~1 숫자가 아닙니다")
    tokens = payload.get("usage", {}).get("input_tokens")
    return Answer(float(noul), tokens if isinstance(tokens, int) else None)


def ask_opengateway(client: httpx.Client, key: str, model: str, case: Case) -> Answer:
    return _decide(client, OPENGATEWAY_URL, key, {"model": model, **_decision_input(case)})


def ask_vercel(client: httpx.Client, key: str, model: str, case: Case) -> Answer:
    return _decide(client, VERCEL_URL, key, {"model": model, **_decision_input(case)})


def ask_cloudflare(
    client: httpx.Client, account_id: str, token: str, model: str, case: Case
) -> Answer:
    url = CLOUDFLARE_URL.format(account_id=account_id)
    return _decide(client, url, token, {"model": model, "input": _decision_input(case)})


def ask_llm(settings: Settings, case: Case) -> Answer:
    reply = llm.complete(
        settings,
        model=settings.main_model,
        system=f"{_INSTRUCTIONS}\nYES: {_TRUE}\nNO: {_FALSE}\nAnswer with only YES or NO.",
        prompt=json.dumps(_state(case), ensure_ascii=False),
    )
    word = reply.strip().strip(".").upper()
    if word not in ("YES", "NO"):
        raise ValueError("YES/NO가 아닌 답")
    return Answer(float(word == "YES"))


# ponytail: 끝말만 보는 규칙이다. 비교용 기준선이라 시험 문장에 맞춰 늘리지 않는다
# 일본어 て는 부탁(言って)과 이어질 말(思って)이 같아 넣지 않는다
_OPEN_ENDINGS: dict[Language, re.Pattern[str]] = {
    "ko": re.compile(
        r"(는데|은데|인데|던데|고|서|니까|지만|거나|려고|다가|면|랑|하고|을|를|에|의|는|은)$"
        r"|(^|\s)(음|그|그게|저기|그리고|근데|또|아니)$"
    ),
    "en": re.compile(
        r"\b(um|uh|like|so|and|but|or|because|if|to|the|a|an|my|of|with|in|on|for|wait)$",
        re.IGNORECASE,
    ),
    "ja": re.compile(r"(けど|から|ので|たら|えっと|その|あの|が|を|に|と|は|で|の)$"),
}


def ask_rule(case: Case) -> Answer:
    text = case.text.strip()
    if text.endswith(("?", "？", "!", "！")):
        return Answer(1.0, 0)
    if text.endswith(("...", "…", ",", "、")):
        return Answer(0.0, 0)
    return Answer(float(not _OPEN_ENDINGS[case.language].search(text.rstrip(".。"))), 0)


# --- 실행 ---


def _error_name(error: Exception) -> str:
    """오류 메시지에는 키나 응답 본문이 섞일 수 있어 종류만 남긴다."""
    if isinstance(error, httpx.TimeoutException):
        return "timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    if isinstance(error, ProblemError):
        return "timeout" if error.code == "UPSTREAM_TIMEOUT" else error.code
    return type(error).__name__


def run(
    judges: Sequence[Judge],
    cases: Sequence[Case],
    *,
    max_calls: int,
    max_seconds: float,
    timeout: float,
    clock: Callable[[], float] = time.perf_counter,
) -> RunResult:
    """문장마다 모든 판정기를 차례로 부른다. 도중에 끊겨도 판정기들이 거의 같은 문장을 본 상태다."""
    outcomes: dict[str, list[Outcome]] = {j.name: [] for j in judges}
    stopped: list[str] = []
    deadline = clock() + max_seconds
    for case in cases[:max_calls]:
        for judge in judges:
            if judge.name in stopped:
                continue
            if clock() >= deadline:
                return RunResult(outcomes, stopped, time_limit_hit=True)
            done = outcomes[judge.name]
            # 실패한 요청은 연결을 닫을 수 있어 바로 다음 요청도 새 연결로 본다
            cold = not done or done[-1].error is not None
            answer: Answer | None = None
            error: str | None = None
            started = clock()
            try:
                answer = judge.ask(case)
            except Exception as e:
                error = _error_name(e)
            elapsed = clock() - started
            if error is None and elapsed > timeout:
                answer, error = None, "timeout"
            done.append(
                Outcome(
                    case,
                    answer.probability if answer else None,
                    elapsed * 1000,
                    cold,
                    error,
                    answer.input_tokens if answer else None,
                )
            )
            recent = done[-_MAX_CONSECUTIVE_FAILURES:]
            if len(recent) == _MAX_CONSECUTIVE_FAILURES and all(o.error for o in recent):
                stopped.append(judge.name)
    return RunResult(outcomes, stopped, time_limit_hit=False)


# --- 채점 ---


def score(outcomes: Sequence[Outcome], threshold: float) -> Score:
    # (정답, 판정)
    pairs = [
        (o.case.finished, o.probability >= threshold) for o in outcomes if o.probability is not None
    ]
    open_calls = [said for truth, said in pairs if not truth]
    done_calls = [said for truth, said in pairs if truth]
    return Score(
        answered=len(pairs),
        accuracy=fmean(truth == said for truth, said in pairs) if pairs else None,
        cut_rate=fmean(open_calls) if open_calls else None,
        wait_rate=fmean(not said for said in done_calls) if done_calls else None,
    )


def summarize_latency(outcomes: Sequence[Outcome]) -> Latency | None:
    values = [o.ms for o in outcomes if not o.cold and o.error is None]
    if not values:
        return None
    p50, p90, p95 = (round(percentile(values, p), 1) for p in (50, 90, 95))
    return Latency(len(values), p50, p90, p95)


def estimate_saving_ms(
    outcomes: Sequence[Outcome], *, threshold: float, silence_ms: int
) -> float | None:
    """끝난 말 하나당 아끼는 평균 시간(추정).

    침묵 silence_ms 뒤에 판정하고, 끝났다고 하면 바로 답하고 아니면 FALLBACK_MS까지 기다린다고 본다.
    실패·늦은 판정은 0으로 센다. 새 연결과 애매한 문장은 뺀다.
    """
    savings = [
        max(0.0, FALLBACK_MS - silence_ms - o.ms)
        if o.probability is not None and o.probability >= threshold
        else 0.0
        for o in outcomes
        if o.case.finished and not o.case.ambiguous and not o.cold
    ]
    return round(fmean(savings), 1) if savings else None


def _guess_tokens(case: Case) -> int:
    """usage가 없을 때의 어림값: 영문 4글자, 한글·일본어 1글자를 토큰 하나로 본다."""
    text = json.dumps(_decision_input(case), ensure_ascii=False)
    ascii_count = sum(ch.isascii() for ch in text)
    return ascii_count // 4 + len(text) - ascii_count


def estimate_cost(outcomes: Sequence[Outcome], *, price: float | None) -> Cost | None:
    """판정 1만 번의 입력 토큰 비용. 답을 받은 호출의 평균 토큰으로 계산한다."""
    answered = [o for o in outcomes if o.error is None]
    if price is None or not answered:
        return None
    tokens = fmean(
        _guess_tokens(o.case) if o.input_tokens is None else o.input_tokens for o in answered
    )
    estimated = any(o.input_tokens is None for o in answered)
    return Cost(tokens * 10_000 * price / 1_000_000, round(tokens, 1), estimated)


def build_report(
    name: str,
    model: str,
    probabilistic: bool,
    outcomes: Sequence[Outcome],
    *,
    threshold: float,
    silences_ms: Sequence[int],
    price: float | None = None,
) -> JudgeReport:
    clear = [o for o in outcomes if not o.case.ambiguous]

    def grouped(keys: Callable[[Case], Sequence[str]]) -> dict[str, Score]:
        groups: dict[str, list[Outcome]] = defaultdict(list)
        for outcome in clear:
            for key in keys(outcome.case):
                groups[key].append(outcome)
        return {key: score(groups[key], threshold) for key in sorted(groups)}

    def savings(at: float) -> dict[int, float | None]:
        return {s: estimate_saving_ms(outcomes, threshold=at, silence_ms=s) for s in silences_ms}

    errors = Counter(o.error for o in outcomes if o.error is not None)
    return JudgeReport(
        name=name,
        model=model,
        threshold=threshold,
        clear=score(clear, threshold),
        ambiguous=score([o for o in outcomes if o.case.ambiguous], threshold),
        by_language=grouped(lambda c: [c.language]),
        by_tag=grouped(lambda c: c.tags),
        by_punctuation=grouped(lambda c: ["있음" if c.punctuated else "없음"]),
        latency=summarize_latency(outcomes),
        cold_ms=[round(o.ms, 1) for o in outcomes if o.cold and o.error is None],
        timeouts=errors["timeout"],
        failures=errors.total() - errors["timeout"],
        errors=dict(errors),
        thresholds=[ThresholdRow(t, score(clear, t), savings(t)) for t in THRESHOLDS]
        if probabilistic
        else [],
        saving_ms=savings(threshold),
        cost=estimate_cost(outcomes, price=price),
        outcomes=list(outcomes),
    )


# --- 출력 ---


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}ms"


def _cost(cost: Cost | None) -> str:
    if cost is None:
        return "- | -"
    mark = " (추정)" if cost.estimated and cost.usd_per_10k else ""
    return f"{cost.mean_input_tokens:.0f}{mark} | ${cost.usd_per_10k:.4f}{mark}"


_SCORE_HEAD = "문장 수 | 정확도 | 말 끊김 | 더 기다림"


def _cells(s: Score) -> str:
    return f"{s.answered} | {_pct(s.accuracy)} | {_pct(s.cut_rate)} | {_pct(s.wait_rate)}"


def _table(head: str, rows: Sequence[str]) -> str:
    divider = "|---" * (head.count("|") + 1) + "|"
    return "\n".join([f"| {head} |", divider, *(f"| {row} |" for row in rows)])


def format_report(reports: Sequence[JudgeReport], silences_ms: Sequence[int]) -> str:
    saving_head = " | ".join(f"절약(침묵 {s}ms)" for s in silences_ms)

    def savings(values: dict[int, float | None]) -> str:
        return " | ".join(_ms(values[s]) for s in silences_ms)

    latency_rows = []
    for r in reports:
        lat = r.latency
        p50, p90, p95 = (lat.p50_ms, lat.p90_ms, lat.p95_ms) if lat else (None, None, None)
        cold = ", ".join(_ms(ms) for ms in r.cold_ms) or "-"
        errors = ", ".join(f"{k} {v}" for k, v in r.errors.items()) or "-"
        latency_rows.append(
            f"{r.name} | {_ms(p50)} | {_ms(p90)} | {_ms(p95)} | {cold} "
            f"| {r.timeouts} | {r.failures} | {errors}"
        )
    parts = [
        "## 분명한 문장",
        _table(
            f"판정기 | 모델 | {_SCORE_HEAD}",
            [f"{r.name} | {r.model} | {_cells(r.clear)}" for r in reports],
        ),
        "## 애매한 문장 (참고용)",
        _table(f"판정기 | {_SCORE_HEAD}", [f"{r.name} | {_cells(r.ambiguous)}" for r in reports]),
        "## 응답 시간",
        _table(
            "판정기 | p50 | p90 | p95 | 새 연결(통계 제외) | 타임아웃 | 실패 | 오류 종류",
            latency_rows,
        ),
        f"## 예상 효과 (추정: 끝난 말 하나당 평균, 지금 {FALLBACK_MS}ms 기준)",
        _table(f"판정기 | {saving_head}", [f"{r.name} | {savings(r.saving_ms)}" for r in reports]),
        "## 판정 1만 번당 예상 비용 (입력 토큰만, `-`는 단가를 모름)",
        _table(
            "판정기 | 평균 입력 토큰 | 비용(USD)", [f"{r.name} | {_cost(r.cost)}" for r in reports]
        ),
    ]
    for r in reports:
        groups = {"언어": r.by_language, "문장부호": r.by_punctuation, "태그": r.by_tag}
        rows = [f"{g} | {k} | {_cells(s)}" for g, by in groups.items() for k, s in by.items()]
        parts += [f"## {r.name}: 종류별", _table(f"구분 | 값 | {_SCORE_HEAD}", rows)]
        if r.thresholds:
            parts += [
                f"## {r.name}: 문턱값별 (절약은 추정)",
                _table(
                    f"문턱값 | {_SCORE_HEAD} | {saving_head}",
                    [
                        f"{t.threshold} | {_cells(t.score)} | {savings(t.saving_ms)}"
                        for t in r.thresholds
                    ],
                ),
            ]
    return "\n\n".join(parts)


# --- CLI ---


class _GatewayEnv(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    opengateway_api_key: SecretStr = SecretStr("")
    ai_gateway_api_key: SecretStr = SecretStr("")
    cloudflare_account_id: str = ""
    cloudflare_api_token: SecretStr = SecretStr("")


JUDGES = ("rule", "jev-omni", "jev-vercel", "jev-cloudflare", "llm")


def _build_judges(
    names: Sequence[str], client: httpx.Client, *, vercel_model: str, cloudflare_model: str
) -> list[Judge]:
    """키가 있는 판정기만 만들고 나머지는 이유를 출력한다."""
    env = _GatewayEnv()
    settings = Settings(service_token=SecretStr(os.environ.get("SERVICE_TOKEN") or "eval"))
    opengateway_key = env.opengateway_api_key.get_secret_value()
    gateway_key = env.ai_gateway_api_key.get_secret_value()
    account_id, token = env.cloudflare_account_id, env.cloudflare_api_token.get_secret_value()
    llm_key_name, llm_key = (
        ("AI_HUB_API_KEY", settings.ai_hub_api_key)
        if settings.llm_provider == "ai_hub"
        else ("ANTHROPIC_API_KEY", settings.anthropic_api_key)
    )
    available: dict[str, tuple[Judge, list[str]]] = {
        "rule": (Judge("rule", "끝말 규칙", False, ask_rule), []),
        "jev-omni": (
            Judge(
                "jev-omni",
                OPENGATEWAY_MODEL,
                True,
                lambda c: ask_opengateway(client, opengateway_key, OPENGATEWAY_MODEL, c),
            ),
            [] if opengateway_key else ["OPENGATEWAY_API_KEY"],
        ),
        "jev-vercel": (
            Judge(
                "jev-vercel",
                vercel_model,
                True,
                lambda c: ask_vercel(client, gateway_key, vercel_model, c),
            ),
            [] if gateway_key else ["AI_GATEWAY_API_KEY"],
        ),
        "jev-cloudflare": (
            Judge(
                "jev-cloudflare",
                cloudflare_model,
                True,
                lambda c: ask_cloudflare(client, account_id, token, cloudflare_model, c),
            ),
            [
                name
                for name, value in (
                    ("CLOUDFLARE_ACCOUNT_ID", account_id),
                    ("CLOUDFLARE_API_TOKEN", token),
                )
                if not value
            ],
        ),
        "llm": (
            Judge("llm", settings.main_model, False, lambda c: ask_llm(settings, c)),
            [] if llm_key else [llm_key_name],
        ),
    }
    judges = []
    for name in names:
        judge, missing = available[name]
        if missing:
            print(f"SKIP: {', '.join(missing)}가 설정되지 않아 {name} 판정기를 건너뜁니다.")
        else:
            judges.append(judge)
    return judges


def _price(value: str) -> tuple[str, float]:
    name, _, usd = value.partition("=")
    price = float(usd)
    if name not in JUDGES or not math.isfinite(price) or price < 0:
        raise ValueError
    return name, price


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="말이 끝났는지 판단하는 판정기 비교 (#108)")
    parser.add_argument("--judges", nargs="+", choices=JUDGES, default=list(JUDGES))
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"판정기마다 {_QUICK_CALLS}문장, 전체 60초로 줄인다. 아래 두 인자가 우선한다",
    )
    parser.add_argument("--max-calls", type=int, help="판정기마다 호출 수 상한 (기본: 전체)")
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="전체 실행 시간 상한(초, 기본 600). 이미 보낸 호출은 끝까지 기다린다",
    )
    parser.add_argument("--timeout", type=float, default=3.0, help="호출 하나의 제한 시간(초)")
    parser.add_argument("--threshold", type=float, default=0.5, help="끝났다고 볼 최소 확률")
    parser.add_argument(
        "--silence-ms",
        type=int,
        nargs="+",
        default=[400, 600, 800],
        help="예상 효과를 계산할 판정 전 침묵 시간(ms)",
    )
    parser.add_argument("--vercel-model", default=VERCEL_MODEL)
    parser.add_argument("--cloudflare-model", default=CLOUDFLARE_MODEL)
    parser.add_argument(
        "--price",
        type=_price,
        action="append",
        default=[],
        metavar="판정기=USD",
        help="입력 100만 토큰당 단가를 덮어쓴다 (예: jev-omni=0.126)",
    )
    parser.add_argument("--out", type=Path, help="결과 JSON 저장 경로")
    return parser


async def _run_with_shared_clients(run_all: Callable[[], RunResult]) -> RunResult:
    # 통화 서버처럼 AI Hub 연결을 재사용해야 LLM 시간이 Jev와 같은 조건이 된다
    async with ai_hub.shared_clients():
        return run_all()


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cases = order_cases(load_cases())
    max_calls = args.max_calls or (_QUICK_CALLS if args.quick else len(cases))
    max_seconds = args.max_seconds or (60.0 if args.quick else 600.0)

    # LLM 호출이 사이에 끼어도 연결이 남게 유지 시간을 늘린다
    limits = httpx.Limits(keepalive_expiry=60)
    with httpx.Client(timeout=args.timeout, limits=limits) as client:
        judges = _build_judges(
            args.judges,
            client,
            vercel_model=args.vercel_model,
            cloudflare_model=args.cloudflare_model,
        )
        if not judges:
            print("실행할 판정기가 없습니다.")
            return 0
        planned = min(max_calls, len(cases))
        print(f"판정기 {len(judges)}개 × 문장 {planned}개, 최대 {max_seconds:.0f}초")
        result = asyncio.run(
            _run_with_shared_clients(
                lambda: run(
                    judges,
                    cases,
                    max_calls=max_calls,
                    max_seconds=max_seconds,
                    timeout=args.timeout,
                )
            )
        )

    prices = PRICES | dict(args.price)
    reports = [
        build_report(
            j.name,
            j.model,
            j.probabilistic,
            result.outcomes[j.name],
            threshold=args.threshold,
            silences_ms=args.silence_ms,
            price=prices.get(j.name),
        )
        for j in judges
    ]
    print()
    print(format_report(reports, args.silence_ms))
    print()
    if result.time_limit_hit:
        print(f"주의: 시간 상한 {max_seconds:.0f}초에 닿아 일부 문장만 쟀습니다.")
    for name in result.stopped:
        print(f"주의: {name}은(는) {_MAX_CONSECUTIVE_FAILURES}번 연속 실패해 중단했습니다.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timeLimitHit": result.time_limit_hit,
            "stopped": result.stopped,
            "reports": [
                {**asdict(r), "outcomes": [_outcome_json(o) for o in r.outcomes]} for r in reports
            ],
        }
        args.out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"결과 저장: {args.out}")
    return 1 if result.stopped else 0


def _outcome_json(outcome: Outcome) -> dict[str, Any]:
    return {
        "id": outcome.case.id,
        "text": outcome.case.text,
        "finished": outcome.case.finished,
        "ambiguous": outcome.case.ambiguous,
        "probability": outcome.probability,
        "ms": round(outcome.ms, 1),
        "newConnection": outcome.cold,
        "inputTokens": outcome.input_tokens,
        "error": outcome.error,
    }


if __name__ == "__main__":
    sys.exit(main())
