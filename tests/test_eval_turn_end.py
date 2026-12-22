import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import count
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app import llm
from app.config import Settings
from app.errors import ProblemError
from evals import turn_end
from evals.turn_end import (
    Answer,
    Case,
    Judge,
    Outcome,
    ask_cloudflare,
    ask_llm,
    ask_opengateway,
    ask_rule,
    ask_vercel,
    build_report,
    estimate_cost,
    estimate_saving_ms,
    load_cases,
    main,
    order_cases,
    run,
    summarize_latency,
)

SECRET = "sk-super-secret"
CASE = Case(id="c", language="ko", text="응", finished=True, tags=["backchannel"], prev="넣었어?")


def _case(id: str, finished: bool, *, ambiguous: bool = False, text: str = "말") -> Case:
    return Case(
        id=id, language="ko", text=text, finished=finished, tags=["filler"], ambiguous=ambiguous
    )


def _outcome(
    finished: bool,
    probability: float | None,
    *,
    ambiguous: bool = False,
    ms: float = 100.0,
    cold: bool = False,
    error: str | None = None,
) -> Outcome:
    return Outcome(_case("x", finished, ambiguous=ambiguous), probability, ms, cold, error)


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- 시험 문장 ---


def test_dataset_is_balanced_and_covers_both_punctuation_styles() -> None:
    cases = load_cases()
    clear = [c for c in cases if not c.ambiguous]
    by_language = Counter(c.language for c in cases)
    assert by_language["ko"] >= 100
    assert by_language["en"] >= 20
    assert by_language["ja"] >= 20
    for language in by_language:
        labels = Counter(c.finished for c in clear if c.language == language)
        assert abs(labels[True] - labels[False]) <= 2
        for finished in (True, False):
            styles = {
                c.punctuated for c in clear if c.language == language and c.finished == finished
            }
            assert styles == {True, False}
    # 전화번호처럼 긴 숫자를 넣지 않는다
    assert not [c.id for c in cases if re.search(r"\d{3,}", c.text)]


def test_order_keeps_label_and_language_mix_in_any_prefix() -> None:
    cases = load_cases()
    first = order_cases(cases)[:24]
    assert order_cases(cases)[:24] == first
    assert {c.language for c in first} == {"ko", "en", "ja"}
    labels = Counter(c.finished for c in first if not c.ambiguous)
    assert abs(labels[True] - labels[False]) <= 3


# --- 채점 ---


def test_score_splits_cut_and_wait_and_keeps_ambiguous_apart() -> None:
    outcomes = [
        _outcome(True, 0.9),
        _outcome(True, 0.2),  # 끝났는데 아니라고 함
        _outcome(False, 0.8),  # 말 끊김
        _outcome(False, 0.1),
        _outcome(False, 0.1),
        _outcome(False, None, error="timeout"),
        _outcome(False, 0.9, ambiguous=True),
    ]
    report = build_report("j", "m", True, outcomes, threshold=0.5, silences_ms=[600])
    assert report.clear.answered == 5
    assert report.clear.accuracy == pytest.approx(3 / 5)
    assert report.clear.cut_rate == pytest.approx(1 / 3)
    assert report.clear.wait_rate == pytest.approx(1 / 2)
    assert report.ambiguous.answered == 1
    assert report.ambiguous.cut_rate == 1.0
    assert report.by_tag["filler"].answered == 5
    assert (report.timeouts, report.failures) == (1, 0)


def test_threshold_boundary_counts_as_finished_and_table_only_with_probability() -> None:
    outcomes = [_outcome(True, 0.7), _outcome(False, 0.7)]
    report = build_report("j", "m", True, outcomes, threshold=0.7, silences_ms=[600])
    assert report.clear.cut_rate == 1.0
    rows = {r.threshold: r.score for r in report.thresholds}
    assert (rows[0.7].cut_rate, rows[0.8].cut_rate) == (1.0, 0.0)
    assert (rows[0.7].wait_rate, rows[0.8].wait_rate) == (0.0, 1.0)
    assert (
        build_report("j", "m", False, outcomes, threshold=0.5, silences_ms=[600]).thresholds == []
    )


def test_rates_are_none_when_nothing_was_answered() -> None:
    report = build_report(
        "j", "m", True, [_outcome(True, None, error="HTTP 500")], threshold=0.5, silences_ms=[600]
    )
    assert report.clear.accuracy is None
    assert report.latency is None
    assert report.failures == 1


def test_latency_excludes_new_connections_and_failures() -> None:
    outcomes = [_outcome(True, 1.0, ms=9000, cold=True), _outcome(True, None, ms=5000, error="x")]
    outcomes += [_outcome(True, 1.0, ms=float(ms)) for ms in range(0, 101, 10)]
    latency = summarize_latency(outcomes)
    assert latency is not None
    assert (latency.count, latency.p50_ms, latency.p90_ms, latency.p95_ms) == (11, 50, 90, 95)


def test_saving_counts_only_correct_finishes_before_the_fallback() -> None:
    outcomes = [
        _outcome(True, 0.9, ms=200),  # 1500 - (600 + 200) = 700
        _outcome(True, 0.1, ms=200),  # 기다림 → 0
        _outcome(True, 0.9, ms=2000),  # 1.5초보다 늦음 → 0
        _outcome(True, None, ms=3000, error="timeout"),  # 0
        _outcome(True, 0.9, ms=1, cold=True),  # 새 연결 제외
        _outcome(False, 0.9, ms=200),  # 말 끊김은 절약이 아니다
        _outcome(True, 0.9, ms=200, ambiguous=True),
    ]
    assert estimate_saving_ms(outcomes, threshold=0.5, silence_ms=600) == pytest.approx(175)
    assert estimate_saving_ms([], threshold=0.5, silence_ms=600) is None


def test_cost_uses_reported_tokens_and_marks_estimates() -> None:
    case = _case("a", True)
    reported = [Outcome(case, 1.0, 1, False, input_tokens=t) for t in (200, 400)]
    failed = Outcome(case, None, 1, False, "timeout")
    cost = estimate_cost([*reported, failed], price=0.05)
    # 평균 300토큰 × 1만 번 × $0.05 / 100만
    assert cost is not None
    assert cost.usd_per_10k == pytest.approx(0.15)
    assert (cost.mean_input_tokens, cost.estimated) == (300, False)

    guessed = estimate_cost([*reported, Outcome(case, 1.0, 1, False)], price=0.05)
    assert guessed is not None
    assert guessed.estimated
    assert estimate_cost(reported, price=None) is None
    assert estimate_cost([failed], price=0.05) is None


# --- 실행: 상한과 오류 처리 ---


def _ticking(step: float) -> Callable[[], float]:
    ticks = count()
    return lambda: next(ticks) * step


def test_run_marks_first_request_and_request_after_failure_as_new_connection() -> None:
    answers: Iterator[float | Exception] = iter([1.0, 1.0, httpx.ReadTimeout("t"), 1.0, 1.0])

    def ask(case: Case) -> Answer:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return Answer(answer)

    cases = [_case(str(i), True) for i in range(5)]
    result = run([Judge("j", "m", True, ask)], cases, max_calls=5, max_seconds=60, timeout=3)
    assert [o.cold for o in result.outcomes["j"]] == [True, False, False, True, False]
    assert result.outcomes["j"][2].error == "timeout"


def test_run_stops_at_call_and_time_limits() -> None:
    cases = [_case(str(i), True) for i in range(10)]
    judge = Judge("j", "m", True, lambda _: Answer(1.0))
    limited = run([judge], cases, max_calls=3, max_seconds=60, timeout=3)
    assert len(limited.outcomes["j"]) == 3
    assert not limited.time_limit_hit

    timed = run([judge], cases, max_calls=10, max_seconds=5, timeout=3, clock=_ticking(1))
    assert 0 < len(timed.outcomes["j"]) < 10
    assert timed.time_limit_hit


def test_run_counts_late_answers_as_timeout() -> None:
    result = run(
        [Judge("j", "m", True, lambda _: Answer(1.0))],
        [_case("a", True)],
        max_calls=1,
        max_seconds=60,
        timeout=3,
        clock=_ticking(4),
    )
    outcome = result.outcomes["j"][0]
    assert (outcome.error, outcome.probability) == ("timeout", None)


def test_run_drops_a_judge_that_keeps_failing_and_continues_others() -> None:
    def broken(case: Case) -> Answer:
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x")

    judges = [Judge("bad", "m", True, broken), Judge("good", "m", True, lambda _: Answer(1.0))]
    cases = [_case(str(i), True) for i in range(9)]
    result = run(judges, cases, max_calls=9, max_seconds=60, timeout=3)
    assert [o.error for o in result.outcomes["bad"]] == ["UPSTREAM_UNAVAILABLE"] * 5
    assert len(result.outcomes["good"]) == 9
    assert result.stopped == ["bad"]


# --- 판정기 ---


def test_vercel_request_and_response_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://ai-gateway.vercel.sh/typesafe/v1/systemone"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        body = json.loads(request.content)
        assert body["model"] == "typesafe-ai/jev"
        assert body["state"] == {"assistant_said": "넣었어?", "user_so_far": "응"}
        assert body["questions"]["finished"]["type"] == "noul"
        return httpx.Response(
            200,
            json={
                "answers": {"finished": {"type": "noul", "noul": 0.93}},
                "usage": {"input_tokens": 300, "output_tokens": 20},
            },
        )

    assert ask_vercel(_client(handler), SECRET, "typesafe-ai/jev", CASE) == Answer(0.93, 300)


@pytest.mark.parametrize("wrapped", [True, False])
def test_cloudflare_request_and_both_response_shapes(wrapped: bool) -> None:
    answer = {"answers": {"finished": {"type": "noul", "noul": 0}}}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.cloudflare.com/client/v4/accounts/acc/ai/run"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        body = json.loads(request.content)
        assert body["model"] == "typesafe/jev"
        assert set(body["input"]) == {"state", "questions"}
        return httpx.Response(200, json={"result": answer, "success": True} if wrapped else answer)

    assert ask_cloudflare(_client(handler), "acc", SECRET, "typesafe/jev", CASE) == Answer(0.0)


def test_opengateway_request_and_response_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://apis.opengateway.ai/v1/decisions"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        body = json.loads(request.content)
        assert set(body) == {"model", "state", "questions"}
        assert body["model"] == "sionic-ai/jev-omni"
        return httpx.Response(
            200,
            json={
                "model": "sionic-ai/jev-omni",
                "answers": {"finished": {"type": "noul", "noul": 0.2}},
                "usage": {"input_tokens": 250, "output_tokens": 0, "total_tokens": 250},
            },
        )

    answer = ask_opengateway(_client(handler), SECRET, "sionic-ai/jev-omni", CASE)
    assert answer == Answer(0.2, 250)


@pytest.mark.parametrize("noul", [1.2, True, "0.9", None])
def test_invalid_probability_is_a_failure(noul: object) -> None:
    client = _client(
        lambda _: httpx.Response(
            200, json={"answers": {"finished": {"type": "noul", "noul": noul}}}
        )
    )
    judge = Judge("j", "m", True, lambda c: ask_vercel(client, SECRET, "m", c))
    result = run([judge], [CASE], max_calls=1, max_seconds=60, timeout=3)
    assert result.outcomes["j"][0].error == "ValueError"


def test_http_error_records_status_without_key_or_body() -> None:
    client = _client(lambda r: httpx.Response(401, text=f"bad key {r.headers['authorization']}"))
    judge = Judge("j", "m", True, lambda c: ask_vercel(client, SECRET, "m", c))
    result = run([judge], [CASE], max_calls=1, max_seconds=60, timeout=3)
    assert result.outcomes["j"][0].error == "HTTP 401"
    assert SECRET not in repr(result)


@pytest.mark.parametrize(("reply", "expected"), [("YES", 1.0), ("no.", 0.0), (" Yes\n", 1.0)])
def test_llm_reads_yes_no(monkeypatch: pytest.MonkeyPatch, reply: str, expected: float) -> None:
    seen: dict[str, object] = {}

    def complete(settings: Settings, **kwargs: object) -> str:
        seen.update(kwargs)
        return reply

    monkeypatch.setattr(llm, "complete", complete)
    settings = Settings(service_token=SecretStr("t"), main_model="main-x")
    assert ask_llm(settings, CASE).probability == expected
    assert seen["model"] == "main-x"
    assert "넣었어?" in str(seen["prompt"])


def test_llm_rejects_other_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "글쎄요")
    with pytest.raises(ValueError):
        ask_llm(Settings(service_token=SecretStr("t")), CASE)


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("ko", "계란 반숙은 몇 분 삶아야 해?", 1.0),
        ("ko", "세탁기를 돌리려고 하는데", 0.0),
        ("ko", "그러니까, 그게...", 0.0),
        ("ko", "응", 1.0),
        ("en", "I opened the fridge and.", 0.0),
        ("en", "The pan is on fire!", 1.0),
        ("ja", "冷蔵庫を開けたんだけど", 0.0),
        ("ja", "もう一回言って。", 1.0),
    ],
)
def test_rule(language: str, text: str, expected: float) -> None:
    case = Case.model_validate(
        {"id": "r", "language": language, "text": text, "finished": True, "tags": []}
    )
    assert ask_rule(case).probability == expected


# --- CLI ---


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "OPENGATEWAY_API_KEY",
        "AI_GATEWAY_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "AI_HUB_API_KEY",
        "ANTHROPIC_API_KEY",
        "LLM_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # 개발자의 .env를 읽지 않는다


@pytest.mark.usefixtures("no_keys")
def test_main_skips_judges_without_keys_and_writes_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "r.json"
    assert main(["--quick", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    for name in ("OPENGATEWAY_API_KEY", "AI_GATEWAY_API_KEY", "ANTHROPIC_API_KEY"):
        assert re.search(rf"SKIP.*{name}", printed)
    assert "추정" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["name"] for r in data["reports"]] == ["rule"]
    assert len(data["reports"][0]["outcomes"]) == 24


@pytest.mark.usefixtures("no_keys")
def test_main_never_prints_or_saves_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEY", SECRET)

    def fail(client: httpx.Client, key: str, model: str, case: Case) -> Answer:
        raise RuntimeError(f"boom {key}")

    monkeypatch.setattr(turn_end, "ask_vercel", fail)
    out = tmp_path / "r.json"
    assert main(["--judges", "jev-vercel", "--quick", "--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err + out.read_text(encoding="utf-8")
    assert "RuntimeError" in captured.out


@pytest.mark.parametrize("value", ["llm", "nope=1", "llm=x", "llm=-1", "llm=nan"])
def test_main_rejects_bad_price(value: str) -> None:
    with pytest.raises(SystemExit):
        main(["--price", value])
