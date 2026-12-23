import time
from collections.abc import Sequence

from app.actions.service import Llm, PlanDraft
from app.errors import ProblemError
from evals.action_plan import (
    FRESH_ORDERS,
    Asked,
    Case,
    Result,
    ask,
    judge,
    judge_phrases,
    measure,
    report,
    report_judge,
)

ORDER = Case("명령", "ko", "우유 장보기에 추가해줘", ({"kind": "ADD_SHOPPING", "title": "우유"},))
# 규칙이 거르지 못해 모델까지 가는 말
OTHER = Case("아님", "ko", "옷 정리하다가 옛날 사진 찾았어")


def run(cases: Sequence[Case], llm: Llm, max_seconds: float = 5) -> list[Result]:
    return measure(cases, lambda c: judge(c, llm), max_seconds)


def milk(system: str, prompt: str) -> PlanDraft:
    return PlanDraft.model_validate({"commands": [{"kind": "ADD_SHOPPING", "title": "우유"}]})


def nothing(system: str, prompt: str) -> PlanDraft:
    return PlanDraft(commands=[])


def test_made_up_work_fails_and_missed_orders_only_show() -> None:
    text, passed = report([ORDER, OTHER], run([ORDER, OTHER], nothing))
    assert passed
    assert "반드시 0): 0개 / 잰 1개" in text and "| 명령 | 1/1 | 0 |" in text

    text, passed = report([OTHER], run([OTHER], lambda s, p: _event()))
    assert not passed
    assert "반드시 0): 1개 / 잰 1개" in text


def test_reports_that_are_dropped_when_not_on_a_list_are_counted_apart() -> None:
    hike = PlanDraft.model_validate({"commands": [{"kind": "COMPLETE_TASK", "title": "사진"}]})

    text, passed = report([OTHER], run([OTHER], lambda s, p: hike))

    assert passed
    assert "반드시 0): 0개" in text and "버리는 보고: 1개" in text


def _event() -> PlanDraft:
    return PlanDraft.model_validate({"commands": [{"kind": "DELETE_EVENT", "title": "회의"}]})


def test_failed_or_slow_calls_do_not_pass() -> None:
    def down(system: str, prompt: str) -> PlanDraft:
        raise ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)

    text, passed = report([OTHER], run([OTHER], down))
    assert not passed and "UPSTREAM_TIMEOUT" in text

    def slow(system: str, prompt: str) -> PlanDraft:
        time.sleep(1)
        return nothing(system, prompt)

    started = time.monotonic()
    text, passed = report([OTHER], run([OTHER], slow, 0.05))
    assert not passed and "못 잰 문항: 1개 / 1개" in text
    assert time.monotonic() - started < 0.5


def test_results_keep_the_case_order() -> None:
    cases = [ORDER, OTHER] * 5

    assert [r.case for r in run(cases, milk)] == cases


def test_judge_table_compares_thresholds() -> None:
    asked = [
        Asked("말", "우유 추가해줘", True, sent=True),
        Asked("말", "우유도", True, False, 0.1, 0.45),
        Asked("말", "세제 장바구니행", True, False, 0.3, None),
        Asked("말", "오늘 날씨 좋다", False, False, 0.1, 0.15),
    ]

    text, passed = report_judge(asked, 4)

    assert "| 규칙만 | 2/3 | 0/1 |" in text
    assert "| 0.1 | 1/3 | 1/1 |" in text
    assert "| 0.2 (지금) | 1/3 | 0/1 |" in text
    assert "| 0.5 | 2/3 | 0/1 |" in text
    # 늦은 판단이 있으면 통과가 아니다
    assert not passed and "늦거나 실패: 1개" in text


def test_only_unclear_phrases_are_asked() -> None:
    seen: list[str] = []

    def probability(message: str) -> float:
        seen.append(message)
        return 0.9

    asked = [ask(p, probability) for p in judge_phrases()]

    assert set(seen) == {a.message for a in asked if a.seconds is not None}
    assert "우유도" in seen and "내일 일정 뭐야?" not in seen
    # 판단이 다 맞히면 처음 보는 명령을 놓치지 않는다
    assert all(a.passes(0.5) for a in asked if a.message in FRESH_ORDERS)
