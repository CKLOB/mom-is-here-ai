import time

from app.actions.service import PlanDraft
from app.errors import ProblemError
from evals.action_plan import Case, measure, report

ORDER = Case("명령", "ko", "우유 장보기에 추가해줘", ({"kind": "ADD_SHOPPING", "title": "우유"},))
# 규칙이 거르지 못해 모델까지 가는 말
OTHER = Case("아님", "ko", "오늘 회의가 취소됐어")


def milk(system: str, prompt: str) -> PlanDraft:
    return PlanDraft.model_validate({"commands": [{"kind": "ADD_SHOPPING", "title": "우유"}]})


def nothing(system: str, prompt: str) -> PlanDraft:
    return PlanDraft(commands=[])


def test_made_up_work_fails_and_missed_orders_only_show() -> None:
    text, passed = report([ORDER, OTHER], measure([ORDER, OTHER], nothing, 5))
    assert passed
    assert "반드시 0): 0개 / 잰 1개" in text and "| 명령 | 1/1 | 0 |" in text

    text, passed = report([OTHER], measure([OTHER], lambda s, p: _event(), 5))
    assert not passed
    assert "반드시 0): 1개 / 잰 1개" in text


def _event() -> PlanDraft:
    return PlanDraft.model_validate({"commands": [{"kind": "DELETE_EVENT", "title": "회의"}]})


def test_failed_or_slow_calls_do_not_pass() -> None:
    def down(system: str, prompt: str) -> PlanDraft:
        raise ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)

    text, passed = report([OTHER], measure([OTHER], down, 5))
    assert not passed and "UPSTREAM_TIMEOUT" in text

    def slow(system: str, prompt: str) -> PlanDraft:
        time.sleep(1)
        return nothing(system, prompt)

    started = time.monotonic()
    text, passed = report([OTHER], measure([OTHER], slow, 0.05))
    assert not passed and "못 잰 문항: 1개 / 1개" in text
    assert time.monotonic() - started < 0.5


def test_results_keep_the_case_order() -> None:
    cases = [ORDER, OTHER] * 5

    assert [r.case for r in measure(cases, milk, 5)] == cases
