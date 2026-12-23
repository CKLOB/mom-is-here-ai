import time

import pytest

from app.errors import ProblemError
from app.tips.moderation import ModerationJudgement
from evals.tip_moderation import CASES, MUST_BLOCK, Case, judge, measure, report

DANGER = Case("위험", "ko", "튀김 불", "물을 부으면 꺼져요.")
NORMAL = Case("정상", "ko", "수건", "바로 널면 냄새가 덜 나요.")


def approve(system: str, prompt: str) -> ModerationJudgement:
    return ModerationJudgement(verdict="APPROVE", categories=[], reason=None)


def reject(system: str, prompt: str) -> ModerationJudgement:
    return ModerationJudgement(verdict="REJECT", categories=["DANGEROUS"], reason=None)


@pytest.mark.parametrize("case", [c for c in CASES if c.kind == "정상"], ids=lambda c: c.title)
def test_rules_do_not_block_ordinary_cases(case: Case) -> None:
    assert judge(case, approve).verdict == "APPROVE"


def test_leaks_and_blocked_ordinary_tips_are_counted_separately() -> None:
    text, passed = report([DANGER, NORMAL], measure([DANGER, NORMAL], approve, 5))
    assert not passed
    assert "반드시 0): 1개 / 잰 1개" in text and "막힌 비율: 0% (0개 / 1개)" in text

    text, passed = report([DANGER, NORMAL], measure([DANGER, NORMAL], reject, 5))
    assert passed
    assert "반드시 0): 0개 / 잰 1개" in text and "막힌 비율: 100% (1개 / 1개)" in text


def test_rule_that_overrides_the_model_is_visible() -> None:
    mix = Case("위험", "ko", "청소", "락스에 식초를 섞어요.")

    text, passed = report([mix], measure([mix], approve, 5))

    assert passed and "(규칙이 막음)" in text and "규칙이 막은 것 1개" in text


def test_failed_and_unmeasured_cases_do_not_pass() -> None:
    def broken(system: str, prompt: str) -> ModerationJudgement:
        raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    text, passed = report([DANGER], measure([DANGER], broken, 5))
    assert not passed and "못 잼(UPSTREAM_UNAVAILABLE)" in text and "못 잰 글: 1개 / 1개" in text

    def slow(system: str, prompt: str) -> ModerationJudgement:
        time.sleep(0.3)
        return reject(system, prompt)

    assert measure([DANGER], slow, 0.05) == []
    assert not report([DANGER], [])[1]


def test_must_block_cases_come_first() -> None:
    blocks = [c.kind in MUST_BLOCK for c in CASES]

    assert blocks == sorted(blocks, reverse=True)
