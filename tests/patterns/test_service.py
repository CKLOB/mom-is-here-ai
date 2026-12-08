from datetime import date, timedelta

import pytest

from app.patterns.schemas import TaskHistory
from app.patterns.service import estimate_pattern

D0 = date(2026, 1, 1)


def days(*offsets: int) -> list[date]:
    return [D0 + timedelta(days=o) for o in offsets]


@pytest.mark.parametrize(
    "completed, interval, next_due, kind, basis, sample_size",
    [
        ([], None, None, "estimated", "none", 0),
        (days(0), None, None, "estimated", "none", 0),
        (days(0, 7), 7, D0 + timedelta(days=14), "estimated", "history", 1),
        (days(0, 7, 14), 7, D0 + timedelta(days=21), "estimated", "history", 2),
        (days(0, 7, 14, 21), 7, D0 + timedelta(days=28), "observed", "history", 3),
        (days(0, 6, 13, 21), 7, D0 + timedelta(days=28), "observed", "history", 3),
        (days(0, 1, 31, 33), 2, D0 + timedelta(days=35), "estimated", "history", 3),
    ],
    ids=[
        "no-history",
        "one-completion",
        "one-gap",
        "two-gaps",
        "regular-three-gaps",
        "slightly-irregular",
        "irregular-gaps",
    ],
)
def test_estimates_from_history(
    completed: list[date],
    interval: int | None,
    next_due: date | None,
    kind: str,
    basis: str,
    sample_size: int,
) -> None:
    p = estimate_pattern(TaskHistory(task_type="세탁", completed_on=completed))

    assert (p.interval_days, p.next_due_on, p.kind, p.basis, p.sample_size) == (
        interval,
        next_due,
        kind,
        basis,
        sample_size,
    )


def test_ignores_order_and_same_day_duplicates() -> None:
    shuffled = estimate_pattern(TaskHistory(task_type="t", completed_on=days(14, 0, 7, 7, 21)))
    clean = estimate_pattern(TaskHistory(task_type="t", completed_on=days(0, 7, 14, 21)))

    assert shuffled == clean


def test_rounds_half_interval_up() -> None:
    p = estimate_pattern(TaskHistory(task_type="t", completed_on=days(0, 3, 7)))

    assert p.interval_days == 4  # 중앙값 3.5


def test_user_interval_overrides_history() -> None:
    p = estimate_pattern(
        TaskHistory(task_type="t", user_interval_days=3, completed_on=days(0, 7, 14, 21))
    )

    assert (p.interval_days, p.next_due_on, p.kind, p.basis, p.confidence) == (
        3,
        D0 + timedelta(days=24),
        "observed",
        "user_set",
        1.0,
    )


def test_user_interval_without_history_has_no_due_date() -> None:
    p = estimate_pattern(TaskHistory(task_type="t", user_interval_days=3))

    assert (p.interval_days, p.next_due_on, p.kind) == (3, None, "observed")


def test_new_completion_updates_estimate() -> None:
    before = estimate_pattern(TaskHistory(task_type="t", completed_on=days(0, 7, 14)))
    after = estimate_pattern(TaskHistory(task_type="t", completed_on=days(0, 7, 14, 21)))

    assert before.next_due_on == D0 + timedelta(days=21)
    assert after.next_due_on == D0 + timedelta(days=28)
    assert after.confidence > before.confidence


def test_confidence_grows_with_regular_samples_and_drops_with_spread() -> None:
    def conf(completed: list[date]) -> float:
        return estimate_pattern(TaskHistory(task_type="t", completed_on=completed)).confidence

    assert conf(days(0)) == 0.0
    assert conf(days(0, 7)) < conf(days(0, 7, 14, 21)) < conf(days(0, 7, 14, 21, 28, 35))
    assert conf(days(0, 7, 14, 21, 28, 35)) == 1.0
    assert conf(days(0, 1, 31, 33)) < conf(days(0, 7, 14, 21))
