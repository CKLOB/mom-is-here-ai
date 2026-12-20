"""완료 이력으로 반복 주기를 추정한다 (LIV-01). 결정적 계산이며 LLM을 쓰지 않는다."""

import math
from datetime import timedelta
from statistics import median

from app.patterns.schemas import TaskHistory, TaskPattern

# 규칙적인 간격이 이만큼 쌓여야 관측(observed)으로 본다
MIN_OBSERVED_GAPS = 3
# 간격 중앙값 대비 중앙절대편차가 이 이하이면 규칙적이다
MAX_REGULAR_SPREAD = 0.25
# 신뢰도가 1에 닿는 간격 수
FULL_CONFIDENCE_GAPS = 5


def estimate_pattern(task: TaskHistory) -> TaskPattern:
    dates = sorted(set(task.completed_on))
    gaps = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
    last = dates[-1] if dates else None

    if task.user_interval_days is not None:
        interval = task.user_interval_days
        return TaskPattern(
            task_type=task.task_type,
            interval_days=interval,
            next_due_on=last + timedelta(days=interval) if last else None,
            kind="observed",
            basis="user_set",
            confidence=1.0,
            sample_size=len(gaps),
        )

    if not gaps:
        return TaskPattern(
            task_type=task.task_type,
            interval_days=None,
            next_due_on=None,
            kind="estimated",
            basis="none",
            confidence=0.0,
            sample_size=0,
        )

    mid = median(gaps)
    # 중앙값과 중앙절대편차는 한두 번 건너뛴 간격에 끌려가지 않는다
    spread = median(abs(g - mid) for g in gaps) / mid
    interval = math.floor(mid + 0.5)
    assert last is not None
    return TaskPattern(
        task_type=task.task_type,
        interval_days=interval,
        next_due_on=last + timedelta(days=interval),
        kind="observed"
        if len(gaps) >= MIN_OBSERVED_GAPS and spread <= MAX_REGULAR_SPREAD
        else "estimated",
        basis="history",
        confidence=round(
            min(len(gaps), FULL_CONFIDENCE_GAPS) / FULL_CONFIDENCE_GAPS * max(0.0, 1 - spread), 2
        ),
        sample_size=len(gaps),
    )
