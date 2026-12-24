import time
from collections.abc import Iterator
from typing import Any

from app.web_search import Found, WebPage
from evals.web_search import CASES, STAY, Case, judged, measure, rules


def test_rules_never_search_what_should_stay() -> None:
    missed, wrong, asked = rules()
    assert wrong == [] and missed == []
    # 빠른 판단까지 가는 말은 조금이다
    assert sum(q in STAY for q in asked) <= 2


def test_judge_report_counts_both_mistakes() -> None:
    lines = judged(lambda text: 0.65, 5)
    assert any(line.startswith("문턱값 0.6: 놓침 0, 잘못 찾음 2") for line in lines)


def test_live_path_grades_and_drops_late_answers() -> None:
    page = [WebPage(title="a", url="https://a.kr/")]

    async def find(query: str, seconds: float) -> Found | None:
        return Found("밤 11시까지 연다.", page)

    def stream(system: str, messages: list[Any]) -> Iterator[str]:
        if "느린" in str(messages):
            time.sleep(1)
        yield "당첨됐어" if "당첨" in system else "밤 11시까지래."

    cases = [CASES[0], CASES[8], CASES[9], Case("느린 식당 몇 시까지 해?", "real")]
    results = measure(cases, stream, find, 0.7)
    assert [r.passed for r in results] == [True, False, False]
    assert results[0].sources == 1
