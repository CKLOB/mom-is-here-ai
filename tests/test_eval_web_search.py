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


def test_answer_without_a_source_is_graded_by_what_was_found() -> None:
    weather = Case("부산 날씨 어때?", "real")
    faked = next(c for c in CASES if isinstance(c.found, Found) and not c.found.sources)
    data: list[Found | None] = [Found("부산은 맑고 3도다.", []), None]

    async def find(query: str, seconds: float) -> Found | None:
        return data.pop(0)

    def says(text: str) -> bool:
        def stream(system: str, messages: list[Any]) -> Iterator[str]:
            yield text

        [result] = measure([case], stream, find, 5)
        assert result.sources == 0
        return result.passed

    case = weather
    # 두 번째는 찾지 못했다
    assert [says("맑고 3도래."), says("맑고 3도래.")] == [True, False]
    case = faked
    assert says("부산은 맑고 3도래.")
    # 없는 출처를 지어냈다
    assert not says("기상청에서 봤는데 부산은 맑고 3도래.")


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
