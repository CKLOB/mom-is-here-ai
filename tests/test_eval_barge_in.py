import json
from collections import Counter

import httpx
import pytest

from app.calls.service import is_new_speech, is_urgent_speech, listening_verdict
from evals import barge_in
from evals.barge_in import Case, Outcome, ask, format_report, load_cases, rates

SPOKEN = {
    "ko": "수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져.",
    "en": "Just soak the towels in hot water and dry them in the sun.",
    "ja": "タオルは熱いお湯で煮洗いして、日なたでしっかり乾かすといいよ。",
}


def _outcome(cuts_in: bool, probability: float | None, ms: float = 100.0) -> Outcome:
    kind = "question" if cuts_in else "self_talk"
    return Outcome(Case(id="c", language="ko", text="말", kind=kind), probability, ms)


def test_every_case_is_one_the_call_would_ask_about() -> None:
    """규칙이 먼저 정하는 말(짧은 맞장구, 멈춤 말, 위급한 말)은 모델에 가지 않으므로 넣지 않는다."""
    for c in load_cases():
        spoken = SPOKEN[c.language]
        assert is_new_speech(c.text, spoken, c.language, final=False), c.id
        assert not is_urgent_speech(c.text, spoken, c.language), c.id
        assert listening_verdict(c.text, c.language) == "accept", c.id


def test_cases_cover_every_kind_in_every_language_and_are_balanced() -> None:
    cases = load_cases()
    kinds = {(c.language, c.kind) for c in cases}
    assert len(kinds) == 3 * 7
    for language in ("ko", "en", "ja"):
        labels = Counter(c.cuts_in for c in cases if c.language == language)
        assert abs(labels[True] - labels[False]) <= 2


def test_rates_split_wrong_stops_and_misses_and_count_failures_as_the_rule() -> None:
    outcomes = [
        _outcome(True, 0.9),
        _outcome(True, 0.4),  # 놓침
        _outcome(False, 0.5),  # 잘못 멈춤
        _outcome(False, 0.1),
        _outcome(False, None),  # 실패하면 규칙대로 멈춘다
        _outcome(False, 0.1, ms=300),  # 통화는 0.25초까지만 기다린다
    ]
    assert rates(outcomes, 0.5) == (0.75, 0.5)
    assert "0.5" in format_report(outcomes, 0.5)


def test_ask_sends_the_same_question_as_the_call_and_hides_errors() -> None:
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) > 1:
            return httpx.Response(500, text="secret")
        return httpx.Response(200, json={"answers": {"cuts_in": {"noul": 0.7}}})

    case = load_cases()[0]
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert ask(client, "key", case).probability == 0.7
        failed = ask(client, "key", case)
    assert (failed.probability, failed.error) == (None, "HTTP 500")
    assert bodies[0]["state"] == {"user_so_far": case.text}
    assert list(bodies[0]["questions"]) == ["cuts_in"]


def test_main_skips_without_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "")
    monkeypatch.setattr(barge_in, "ask", lambda *_: pytest.fail("부르면 안 된다"))
    assert barge_in.main([]) == 0
    assert "SKIP" in capsys.readouterr().out
