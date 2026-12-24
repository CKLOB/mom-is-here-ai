"""통화에서 웹에서 찾아 답하기 (#251). 시각은 가짜 시계로 재고 검색과 모델은 부르지 않는다."""

from typing import Any

import pytest

from app.actions.results import ActionResult
from app.calls.service import _MAX_SEARCHES, LOOKING
from app.web_search import Found, WebPage
from tests.calls.test_call_actions import MILK, ORDER, fake_plan
from tests.calls.test_call_records import BILL, ask
from tests.calls.test_turn_end import Talk

ASK = "남산타워 몇 시까지 해?"
QUERY = "남산타워 몇 시까지 해?"
FOUND = Found("남산타워는 밤 11시까지 연다.", [WebPage(title="N서울타워", url="https://a.kr/")])
WAIT = LOOKING["ko"]


def sources(r: Talk) -> list[Any]:
    return [m["sources"] for m in r.sent if m["type"] == "sources"]


@pytest.mark.parametrize("early", [True, False])
def test_notice_comes_first_and_then_the_answer_from_the_web(
    monkeypatch: pytest.MonkeyPatch, early: bool
) -> None:
    r = ask(
        monkeypatch,
        [(1.0, ASK)],
        finds=[(3.0, FOUND)],
        early=early,
        reply_seconds=0.5,
        replies=["밤 11시까지래."],
        end=9,
    )
    # 말이 끝났다고 판단한 뒤(0.1초)에만 찾는다
    assert r.searched == [(1.1, QUERY)] and r.needed == []
    assert r.spoken[1:] == [WAIT, "밤 열한 시까지래."]
    assert r.spoken_at[1] == 1.1 and r.latencies == [100]
    assert r.spoken_at[2] == pytest.approx(4.6, abs=0.05)
    assert "<찾은글>\n남산타워는 밤 11시까지 연다." in r.prompts[-1][0]
    assert sources(r) == [[{"title": "N서울타워", "url": "https://a.kr/"}]]
    # 알리는 말은 대화 기록이 아니다
    assert WAIT not in r.summarized[0] and "밤 11시까지래." in r.summarized[0]


@pytest.mark.parametrize("result", [(1.0, None), (30.0, FOUND)])
def test_nothing_found_or_too_late_is_told(
    monkeypatch: pytest.MonkeyPatch, result: tuple[float, Found | None]
) -> None:
    r = ask(monkeypatch, [(1.0, ASK)], finds=[result], end=9)
    assert "찾지 못했다" in r.prompts[-1][0] and "<찾은글>" not in r.prompts[-1][0]
    assert sources(r) == [[]]
    assert r.answered[-1][0] == pytest.approx(1.1 + min(result[0], 5.0), abs=0.05)


def test_weather_data_without_a_source_is_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Found("부산은 맑고 3도다.", [])
    r = ask(monkeypatch, [(1.0, "부산 날씨 어때?")], finds=[(1.0, found)], end=9)
    assert "부산은 맑고 3도다." in r.prompts[-1][0] and "찾아봤지만" not in r.prompts[-1][0]
    assert "'출처'에 적힌" not in r.prompts[-1][0]
    assert sources(r) == [[]]


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("off", [{"finds": None}, {"finds": [], "can_search": False}])
def test_call_that_cannot_search_is_the_same(
    monkeypatch: pytest.MonkeyPatch, early: bool, off: dict[str, Any]
) -> None:
    script = [(1.0, ASK), (4.0, "우유 어디 둬")]
    times = {"search_seconds": 0.16, "reply_seconds": 0.5, "early": early}
    before = ask(monkeypatch, script, **times)
    assert ask(monkeypatch, script, **times, **off) == before
    assert len(before.answered) == 2 and WAIT not in before.spoken


def test_other_words_are_as_fast_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "우유 어디 둬")]
    on = ask(monkeypatch, script, finds=[], reply_seconds=0.5)
    assert on == ask(monkeypatch, script, reply_seconds=0.5)


def test_unclear_words_follow_the_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "성심당 어디에 있어")]
    no = ask(monkeypatch, script, finds=[])
    assert no.needed == ["성심당 어디에 있어"] and no.searched == [] and len(no.answered) == 1
    yes = ask(monkeypatch, script, finds=[(1.0, FOUND)], needs=True)
    assert len(yes.searched) == 1


def test_urgent_words_orders_and_records_are_not_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    fire = [(1.0, "집에 불이 났어 소방서 몇 시까지 해?"), (9.0, ASK)]
    assert ask(monkeypatch, fire, finds=[], end=20).searched == []
    hurt = [(1.0, "죽고 싶어"), (12.0, ASK)]
    assert ask(monkeypatch, hurt, finds=[], end=30).searched == []
    r = ask(monkeypatch, [(1.0, ASK)], finds=[], look_ups=[(0.1, BILL)])
    assert r.searched == [] and "넷플릭스" in r.prompts[0][0]
    acts: list[tuple[float, list[ActionResult] | None]] = [(0.1, [MILK])]
    order = f"{ORDER}. {ASK}"
    r = ask(monkeypatch, [(1.0, order)], finds=[], plan=fake_plan, acts=acts, replies=["", ""])
    assert len(r.acted) == 1 and r.searched == []


def test_same_words_after_an_interruption_use_the_same_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """찾는 동안 끊겨도 요청은 끝까지 두고, 같은 말이면 그 결과를 쓴다."""
    r = ask(
        monkeypatch,
        [(1.0, ASK), (5.0, ASK)],
        finds=[(3.0, FOUND)],
        controls=[(2.0, "interrupt")],
        end=9,
    )
    assert len(r.searched) == 1 and len(sources(r)) == 1
    assert "<찾은글>" in r.prompts[-1][0]


def test_one_call_searches_a_limited_number_of_times(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0 + 4 * i, f"남산타워{i} 몇 시까지 해?") for i in range(_MAX_SEARCHES + 1)]
    finds = [(0.5, FOUND)] * (_MAX_SEARCHES + 1)
    r = ask(monkeypatch, script, finds=finds, end=30)
    assert len(r.searched) == _MAX_SEARCHES and "찾은글" not in r.prompts[-1][0]


def test_echo_of_the_notice_is_not_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    r = ask(
        monkeypatch,
        [(1.0, ASK), (2.0, "찾아볼게")],
        finds=[(3.0, FOUND)],
        verdicts=[(0.1, True)] * 2,
        early=False,
        end=9,
    )
    assert [text for _, text in r.answered] == [ASK]


def test_address_and_phone_number_are_not_read_aloud(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Found("남산타워는 밤 11시까지 연다. 문의 02-3455-9277", FOUND.sources)
    r = ask(
        monkeypatch,
        [(1.0, ASK)],
        finds=[(1.0, found)],
        early=False,
        replies=["밤 11시까지래 (https://a.kr/x). 전화는 02-3455-9277이야."],
        end=9,
    )
    assert " ".join(r.spoken[2:]) == "밤 열한 시까지래."
