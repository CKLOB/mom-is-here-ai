"""끼어든 말을 듣고 멈출지 계속할지 판단하기 (#219). 가짜 시계를 쓰고 외부 API는 부르지 않는다."""

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from app.calls import turn_end
from app.calls.speech_text import to_speech
from app.language import Language
from tests.calls.test_barge_in import ASK, ECHOES, NEW, SPOKEN, cut, partials
from tests.calls.test_turn_end import KEY, LANGUAGES, SETTINGS, FakeTimeLoop, talk

FIRST, SECOND = "…아니 이불은 그러", "…아니 이불은 그러면"
MUTTER = "리모컨을 어디 뒀더라"
# AI의 답(세 문장, 각 4초)은 1초에 시작해 13초에 끝난다
END_OF_ANSWER = 13.0
DONE = [(0.1, True)] * 3


@pytest.mark.parametrize(
    ("second_at", "verdicts", "stopped_at"),
    [
        # 길어진 말도 가로챈 말이라고 하면 멈춘다
        (3.3, [(0.1, True), (0.1, True)], 3.4),
        # 판단이 늦으면 그만큼만 더 기다린다
        (3.1, [(0.2, True), (0.1, True)], 3.3),
        # 실패하거나 시간을 넘기면 규칙대로 멈춘다
        (3.3, [(0.1, None)], 3.3),
        (3.1, [(0.25, None)], 3.25),
        (3.3, [(0.1, True), (0.1, None)], 3.4),
    ],
)
def test_partial_is_judged_while_waiting_for_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
    second_at: float,
    verdicts: list[tuple[float, bool | None]],
    stopped_at: float,
) -> None:
    script = [(3.0, FIRST), (second_at, SECOND), (4.0, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=verdicts)
    assert r.asked == [FIRST[1:], SECOND[1:]][: len(verdicts)]
    assert r.interrupted == [stopped_at]
    assert r.answered[1] == (4.1, NEW["ko"])


@pytest.mark.parametrize("language", LANGUAGES)
def test_speech_not_meant_for_ai_keeps_it_talking_and_is_answered_after(
    monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    """잘못 판단해도 그 말을 잃지 않는다. AI의 말이 끝난 뒤 답한다."""
    script = partials(NEW[language], 3.0)
    r = cut(monkeypatch, script, language=language, verdicts=DONE, cut_ins=[(0.05, False)] * 9)
    assert r.asked[-1] == NEW[language]
    assert r.interrupted == []
    assert r.answered == [(1.1, ASK[language]), (END_OF_ANSWER + 0.1, NEW[language])]


def test_longer_partial_is_judged_again(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, FIRST), (3.3, SECOND), (3.6, f"…{NEW['ko']}"), (4.5, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.1, False), (0.1, True), (0.1, True)])
    assert r.asked == [FIRST[1:], SECOND[1:], NEW["ko"]]
    assert r.interrupted == [3.7]


def test_partial_that_grew_while_judging_is_judged_without_waiting_for_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(3.0, FIRST), (3.1, SECOND), (4.0, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.2, True), (0.1, True)])
    assert r.asked == [FIRST[1:], SECOND[1:]]
    assert r.interrupted == [3.3]


@pytest.mark.parametrize("seconds", [0.1, 0.4])
def test_flickering_partial_does_not_stop_even_if_judged_as_cut_in(
    monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    """에코를 한 번 잘못 받아쓴 것일 수 있다. 앞말의 판단을 다른 말에 쓰지도 않는다."""
    script = [(3.0, f"…{NEW['ko']}"), (3.3, "…수건은 뜨거운"), (3.6, f"…{MUTTER}"), (4.5, "")]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(seconds, True), (0.1, False)])
    assert r.interrupted == []


def test_verdict_is_not_applied_to_other_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, FIRST), (3.05, "…수건은 뜨거운"), (3.1, f"…{MUTTER}"), (3.15, f"…{MUTTER}")]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.2, True), (0.1, False)])
    assert r.asked == [FIRST[1:], MUTTER]
    assert r.interrupted == []


def test_final_that_arrives_while_stopping_is_not_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, FIRST), (3.1, SECOND), (3.3, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.2, None)], interrupt_seconds=0.2)
    assert r.interrupted == [3.2]
    assert r.answered[1] == (3.5, NEW["ko"])


@pytest.mark.parametrize(
    ("verdict", "stopped", "answered"),
    [
        (True, [3.1], (3.2, NEW["ko"])),
        (None, [3.1], (3.2, NEW["ko"])),
        (False, [], (END_OF_ANSWER + 0.1, NEW["ko"])),
    ],
)
def test_final_without_partial_is_judged(
    monkeypatch: pytest.MonkeyPatch,
    verdict: bool | None,
    stopped: list[float],
    answered: tuple[float, str],
) -> None:
    r = cut(monkeypatch, [(3.0, NEW["ko"])], verdicts=DONE, cut_ins=[(0.1, verdict)])
    assert (r.asked, r.interrupted, r.answered[1]) == ([NEW["ko"]], stopped, answered)
    if stopped:  # 지연은 확정 전사부터 잰다
        assert r.latencies == [100, 200]


def test_judged_partial_makes_final_stop_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, FIRST), (3.5, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.1, None)])
    assert (r.asked, r.interrupted) == ([FIRST[1:]], [3.5])


def test_kept_speech_is_answered_with_the_cut_in_that_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(3.0, MUTTER), (5.0, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.1, False), (0.1, True)])
    assert r.interrupted == [5.1]
    assert r.answered[1] == (5.2, f"{MUTTER} {NEW['ko']}")


def test_final_judged_after_ai_finished_is_answered_once(monkeypatch: pytest.MonkeyPatch) -> None:
    r = cut(monkeypatch, [(13.0, NEW["ko"])], verdicts=DONE, cut_ins=[(0.2, True)], end=30)
    assert [text for _, text in r.answered] == [ASK["ko"], NEW["ko"]]


# --- 묻지 않는 말 ---


@pytest.mark.parametrize("text", ["불났어", "가스 냄새 나는 것 같아"])
def test_urgent_speech_stops_without_judge(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    script = [(3.0, f"…{text}"), (3.3, f"…{text}"), (4.5, text)]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[])
    assert (r.asked, r.interrupted, r.answered[1]) == ([], [3.3], (4.5, text))


def test_urgent_speech_does_not_wait_for_a_running_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, NEW["ko"]), (3.05, "불났어")]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.25, False)])
    assert r.interrupted == [3.05]
    assert r.answered[1] == (3.05, f"{NEW['ko']} 불났어")


@pytest.mark.parametrize(
    ("language", "word"), [("ko", "엄마 잠깐만"), ("en", "hold on"), ("ja", "ちょっと待って")]
)
def test_stop_word_stops_without_judge(
    monkeypatch: pytest.MonkeyPatch, language: Language, word: str
) -> None:
    script = partials(word, 3.0)
    r = cut(monkeypatch, script, language=language, verdicts=DONE, cut_ins=[(0.1, False)] * 8)
    assert word not in r.asked
    assert len(r.interrupted) == 1 and len(r.answered) == 1


@pytest.mark.parametrize(
    ("language", "text"),
    [("ko", "응"), ("ko", "아 진짜?"), ("en", "oh really?"), ("ja", "へえ、そうなんだ"), *ECHOES],
)
def test_backchannel_and_echo_are_not_sent(
    monkeypatch: pytest.MonkeyPatch, language: Language, text: str
) -> None:
    r = cut(monkeypatch, partials(text, 3.0), language=language, verdicts=DONE, cut_ins=[])
    assert (r.asked, r.interrupted) == ([], [])


def test_nothing_is_sent_when_barge_in_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [*partials(NEW["ko"], 3.0), (6.0, "…살려줘"), (6.3, "…살려줘"), (7.0, "살려줘")]
    off = cut(monkeypatch, script, barge_in=False, verdicts=DONE, cut_ins=[])
    before = cut(monkeypatch, script, barge_in=False, verdicts=DONE)
    assert off == before and off.asked == []


def test_words_added_before_answer_starts_are_not_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    """아직 소리가 나가지 않았으면 끊을 말도 에코도 없다. 하던 말을 이은 것으로 본다."""
    script = [(2.0, "이불도 같이 빨아도 돼?")]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[], reply_seconds=3.0)
    assert r.interrupted == [2.0]
    assert r.answered[1] == (2.1, f"{ASK['ko']} 이불도 같이 빨아도 돼?")


def test_greeting_is_not_cut_or_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    script = partials(NEW["ko"], 2.0)
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[], greeting_seconds=6.0)
    assert (r.asked, r.interrupted) == ([], [])


@pytest.mark.parametrize("final", [True, False])
def test_safety_line_that_starts_while_judging_is_not_cut(
    monkeypatch: pytest.MonkeyPatch, final: bool
) -> None:
    """답 한 문장(1~5초) 뒤에 안전 문장(5~9초)이 나온다."""
    text = "지금 창문 열고 있는데 뭐 하지"
    heard = [(4.9, text)]
    if not final:
        heard = [(4.85, f"…{text}"), (4.95, f"…{text}"), (6.0, text)]
    r = talk(
        monkeypatch,
        [(1.0, "가스 냄새가 나"), *heard],
        DONE,
        end=20,
        sentence_seconds=4.0,
        replies=["창문 열어."],
        barge_in=True,
        cut_ins=[(0.2, True)] * 3,
    )
    assert to_speech("바로 119에 전화해.")[-4:] in r.spoken[2]
    assert r.asked and r.interrupted == []
    assert r.answered[1] == (9.0, text)


def test_call_can_end_while_judging(monkeypatch: pytest.MonkeyPatch) -> None:
    r = cut(monkeypatch, [(3.0, NEW["ko"])], verdicts=DONE, cut_ins=[(0.2, True)], end=3.1)
    assert r.interrupted == [] and r.leftover_tasks == 0


# --- 판단 요청 ---


def _probability(value: Any) -> httpx.Response:
    return httpx.Response(200, json={"answers": {"cuts_in": {"noul": value}}})


def ask(respond: Callable[[httpx.Request], Any], text: str) -> tuple[bool | None, float]:
    """판단과 걸린 초."""

    async def run() -> tuple[bool | None, float]:
        loop = asyncio.get_running_loop()
        async with turn_end.open_judge(SETTINGS, httpx.MockTransport(respond)) as judge:
            assert judge is not None
            began = loop.time()
            verdict = await judge.cuts_in(text)
            return verdict, round(loop.time() - began, 2)

    with asyncio.Runner(loop_factory=FakeTimeLoop) as runner:
        return runner.run(run())


def test_judge_sends_only_the_words_just_said() -> None:
    """개인정보처리방침에 적은 대로 지난 대화(AI가 방금 한 말 포함)는 보내지 않는다."""
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _probability(1.0)

    assert ask(respond, NEW["ko"])[0] is True
    assert bodies[0]["state"] == {"user_so_far": NEW["ko"]}
    assert list(bodies[0]["questions"]) == ["cuts_in"]
    assert SPOKEN["ko"][:5] not in json.dumps(bodies[0], ensure_ascii=False)


@pytest.mark.parametrize("offset", [0.0, -0.01])
def test_threshold(offset: float) -> None:
    value = turn_end.CUT_IN_THRESHOLD + offset
    assert ask(lambda _: _probability(value), "말")[0] is (offset == 0)


@pytest.mark.parametrize("response", [httpx.Response(500, text="비밀 말"), _probability("1")])
def test_failure_is_told_apart_from_no(
    response: httpx.Response, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    assert ask(lambda _: response, "비밀 말")[0] is None
    assert "비밀 말" not in caplog.text and KEY not in caplog.text


def test_slow_judge_gives_up_in_250ms() -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return _probability(0.0)

    assert ask(respond, "말") == (None, 0.25)
