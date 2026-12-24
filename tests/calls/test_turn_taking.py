"""누가 말할 차례인지 (#236). 시각은 가짜 시계로 재고 외부 API는 부르지 않는다."""

import logging
from typing import Any

import pytest

from app.calls import service
from app.calls.act import readable
from app.calls.speech_text import to_speech
from app.chat import service as chat
from tests.calls.test_barge_in import ASK, NEW, SPOKEN, cut
from tests.calls.test_call_actions import (
    MILK,
    NO_TIME,
    ORDER,
    SALON,
    SALON_DONE,
    kinds,
    order,
    salon_plan,
)
from tests.calls.test_turn_end import Talk, talk

ONE, TWO, THREE = service.split_sentences(SPOKEN["ko"] + " ", "ko")[0]
# 답은 1초에 시작한다. 첫 문장은 5초에 끝나고 둘째 문장은 9초에 끝난다
FIRST, SECOND = "…아니 이불은 그러", "…아니 이불은 그러면"
DONE = [(0.1, True)] * 4
UNSURE = [(0.1, False), (0.1, True)]
YES = [(0.05, True)] * 4


def pause(monkeypatch: pytest.MonkeyPatch, script: list[tuple[float, str]], **kwargs: Any) -> Talk:
    """0.6초에 "우유랑" 하고 쉰 통화. 침묵 상한은 2.1초이고 답은 1.9초에 준비된다."""
    options: dict[str, Any] = {
        "verdicts": UNSURE,
        "reply_seconds": 0.9,
        "early": True,
        "barge_in": True,
        "cut_ins": YES,
        "sentence_seconds": 4.0,
        "replies": ["우유는 냉장고에 넣어.", "둘 다 냉장고에 둬."],
        "end": 12,
    } | kwargs
    return talk(monkeypatch, [(1.0, "우유랑"), *script], **options)


# --- 덜 끝난 말에 더 빨리 답하기 ---


def test_unsure_turn_is_answered_when_the_silence_limit_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert pause(monkeypatch, []).heard_at[1] == 2.1
    # 끼어들기가 꺼져 있으면 말을 이어도 멈추지 못하므로 전처럼 기다린다
    assert pause(monkeypatch, [], barge_in=False, cut_ins=None).heard_at[1] == 3.0


@pytest.mark.parametrize("rest", ["계란은 어디 둬", "둬?"])
def test_ai_does_not_start_while_the_user_is_talking(
    monkeypatch: pytest.MonkeyPatch, rest: str
) -> None:
    """소리를 내기 직전에 뒷말이 들렸다. 소리 없이 기다렸다가 합쳐 답한다."""
    r = pause(monkeypatch, [(2.35, "…계란"), (4.0, rest)], tts_seconds=0.3, cut_ins=[])
    assert [text for _, text in r.answered] == ["우유랑", f"우유랑 {rest}"]
    assert r.heard_at[1] == 5.2
    assert [t.content for t in r.call.history] == [f"우유랑 {rest}", "둘 다 냉장고에 둬."]


@pytest.mark.parametrize("final", ["", "응"])
def test_ai_starts_as_soon_as_the_sound_was_not_a_turn(
    monkeypatch: pytest.MonkeyPatch, final: str
) -> None:
    r = pause(monkeypatch, [(2.35, "…으"), (2.8, final)], tts_seconds=0.3, cut_ins=[])
    assert len(r.answered) == 1 and r.heard_at[1] == 2.8


def test_ai_does_not_wait_forever_for_a_missing_final(monkeypatch: pytest.MonkeyPatch) -> None:
    r = pause(monkeypatch, [(2.35, "…계란")], tts_seconds=0.3, cut_ins=[])
    assert r.heard_at[1] == 5.35


def test_urgent_answer_starts_even_while_the_user_is_talking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, "불났어"), (1.2, "…어떡"), (4.0, "")]
    r = talk(monkeypatch, script, [], barge_in=True, tts_seconds=0.3)
    assert r.heard_at[1] == 1.3


def test_words_added_right_after_ai_starts_are_answered_together_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """소리가 난 뒤에야 뒷말의 전사가 왔다. 멈추고 앞말과 합쳐 한 번만 답한다."""
    script = [(2.4, "…계란은 어디에"), (2.7, "…계란은 어디에 두면"), (3.2, "계란은 어디에 두면 돼")]
    r = pause(monkeypatch, script)
    asked = "우유랑 계란은 어디에 두면 돼"
    assert r.interrupted == [2.75]
    assert r.answered[1:] == [(3.2, asked)]
    assert [t.content for t in r.call.history] == [asked, "둘 다 냉장고에 둬."]
    assert service.CUT_IN_RULE not in r.prompts[-1][0]


def test_words_that_come_later_are_a_new_question(monkeypatch: pytest.MonkeyPatch) -> None:
    r = pause(monkeypatch, [(5.0, "계란은 어디에 두면 돼")])
    assert r.answered[1][1] == "계란은 어디에 두면 돼"
    assert service.CUT_IN_RULE in r.prompts[-1][0]


# --- 확실한 끼어들기만 멈추기 ---


@pytest.mark.parametrize(
    ("partials", "cut_ins", "stopped"),
    [
        # 한 번 맞다고 한 것으로는 멈추지 않는다. 길어진 말도 맞다고 해야 한다
        ([(3.0, FIRST), (3.3, SECOND)], [(0.1, True), (0.1, True)], [3.4]),
        ([(3.0, FIRST), (3.3, SECOND)], [(0.1, True), (0.1, False)], []),
        ([(3.0, FIRST), (3.3, SECOND)], [(0.1, False), (0.1, True)], []),
        # 그대로인 말을 다시 묻지 않는다
        ([(3.0, FIRST), (3.3, FIRST), (3.6, FIRST)], [(0.1, True)], []),
        # 판단하지 못하면 규칙대로 멈춘다
        ([(3.0, FIRST), (3.3, SECOND)], [(0.1, None)], [3.3]),
    ],
)
def test_one_verdict_on_a_partial_does_not_stop(
    monkeypatch: pytest.MonkeyPatch,
    partials: list[tuple[float, str]],
    cut_ins: list[tuple[float, bool | None]],
    stopped: list[float],
) -> None:
    r = cut(monkeypatch, partials, verdicts=DONE, cut_ins=cut_ins, end=5)
    assert r.interrupted == stopped and len(r.asked) == len(cut_ins)


def test_final_stops_with_one_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(3.0, FIRST), (3.5, NEW["ko"])]
    r = cut(monkeypatch, script, verdicts=DONE, cut_ins=[(0.1, True), (0.1, True)])
    assert r.interrupted == [3.6]


# --- 잘못 멈췄으면 이어 말하기 ---


def stopped(at: float, final: str) -> list[tuple[float, str]]:
    return [(at, FIRST), (at + 0.3, SECOND), (at + 1.0, final)]


@pytest.mark.parametrize("judge", [True, False])
@pytest.mark.parametrize(
    "final", ["", "응", "아 진짜?", TWO], ids=["empty", "ok", "really", "echo"]
)
def test_wrong_stop_goes_on_from_the_cut_sentence(
    monkeypatch: pytest.MonkeyPatch, final: str, judge: bool
) -> None:
    options: dict[str, Any] = {"verdicts": DONE, "cut_ins": YES} if judge else {}
    r = cut(monkeypatch, stopped(6.0, final), **options)
    assert len(r.interrupted) == 1 and len(r.answered) == 1
    # 첫 문장은 다 들었다. 둘째 문장부터 다시 말한다
    assert r.spoken[-2:] == [to_speech(TWO), to_speech(THREE)] and r.spoken.count(ONE) == 1
    assert r.spoken_at[-2] == 7.0
    assert [t.content for t in r.call.history] == [ASK["ko"], f"{ONE} {TWO} {THREE}"]
    assert len(r.latencies) == 1


def test_answer_still_being_made_is_kept_through_a_wrong_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = ["첫째 문장을 말할게. 둘째 문장은 여기서| 끝나는 거야. 셋째 문장도| 말할게."]
    for early in (True, False):
        r = cut(
            monkeypatch,
            stopped(2.0, ""),
            verdicts=DONE,
            cut_ins=YES,
            replies=replies,
            chunk_seconds=1.5,
            early=early,
        )
        assert len(r.answered) == 1
        said = "첫째 문장을 말할게. 둘째 문장은 여기서 끝나는 거야. 셋째 문장도 말할게."
        assert r.call.history[-1].content == said


def test_wrong_stop_right_after_an_unsure_start_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(2.4, "…계란은 어디에"), (2.7, "…계란은 어디에 두면"), (3.2, "")]
    r = pause(monkeypatch, script)
    assert len(r.answered) == 1
    assert [t.content for t in r.call.history] == ["우유랑", "우유는 냉장고에 넣어."]


def test_words_kept_before_a_wrong_stop_are_answered_after(monkeypatch: pytest.MonkeyPatch) -> None:
    r = cut(monkeypatch, [(3.0, "싫어"), *stopped(6.0, "")], end=30)
    assert [text for _, text in r.answered] == [ASK["ko"], "싫어"]
    assert r.answered[1][0] == 15.0


def test_check_in_goes_on_after_a_wrong_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(
        monkeypatch,
        stopped(2.0, ""),
        None,
        check_in=True,
        barge_in=True,
        replies=["요즘 잘 지내?"],
        sentence_seconds=4.0,
        end=20,
    )
    assert r.spoken[1:] == ["요즘 잘 지내?"] * 2
    assert [t.content for t in r.call.history] == ["요즘 잘 지내?"]


def test_after_a_wrong_stop_only_a_final_stops_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """같은 에코에 멈췄다 잇기를 되풀이하지 않는다."""
    script = [*stopped(6.0, ""), (8.0, FIRST), (8.3, SECOND), (9.0, "")]
    r = cut(monkeypatch, script)
    assert len(r.interrupted) == 1
    r = cut(monkeypatch, [*script[:-1], (9.0, NEW["ko"])])
    assert r.interrupted == [6.3, 9.0] and r.answered[1][1] == NEW["ko"]
    r = cut(monkeypatch, [*script[:3], (8.0, "…살려줘"), (8.3, "…살려줘"), (9.0, "살려줘")])
    assert r.interrupted == [6.3, 8.3]


@pytest.mark.parametrize("after", ["잠깐만", "interrupt"])
def test_stopped_answer_is_not_resumed_when_the_user_stops_it(
    monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    script = [(6.0, FIRST), (6.3, SECOND), (7.0, "잠깐만" if after == "잠깐만" else "")]
    controls = [(6.6, "interrupt")] if after == "interrupt" else None
    r = cut(monkeypatch, script, controls=controls, tail_seconds=30.0, end=20)
    # 셋째 문장은 아직 만드는 중이었다. 둘째 문장도 다시 말하지 않는다
    assert r.interrupted == [6.3] and r.spoken[1:] == [ONE, to_speech(TWO)]
    assert r.closed == [6.6 if after == "interrupt" else 7.0]


def test_log_tells_why_ai_stopped_and_went_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    cut(monkeypatch, stopped(6.0, ""), verdicts=DONE, cut_ins=YES)
    cut(monkeypatch, [(6.0, "불났어")])
    lines = [m for r in caplog.records if (m := r.getMessage()).startswith("통화 말")]
    assert lines == [
        "통화 말 멈춤 sid=s 까닭=판단 전사=부분 소리뒤=5250ms",
        "통화 말 이음 sid=s 까닭=빈확정 멈춤=650ms",
        "통화 말 멈춤 sid=s 까닭=위급 전사=확정 소리뒤=5000ms",
    ]
    assert "이불" not in caplog.text and "불났어" not in caplog.text


def test_unclear_final_after_a_stop_is_kept_until_the_answer_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """끝까지 들으니 AI의 말과 구별되지 않는다. 이어 말하고, 멈추지 않았을 때처럼 나중에 답한다."""
    r = cut(monkeypatch, stopped(6.0, "살마서 햇빛에"), end=30)
    assert len(r.interrupted) == 1
    assert r.answered[1] == (15.0, "살마서 햇빛에")


# --- 말로 시킨 일과 함께 (#226) ---


def test_order_is_not_sent_while_the_user_is_still_talking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, ORDER), (2.2, "…말고"), (3.0, "말고 두부 넣어줘")]
    r = order(
        monkeypatch,
        script,
        verdicts=UNSURE,
        plan_seconds=1.5,
        acts=[(0.0, [MILK])],
        barge_in=True,
        cut_ins=[],
    )
    assert [at for at, _ in r.acted] == [4.5]


def test_result_is_told_after_a_wrong_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """잘못 멈춰도 저장한 일을 다시 하지 않고 결과를 들려준다."""
    r = order(
        monkeypatch,
        [(1.0, ORDER), *stopped(2.0, "")],
        acts=[(0.0, [MILK])],
        replies=["", "우유 장보기에 넣어 뒀어."],
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        end=20,
    )
    assert len(r.interrupted) == 1 and len(r.acted) == 1
    assert "장보기에 추가" in r.spoken[-1] and service.RETRY["ko"] not in r.spoken
    assert r.call._untold == []


def test_untold_result_and_the_answer_are_each_told_once_after_a_wrong_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """앞 턴의 결과를 먼저 말하고 답하던 중에 잘못 멈췄다. 이미 들은 결과는 되풀이하지 않는다."""
    script = [(1.0, ORDER), (2.0, NEW["ko"]), *stopped(7.0, "")]
    r = order(
        monkeypatch,
        script,
        verdicts=DONE,
        acts=[(0.0, [MILK])],
        replies=["", "우유 장보기에 넣어 뒀어.", "찬물에 살살 주물러."],
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        end=20,
    )
    assert len(r.interrupted) == 2
    assert sum("장보기에 추가" in t for t in r.spoken) == 1
    assert r.spoken[-2:] == ["찬물에 살살 주물러."] * 2
    assert r.call._untold == []


def test_answer_after_the_filler_waits_for_the_user_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """뜸을 들인 뒤에도 본 답은 사용자가 말하는 중이면 시작하지 않는다."""
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.8, "…으"), (4.0, "")],
        plan_seconds=1.6,
        acts=[(0.4, [MILK])],
        replies=["", "우유 장보기에 넣어 뒀어."],
        barge_in=True,
        cut_ins=[],
    )
    assert r.spoken[1:] == [service.FILLER["ko"], "우유 장보기에 넣어 뒀어."]
    assert r.heard_at[-1] == 4.0


def test_blocked_result_line_does_not_throw_away_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """앞 턴의 결과가 가드에 걸려도 이번 말의 답은 그대로 말한다."""
    blocked = chat.blocked
    monkeypatch.setattr(
        chat,
        "blocked",
        lambda t, *a, **k: t.startswith("'우유'를") or blocked(t, *a, **k),
    )
    monkeypatch.setattr(service.Call, "_safe", lambda self, text, *_: readable(text))
    r = order(
        monkeypatch,
        [(1.0, ORDER), (2.0, NEW["ko"])],
        acts=[(0.0, [MILK])],
        replies=["찬물에 살살 주물러."] * 3,
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        reply_seconds=1.0,
        end=30,
    )
    assert r.spoken[-1] == "찬물에 살살 주물러."


# --- 되묻기와 이어 말하기 (#235) ---


@pytest.mark.parametrize(
    ("first", "results", "at"),
    # 둘째는 한 일을 다 듣고 되묻는 말을 듣다가 멈춘다
    [(SALON, [NO_TIME], 2.0), (f"우유 장보기에 넣고 {SALON}", [MILK, NO_TIME], 6.0)],
    ids=["question", "done and question"],
)
def test_question_is_asked_again_after_a_wrong_stop_and_answered_once(
    monkeypatch: pytest.MonkeyPatch, first: str, results: list[Any], at: float
) -> None:
    r = order(
        monkeypatch,
        [(1.0, first), *stopped(at, ""), (18.0, "세 시")],
        plan=salon_plan,
        acts=[(0.0, results), (0.0, [SALON_DONE])],
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        end=30,
    )
    assert len(r.interrupted) == 1 and len(r.acted) == 2
    assert kinds(r)[1] == ["ADD_EVENT"]
    assert sum("몇 시로 넣을까?" in t for t in r.spoken) == 2
    assert "미용실" in r.spoken[-1]
    # 한 일은 한 번만 적히고, 다 들려줬으면 남지 않는다
    assert len(r.call._done) == len(results)
    assert r.call._untold == [] and r.call._unheard == []


def test_answer_during_a_stop_is_joined_with_the_question(monkeypatch: pytest.MonkeyPatch) -> None:
    r = order(
        monkeypatch,
        [(1.0, SALON), *stopped(2.0, "세 시로 해줘")],
        plan=salon_plan,
        acts=[(0.0, [NO_TIME]), (0.0, [SALON_DONE])],
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        end=20,
    )
    assert kinds(r) == [["ADD_EVENT"], ["ADD_EVENT"]]
    assert r.spoken.count("몇 시로 넣을까?") == 1 and r.call._untold == []


@pytest.mark.parametrize(("again", "sent"), [(4.0, 1), (12.0, 2)], ids=["before", "after"])
def test_same_order_around_a_retold_result(
    monkeypatch: pytest.MonkeyPatch, again: float, sent: int
) -> None:
    """다시 말하는 결과를 다 듣기 전이면 두 번 넣지 않는다. 들은 뒤면 새로 시킨 것이다."""
    r = order(
        monkeypatch,
        [(1.0, ORDER), *stopped(2.0, ""), (again, ORDER)],
        acts=[(0.0, [MILK]), (0.0, [MILK])],
        barge_in=True,
        cut_ins=YES,
        sentence_seconds=4.0,
        end=30,
    )
    assert len(r.acted) == len(r.call._done) == sent
    assert r.call._untold == [] and r.call._unheard == []
