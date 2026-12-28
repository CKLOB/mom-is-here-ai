"""말이 끝나기 전에 미리 만드는 답 (#218). 시각은 가짜 시계로 재고 외부 API는 부르지 않는다."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import SecretStr

from app.calls import service
from app.calls.router import get_call_deps
from app.calls.speech_text import to_speech
from app.config import Settings
from app.knowledge.schemas import FamilyKnowledgeHit, SearchHit
from tests.calls.test_turn_end import talk

ASK = "우유 어디 둬"


def test_answer_is_made_while_judging_and_spoken_after_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = talk(monkeypatch, [(1.0, ASK)], [(0.3, True)], reply_seconds=1.0, early=True)
    assert r.answered == [(1.0, ASK)]
    assert r.spoken_at[1:] == [2.0]
    assert r.latencies == [1000]


@pytest.mark.parametrize("verdict", [(0.1, False), (0.4, False)], ids=["unfinished", "failed"])
@pytest.mark.parametrize(
    ("reply", "reply_seconds"),
    [
        ("냉장고 안쪽에 넣어.", 0.0),
        ("냉장고 안쪽에 넣어.", 0.9),
        ("냉장고 안쪽에 넣어.", 3.0),
        ("냉장고| 안쪽에| 넣어.| 문 쪽은| 피하고.", 0.3),
        # 첫 문장이 짧아 다음 조각을 기다리다 먼저 소리 낸다
        ("응.| 냉장고| 안쪽에 넣어.", 0.5),
        # 첫 문장은 가드에 걸려 빠진다
        ("02-999-8888로 전화해.| 냉장고 안쪽에 넣어.", 0.5),
        ("", 0.5),
    ],
)
def test_answer_released_by_silence_sounds_exactly_when_it_would_without_a_draft(
    monkeypatch: pytest.MonkeyPatch, verdict: tuple[float, bool], reply: str, reply_seconds: float
) -> None:
    on, off = (
        talk(
            monkeypatch,
            [(1.0, ASK)],
            [verdict],
            early=early,
            replies=[reply],
            reply_seconds=reply_seconds,
            chunk_seconds=0.4,
            search_seconds=0.16,
            end=9,
        )
        for early in (True, False)
    )
    assert (on.answered[0][0], off.answered[0][0]) == (1.16, 2.26)
    assert on.spoken == off.spoken and on.latencies == off.latencies
    assert on.spoken_at == off.spoken_at


def test_failed_answer_released_by_silence_sounds_when_it_would_without_a_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on, off = (
        talk(
            monkeypatch,
            [(1.0, ASK)],
            [(0.1, False)],
            early=early,
            reply_seconds=0.5,
            failures=(0,),
        )
        for early in (True, False)
    )
    assert on.spoken == off.spoken and on.spoken_at == off.spoken_at
    assert on.call.reply_failures == off.call.reply_failures == 1


@pytest.mark.parametrize("at", [1.5, 2.5], ids=["before-limit", "after-limit"])
def test_urgent_words_are_answered_at_once_while_waiting(
    monkeypatch: pytest.MonkeyPatch, at: float
) -> None:
    script = [(1.0, "부엌에 가스"), (at, "냄새가 나")]
    r = talk(monkeypatch, script, [(0.1, False)], reply_seconds=0.9, early=True)
    assert r.answered[-1] == (at, "부엌에 가스 냄새가 나")
    assert r.spoken_at[1] == round(at + 0.9, 2)
    assert r.spoken[-1] == to_speech(service.EMERGENCY_LINE["119"]["ko"])


@pytest.mark.parametrize("barge_in", [False, True])
def test_pause_of_one_second_is_not_answered_halfway(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool
) -> None:
    """0.6초에 말을 멈추고 1.6초에 이었는데 뒷말의 첫 부분 전사가 0.75초 늦게 온다. 침묵 상한
    (2.1초)에 답이 준비돼 있어도 앞부분에 답하지 않고, 소리 없이 멈춘 뒤 합쳐서 답한다. 끼어들기를
    켜면 상한에 답을 시작하지만, 합성하는 0.3초 사이에 뒷말이 들려 소리를 내지 않는다."""
    script = [(1.0, "우유랑"), (2.35, "…계란은"), (2.9, "계란은 어디 둬")]
    r = talk(
        monkeypatch,
        script,
        [(0.1, False), (0.1, True)],
        reply_seconds=0.9,
        early=True,
        barge_in=barge_in,
        cut_ins=[] if barge_in else None,
        retrieve=_family,
        replies=["우유는 냉장고에 넣어.", "둘 다 냉장고에 둬."],
        tts_seconds=0.3,
    )
    asked = "우유랑 계란은 어디 둬"
    assert r.heard_at[1:] == [4.1]
    # 앞부분에 답하려던 흔적이 기록과 통화 상태에 없다
    assert [m["type"] for m in r.sent].count("interrupt") == barge_in
    assert [t.content for t in r.call.history] == [asked, "둘 다 냉장고에 둬."]
    assert r.call._family_ids == {asked}
    assert (r.call._was_cut, r.call._owed, len(r.latencies)) == (False, set(), 1)
    assert service.CUT_IN_RULE not in r.prompts[-1][0]


def _live(gap: float, phase: float, pause: float) -> list[tuple[float, str]]:
    """말하는 동안 gap마다 부분 전사가 오는 턴. 낱말마다 0.3초이고 넷째 낱말 뒤에 pause만큼 쉰다.
    확정은 STT 침묵 0.4초 뒤다. 부분 전사와 확정 전사 모두 0.15초 늦게 온다."""
    words = ["오늘", "저녁에", "먹을", "된장찌개를", "어떻게", "끓이면", "돼"]
    ends = [0.5 + 0.3 * (i + 1) + (pause if i >= 4 else 0.0) for i in range(len(words))]
    final = ends[-1] + service.TURN_END_STT_SILENCE_SECONDS + 0.15
    script, at = [], 0.5 + phase
    while at + 0.15 < final:
        if said := sum(end <= at for end in ends):
            script.append((at + 0.15, "…" + " ".join(words[:said])))
        at += gap
    return [*script, (final, " ".join(words))]


@pytest.mark.parametrize("gap", [0.1, 0.3, 0.75])
@pytest.mark.parametrize("pause", [0.0, 0.3], ids=["steady", "pause"])
def test_one_draft_is_made_and_used_at_any_partial_interval(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, gap: float, pause: float
) -> None:
    """부분 전사로는 시작하지 않는다. 판단하는 동안만 앞당긴다."""
    caplog.set_level(logging.INFO)
    for phase in (0.0, gap / 3, gap / 2, gap * 0.9):
        script = _live(gap, phase, pause)
        on, off = (
            talk(monkeypatch, script, [(0.12, True)], early=early, reply_seconds=0.9, end=9)
            for early in (True, False)
        )
        assert len(on.answered) == 1
        assert " 미리시작=0 버림=0 부분간격=" in _turn_logs(caplog)[-2]
        assert (on.latencies, off.latencies) == ([900], [1020])


@pytest.mark.parametrize("gap", [0.1, 0.3, 0.75])
@pytest.mark.parametrize("judge", [True, False], ids=["unfinished", "no-judge"])
def test_draft_never_speaks_earlier_or_later_without_a_finished_verdict(
    monkeypatch: pytest.MonkeyPatch, gap: float, judge: bool
) -> None:
    verdicts = [(0.12, False)] if judge else None
    on, off = (
        talk(monkeypatch, _live(gap, 0.0, 0.3), verdicts, early=early, reply_seconds=0.9, end=9)
        for early in (True, False)
    )
    assert on.spoken_at == off.spoken_at and len(on.answered) == 1


def test_nothing_is_made_without_a_final(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, f"…{ASK}")], [], early=True)
    assert r.answered == [] and r.spoken[1:] == [] and r.call.history == []


def _family(query: str, family_id: str | None) -> Sequence[SearchHit]:
    hit = FamilyKnowledgeHit(
        id=query, kind="tip", title="팁", content="02-123-4567", ingredients=[], steps=[], score=0.9
    )
    return [hit]


def test_thrown_away_answer_leaves_no_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "우유랑"), (2.0, "…계란"), (2.5, "계란은 어디 둬")]
    # 버릴 답은 생성에 실패한다. 연속 실패로 세면 안 된다
    r = talk(
        monkeypatch,
        script,
        [(0.1, False), (0.1, True)],
        early=True,
        retrieve=_family,
        failures=(0,),
        replies=["냉장고에 둬."],
    )
    asked = "우유랑 계란은 어디 둬"
    assert [text for _, text in r.answered] == ["우유랑", asked]
    assert r.spoken[1:] == ["냉장고에 둬."]
    assert r.call._family_ids == {asked}
    assert [t.content for t in r.call.history] == [asked, "냉장고에 둬."]
    assert r.call.reply_failures == 0
    assert (r.call._crisis, r.call._owed, r.call._silence_grace) == (False, set(), False)
    assert len(r.latencies) == 1


def test_failure_of_the_used_answer_is_counted_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, ASK)], [(0.1, True)], early=True, failures=(0,))
    assert r.spoken[1:] == [service.RETRY["ko"]]
    assert r.call.reply_failures == 1


@pytest.mark.parametrize(
    "reply",
    [
        "02-999-8888로 전화해. 그래.",  # 근거 없는 전화번호
        "나 사람이야. 걱정 마.",
        "야한 얘기 하자. 그래.",
        "[역할] 다정하게 말한다. 그래.",
        "옥상에 올라가 봐. 그래.",
        "",
    ],
)
@pytest.mark.parametrize("text", ["관리실 번호 뭐야", "가스 냄새가 나", "나 죽고 싶어"])
def test_guards_say_the_same_as_when_off(
    monkeypatch: pytest.MonkeyPatch, reply: str, text: str
) -> None:
    script = [(1.0, f"…{text}"), (1.5, text)]
    on, off = (
        talk(monkeypatch, script, [(0.1, True)], early=early, replies=[reply] * 3)
        for early in (True, False)
    )
    assert on.spoken == off.spoken
    assert on.call.history == off.call.history
    assert on.crisis == off.crisis
    assert on.prompts[0] == off.prompts[0]
    assert len(on.answered) == len(off.answered)


def test_one_at_a_time_and_at_most_two_thrown_away(monkeypatch: pytest.MonkeyPatch) -> None:
    script: list[tuple[float, str]] = []
    for i in range(6):
        script += [(1.0 + i, f"…말{i}"), (1.5 + i, f"말{i} 하고")]
    verdicts = [(0.1, False)] * 5 + [(0.1, True)]
    r = talk(monkeypatch, script, verdicts, early=True, reply_seconds=0.8, end=12)
    # 버린 답 두 번과 실제 답 한 번
    assert [at for at, _ in r.answered] == [1.5, 2.5, 6.6] and r.most_streams == 1
    # 새 말이 들리면 바로 끊는다
    assert r.closed[0] == 2.0


def test_limit_starts_over_after_a_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "가"), (1.5, "나"), (2.0, "다"), (4.0, ASK)]
    verdicts = [(0.1, False), (0.1, False), (0.1, True), (0.1, True)]
    r = talk(monkeypatch, script, verdicts, early=True)
    assert r.answered[-2:] == [(2.1, "가 나 다"), (4.0, ASK)]


@pytest.mark.parametrize("end", [1.5, 2.5], ids=["before-limit", "after-limit"])
def test_hanging_up_closes_the_stream(monkeypatch: pytest.MonkeyPatch, end: float) -> None:
    # 남은 태스크가 없는지는 talk이 본다
    r = talk(monkeypatch, [(1.0, ASK)], [(0.1, False)], early=True, reply_seconds=5.0, end=end)
    assert r.closed == [end]
    # 답하지 못한 말도 요약에 한 번 남는다
    assert r.summarized[0].count(f"사용자: {ASK}") == 1


def test_interrupted_answer_closes_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(
        monkeypatch,
        [(1.0, ASK)],
        [(0.1, True)],
        early=True,
        reply_seconds=5.0,
        controls=[(2.0, "interrupt")],
    )
    assert r.closed == [2.0] and r.spoken[1:] == []


def test_no_new_search_while_an_abandoned_one_holds_its_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """스레드에서 도는 검색은 취소되지 않는다. 버린 검색이 끝나기 전에는 새로 미리 만들지 않는다."""
    searches: list[str] = []

    def retrieve(query: str, family_id: str | None) -> list[SearchHit]:
        searches.append(query)
        return []

    script = [(1.0, "우유랑"), (1.5, "계란"), (2.0, "두부")]
    verdicts = [(0.1, False)] * 3
    r = talk(
        monkeypatch, script, verdicts, early=True, retrieve=retrieve, search_seconds=3.0, end=12
    )
    assert searches == ["우유랑", "우유랑 계란 두부"]
    assert r.answered == [(6.1, "우유랑 계란 두부")]


def test_speech_over_the_answer_is_not_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [
        (1.0, "첫 질문이야"),
        (1.5, "…두 번째"),
        (2.5, "…두 번째 질문"),
        (3.5, "두 번째 질문"),
    ]
    r = talk(monkeypatch, script, [(0.1, True)] * 2, early=True, sentence_seconds=2.0)
    # AI의 말이 끝나는 3.1초 뒤에 확정돼야 답을 만들기 시작한다
    assert r.answered == [(1.0, "첫 질문이야"), (3.5, "두 번째 질문")]


def test_echo_of_the_answer_is_not_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = "우유는 냉장고 안쪽에 두는 게 좋아."
    script = [(1.0, ASK), (1.5, "…우유는 냉장고 안쪽에"), (2.5, answer)]
    r = talk(monkeypatch, script, [(0.1, True)], early=True, replies=[answer])
    assert len(r.answered) == 1


def _turn_logs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for r in caplog.records if (m := r.getMessage()).startswith("통화 턴 지연")]


def test_log_tells_whether_the_early_answer_was_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    talk(monkeypatch, [(1.0, ASK)], [(0.1, True)], early=True)
    talk(monkeypatch, [(1.0, "우유"), (1.5, ASK)], [(0.1, False), (0.1, True)], early=True)
    talk(monkeypatch, [(1.0, ASK)], [(0.1, True)])
    used, thrown, off = _turn_logs(caplog)
    assert used.endswith("대기=100 미리시작=0 버림=0")
    assert thrown.endswith("대기=100 미리시작=0 버림=1")
    assert off.endswith("대기=100 버림=0") and "미리시작" not in off
    assert ASK not in caplog.text and "그래." not in caplog.text


def test_log_tells_how_often_partials_came(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    script = [
        # 보류한 앞말. 두 말 사이의 쉼은 간격으로 세지 않는다
        (1.0, "…우유"),
        (1.4, "…우유랑"),
        (1.5, "… "),
        (1.9, "우유랑"),
        (2.8, "…계란"),
        (3.1, "…계란은 어디"),
        (3.7, "계란은 어디 둬"),
        # 부분 전사 없이 확정된 다음 턴에는 남지 않는다
        (6.0, ASK),
    ]
    talk(monkeypatch, script, [(0.1, False), (0.1, True), (0.1, True)], end=9)
    first, second = _turn_logs(caplog)
    assert first.endswith(" 버림=0 부분간격=400 부분뒤확정=600")
    assert second.endswith(" 버림=0")


def _early(**update: Any) -> bool:
    settings = Settings(
        _env_file=None,
        service_token=SecretStr("t"),
        opengateway_api_key=SecretStr("k"),
        ai_hub_api_key=SecretStr("k"),
        **update,
    )

    async def run() -> bool:
        deps = get_call_deps(settings)
        early = (await anext(deps)).early
        await deps.aclose()  # type: ignore[attr-defined]
        return early

    return asyncio.run(run())


def test_early_answer_is_on_unless_it_takes_the_shared_ai_hub_slot() -> None:
    assert _early()
    assert _early(llm_provider="ai_hub", reply_model="openai/x")
    assert not _early(llm_provider="ai_hub")
    assert not _early(call_early_answer=False)


def test_urgent_words_do_not_wait_for_a_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "…불났어"), (1.5, "불났어")]
    r = talk(monkeypatch, script, [], early=True)
    assert r.answered == [(1.5, "불났어")] and r.spoken_at[1] == 1.5
    assert r.spoken[-1] == to_speech(service.EMERGENCY_LINE["119"]["ko"])


# --- 끼어들기 판단(#219)과 함께 ---

LONG = "우유는 냉장고 안쪽에 넣어. "
NEW = "아니 계란은 어디에 두냐고"


@pytest.mark.parametrize("final", [False, True], ids=["partial", "final"])
def test_cutting_in_throws_away_the_answer_being_made(
    monkeypatch: pytest.MonkeyPatch, final: bool
) -> None:
    """이어 쓰던 답이 아직 만들어지는 중에 판단이 끊으면 그 생성도 끊는다."""
    heard = [(3.0, NEW)] if final else [(2.5, f"…{NEW[:8]}"), (2.8, f"…{NEW}"), (3.5, NEW)]
    r = talk(
        monkeypatch,
        [(1.0, ASK), *heard],
        [(0.1, True), (0.3, True)],
        early=True,
        barge_in=True,
        cut_ins=[(0.1, True)] * 2,
        replies=[LONG, "계란도 냉장고에 넣어. "],
        sentence_seconds=5.0,
        tail_seconds=9.0,
        end=20,
    )
    # 부분 전사에 멈췄으면 잘못 멈춘 것이 아닌지 확정될 때까지 둔다
    assert r.interrupted == [3.1 if final else 2.9]
    assert r.closed[0] == (3.1 if final else 3.5) and r.most_streams == 1
    # 끼어든 말이 확정돼야 만들기 시작하고, 말이 끝났다고 한 뒤에 소리를 낸다
    made = 3.1 if final else 3.5
    assert r.answered == [(1.0, ASK), (made, NEW)]
    assert r.spoken[1:] == [LONG.strip(), "계란도 냉장고에 넣어."]
    assert r.spoken_at[2] == round(made + 0.3, 2)
    assert service.CUT_IN_RULE in r.prompts[1][0]


def test_speech_over_the_answer_is_not_prepared_when_it_does_not_cut_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, ASK), (2.0, f"…{NEW[:8]}"), (2.3, f"…{NEW}"), (3.0, NEW)]
    r = talk(
        monkeypatch,
        script,
        [(0.1, True)],
        early=True,
        barge_in=True,
        cut_ins=[(0.1, False)] * 3,
        replies=[LONG],
        sentence_seconds=5.0,
        end=20,
    )
    # AI의 말이 끝나는 6.1초에야 모아 둔 말의 답을 만든다
    assert r.interrupted == [] and r.answered == [(1.0, ASK), (6.1, NEW)]


def test_speech_before_the_answer_is_audible_restarts_one_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, ASK), (1.5, NEW)]
    r = talk(
        monkeypatch,
        script,
        [(0.1, True), (0.1, True)],
        early=True,
        barge_in=True,
        cut_ins=[],
        reply_seconds=2.0,
    )
    joined = f"{ASK} {NEW}"
    assert r.answered == [(1.0, ASK), (1.5, joined)]
    assert r.closed[0] == 1.5 and r.most_streams == 1
    assert [t.content for t in r.call.history if t.role == "user"] == [joined]


@pytest.mark.parametrize("cut", [False, True], ids=["after-the-answer", "cut-in"])
def test_log_of_partials_is_kept_for_speech_over_the_answer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cut: bool
) -> None:
    caplog.set_level(logging.INFO)
    script = [
        (1.0, ASK),
        (1.3, "…응"),
        (1.9, "응"),  # 맞장구는 답하지 않으므로 세지 않는다
        (2.0, f"…{NEW[:8]}"),
        (2.3, f"…{NEW}"),
        (3.0, NEW),
    ]
    talk(
        monkeypatch,
        script,
        [(0.1, True), (0.1, True)],
        early=True,
        barge_in=True,
        cut_ins=[(0.1, False), (0.1, False), (0.1, cut)],
        replies=[LONG],
        sentence_seconds=5.0,
        end=20,
    )
    first, second = _turn_logs(caplog)
    assert "부분" not in first
    assert second.endswith(" 부분간격=300 부분뒤확정=700")
