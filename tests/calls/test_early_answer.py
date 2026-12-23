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


def test_answer_waits_for_the_silence_limit_when_speech_may_go_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = talk(monkeypatch, [(1.0, ASK)], [(0.1, False)], reply_seconds=0.5, early=True)
    assert r.answered == [(1.0, ASK)]
    # 답은 1.5초에 다 만들어졌지만 침묵 상한(2.1초) 전에는 소리를 내지 않는다
    assert r.spoken_at[1:] == [2.1]


@pytest.mark.parametrize("judge", [True, False], ids=["judge", "no-judge"])
def test_answer_starts_when_partial_transcript_pauses(
    monkeypatch: pytest.MonkeyPatch, judge: bool
) -> None:
    script = [
        (0.7, "…우유"),
        (0.8, "…우유 어디"),
        (0.9, f"…{ASK}"),
        (1.0, f"…{ASK}"),
        (1.5, f"{ASK}."),
    ]
    verdicts = [(0.1, True)] if judge else None
    r = talk(monkeypatch, script, verdicts, reply_seconds=0.4, early=True)
    assert r.answered == [(1.1, ASK)]
    assert r.spoken_at[1:] == [1.6 if judge else 1.5]
    # 기록에는 확정 전사가 남는다
    assert f"사용자: {ASK}." in r.summarized[0]


@pytest.mark.parametrize("final", ["우유 어디 둬?", "우유 어디에 둬", "35도", "우유 어디 둬 응"])
def test_answer_made_from_other_words_is_thrown_away(
    monkeypatch: pytest.MonkeyPatch, final: str
) -> None:
    """억양(물음표)이나 숫자(3.5와 35)만 달라도 다른 말이다."""
    partial = "3.5도" if final == "35도" else ASK
    script = [(1.0, f"…{partial}"), (1.5, final)]
    r = talk(monkeypatch, script, None, early=True, replies=["버린 답이야.", "맞는 답이야."])
    assert r.answered == [(1.2, partial), (1.5, final)]
    assert r.spoken[1:] == ["맞는 답이야."]


def test_nothing_is_spoken_or_remembered_without_a_final(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, f"…{ASK}")], [], early=True, reply_seconds=0.1)
    assert len(r.answered) == 1
    assert r.spoken[1:] == [] and r.latencies == [] and r.summarized == []
    assert r.call.history == []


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


def test_danger_in_a_partial_does_not_change_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """잘못 들은 부분 전사로 위기 상태나 안전 안내를 만들지 않는다."""
    script = [(1.0, "…죽고 싶어"), (1.5, "죽 끓이고 싶어")]
    r = talk(monkeypatch, script, [(0.1, True)], early=True)
    assert [text for _, text in r.answered] == ["죽고 싶어", "죽 끓이고 싶어"]
    assert not r.crisis and r.spoken[1:] == ["그래."]
    assert service.DANGER_RULE in r.prompts[0][0] and service.DANGER_RULE not in r.prompts[1][0]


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
    assert len(r.answered) == 3 and r.most_streams == 1
    assert r.answered[-1][0] == 6.6
    # 새 말이 들리면 바로 끊는다
    assert r.closed[0] == 1.5


def test_limit_starts_over_after_a_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "…가"), (1.5, "나"), (2.0, "…다"), (2.5, "라"), (4.0, f"…{ASK}"), (4.5, ASK)]
    r = talk(monkeypatch, script, [(0.1, False), (0.1, True), (0.1, True)], early=True)
    assert r.answered[-1] == (4.2, ASK)


@pytest.mark.parametrize("end", [1.1, 1.3], ids=["waiting", "making"])
def test_hanging_up_closes_the_stream(monkeypatch: pytest.MonkeyPatch, end: float) -> None:
    # 남은 태스크가 없는지는 talk이 본다
    r = talk(monkeypatch, [(1.0, f"…{ASK}")], [], early=True, reply_seconds=5.0, end=end)
    assert r.closed == ([] if end == 1.1 else [1.3])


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
    r = talk(monkeypatch, script, [(0.1, True)], early=True, sentence_seconds=2.0)
    assert [text for _, text in r.answered] == ["첫 질문이야"]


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
    script = [(1.0, f"…{ASK}"), (1.5, ASK)]
    talk(monkeypatch, script, [(0.1, True)], early=True)
    talk(monkeypatch, [(1.0, "…우유"), (1.5, ASK)], None, early=True)
    talk(monkeypatch, script, [(0.1, True)])
    used, thrown, off = _turn_logs(caplog)
    assert used.endswith("대기=100 미리시작=-300 버림=0")
    assert thrown.endswith("대기=0 버림=1") and "미리시작" not in thrown
    assert off.endswith("대기=100 버림=0") and "미리시작" not in off
    assert ASK not in caplog.text and "그래." not in caplog.text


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


def test_emergency_line_is_still_added_to_an_early_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "…불났어"), (1.5, "불났어")]
    r = talk(monkeypatch, script, [], early=True)
    assert r.answered == [(1.2, "불났어")]
    assert r.spoken[-1] == to_speech(service.EMERGENCY_LINE["119"]["ko"])


def test_answer_made_without_the_danger_rule_is_thrown_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """부분 전사의 문장부호가 위험 낱말을 가렸으면 낱말이 같아도 위험한 말의 답을 새로 만든다."""
    script = [(1.0, "…부엌에 가스... 냄새가 나"), (1.5, "부엌에 가스 냄새가 나")]
    r = talk(monkeypatch, script, [], early=True)
    assert [service.DANGER_RULE in system for system, _ in r.prompts] == [False, True]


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
        cut_ins=[(0.1, True)],
        replies=[LONG, "계란도 냉장고에 넣어. "],
        sentence_seconds=5.0,
        tail_seconds=9.0,
        end=20,
    )
    cut = 3.1 if final else 2.8
    assert r.interrupted == [cut] and r.closed[0] == cut and r.most_streams == 1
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
