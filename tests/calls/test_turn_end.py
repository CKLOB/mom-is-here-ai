"""말 끝 판단 (#129). 시각은 가짜 이벤트 루프 시계로 재고 외부 API는 부르지 않는다."""

import asyncio
import json
import logging
import selectors
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from anthropic.types import MessageParam
from pydantic import SecretStr, ValidationError

from app.actions.groups import NO_GROUPS, can_change_rule, with_device
from app.actions.results import ActionResult
from app.actions.schemas import ActionCommand, PlanRequest, PlanResponse
from app.calls import service, turn_end
from app.calls.router import get_call_deps
from app.calls.schemas import CallContext
from app.calls.service import Call, CallDeps, CallSummary
from app.calls.speech_text import to_speech
from app.calls.ticket import CallTicket
from app.calls.wake_up import WakeUpProposal
from app.chat.schemas import TaskCandidate
from app.chat.service import prompt
from app.config import Settings
from app.errors import ProblemError
from app.language import Language
from app.life import LifeLookup
from app.voice.service import Heard
from app.web_search import Found, WebSearch


class _Selector(selectors.SelectSelector):
    """기다리는 대신 시계를 앞으로 돌린다."""

    now = 1000.0

    def select(self, timeout: float | None = None) -> Any:
        assert timeout is not None, "아무 타이머도 없이 멈췄다"
        self.now += max(0.0, timeout)
        return super().select(0)


class FakeTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self.fake = _Selector()
        super().__init__(self.fake)

    def time(self) -> float:
        return self.fake.now


@dataclass
class Talk:
    """통화 하나의 결과. 시각은 듣기 시작부터 잰 초다."""

    answered: list[tuple[float, str]] = field(default_factory=list)
    judged: list[str] = field(default_factory=list)
    # 끼어든 말인지 물은 말
    asked: list[str] = field(default_factory=list)
    spoken: list[str] = field(default_factory=list)
    spoken_at: list[float] = field(default_factory=list)
    # 앱에 소리를 보낸 시각
    heard_at: list[float] = field(default_factory=list)
    sent: list[dict[str, Any]] = field(default_factory=list)
    summarized: list[str] = field(default_factory=list)
    leftover_tasks: int = 0
    crisis: bool = False
    # LLM에 간 (시스템 프롬프트, 메시지)와 앱에 interrupt를 보낸 시각
    prompts: list[tuple[str, list[MessageParam]]] = field(default_factory=list)
    interrupted: list[float] = field(default_factory=list)
    # LLM 스트림이 닫힌 시각과 동시에 열려 있던 최대 개수, 끝난 통화의 상태 (#218)
    closed: list[float] = field(default_factory=list)
    open_streams: int = 0
    most_streams: int = 0
    # 명령을 물은 시각과 요청, server에 보낸 시각과 명령, 그 결과를 받은 시각 (#226)
    planned: list[tuple[float, PlanRequest]] = field(default_factory=list)
    acted: list[tuple[float, list[str]]] = field(default_factory=list)
    settled: list[float] = field(default_factory=list)
    # 기록을 찾아 달라고 한 시각, 이번 말, 앞말 (#241)
    looked: list[tuple[float, str, str | None]] = field(default_factory=list)
    # 웹에서 찾아야 하는지 물은 말, 웹에서 찾기 시작한 시각과 찾을 말 (#251)
    needed: list[str] = field(default_factory=list)
    searched: list[tuple[float, str]] = field(default_factory=list)
    # 폰의 결과를 읽은 시각과 actionId (#238)
    read: list[tuple[float, int]] = field(default_factory=list)
    call: Any = field(default=None, compare=False)

    @property
    def latencies(self) -> list[int]:
        return [m["sttFinalToFirstAudioMs"] for m in self.sent if m["type"] == "latency"]


# (판단에 걸리는 초, 끝났는지)
Verdict = tuple[float, bool]


def talk(
    monkeypatch: pytest.MonkeyPatch,
    script: list[tuple[float, str]],
    verdicts: list[Verdict] | None,
    *,
    end: float = 7.0,
    language: Language = "ko",
    controls: Sequence[tuple[float, str | dict[str, Any]]] | None = None,
    max_seconds: float = 600,
    check_in: bool = False,
    reply_seconds: float = 0.0,
    judge: httpx.AsyncBaseTransport | None = None,
    barge_in: bool = False,
    replies: list[str] | None = None,
    sentence_seconds: float = 0.0,
    greeting_seconds: float = 0.0,
    cut_ins: list[tuple[float, bool | None]] | None = None,
    interrupt_seconds: float = 0.0,
    early: bool = False,
    retrieve: service.Retrieve = lambda query, family_id: [],
    search_seconds: float = 0.0,
    failures: tuple[int, ...] = (),
    tail_seconds: float = 0.0,
    tts_seconds: float = 0.0,
    chunk_seconds: float = 0.0,
    context: CallContext | None = None,
    plan: Callable[[PlanRequest], PlanResponse] | None = None,
    plan_seconds: float = 0.0,
    acts: list[tuple[float, list[ActionResult] | None]] | None = None,
    can_act: bool = True,
    tasks: list[str] | None = None,
    look_ups: list[tuple[float, LifeLookup | None]] | None = None,
    can_lookup: bool = True,
    capabilities: list[str] | None = None,
    reads: list[tuple[float, ActionResult | None]] | None = None,
    proposal: WakeUpProposal | None = None,
    finds: list[tuple[float, Found | None]] | None = None,
    needs: bool = False,
    can_search: bool = True,
) -> Talk:
    """script는 (시각, 전사)이고 `…`로 시작하면 부분 전사다. verdicts가 None이면 판단을 끈다.
    replies는 차례로 할 답이고 다 쓰면 "그래."다. 문장마다 sentence_seconds 동안 재생된다.
    judge가 있으면 실제 판단 클라이언트를 이 가짜 전송으로 쓴다. cut_ins는 끼어든 말인지 물을 때마다
    (걸리는 초, 판단)이고 None이면 묻지 않는다. interrupt_seconds는 앱에 멈춤을 보내는 시간이다.
    failures는 재시도 가능한 오류로 실패할 답변 생성의 차례(0부터)이고, tail_seconds는 답을 다 준 뒤
    스트림이 끝나기까지의 시간이다. chunk_seconds가 있으면 답을 `|`에서 나눠 그 간격으로 준다.
    plan은 말을 명령으로 바꾸는 함수이고, acts는 server가 명령을 받을 때마다 (걸리는 초, 결과)다.
    tasks는 요약 모델이 낼 할 일이다. tts_seconds는 합성을 부르고 첫 소리가 오기까지의 시간이다.
    look_ups는 server가 기록을 찾을 때마다 (걸리는 초, 찾은 것)이고 None이면 찾지 않는다.
    capabilities는 티켓의 deviceCapabilities이고, reads는 폰의 결과를 읽을 때마다 (걸리는 초,
    결과)다. controls에는 메시지를 통째로 넣을 수도 있다. proposal은 티켓의 wakeUpProposal이다.
    finds는 웹에서 찾을 때마다 (걸리는 초, 찾은 것)이고 None이면 찾지 않는다. needs는 애매한 말을
    찾아야 한다고 판단하는지다."""
    result = Talk()

    async def inline(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if search_seconds and func is (retrieve if looks else prompt):
            await asyncio.sleep(search_seconds)
        if func is planner:
            result.planned.append((now(), args[0]))
            await asyncio.sleep(plan_seconds)
        return func(*args, **kwargs)

    def planner(req: PlanRequest) -> PlanResponse:
        assert plan is not None
        return plan(req)

    def now() -> float:
        return round(asyncio.get_running_loop().time() - began, 2)

    began = 0.0
    looks = look_ups is not None and can_lookup

    async def main() -> None:
        nonlocal began
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(service, "time", SimpleNamespace(perf_counter=loop.time))
        monkeypatch.setattr(asyncio, "to_thread", inline)
        began = loop.time()
        left = iter(verdicts or [])
        answers = iter(replies or [])
        cut_in_verdicts = iter(cut_ins or [])
        outcomes = iter(acts or [])
        lookups = iter(look_ups or [])
        phone_results = iter(reads or [])
        web_results = iter(finds or [])

        async def until(at: float) -> None:
            await asyncio.sleep(began + at - loop.time())

        async def transcribe(audio: AsyncIterator[bytes], _: Language) -> AsyncIterator[Heard]:
            for at, text in script:
                await until(at)
                yield Heard(final=not text.startswith("…"), text=text.removeprefix("…"))
            await until(10_000)

        async def speak(text: str, *_: Any) -> AsyncIterator[bytes]:
            if result.spoken:
                # 합성은 묶어서 하므로, 묶인 문장 수만큼 재생 시간이 늘어난다
                done, rest = service.split_sentences(text, language)
                seconds = sentence_seconds * (len(done) + bool(rest))
            else:
                seconds = greeting_seconds
            result.spoken.append(text)
            result.spoken_at.append(round(loop.time() - began, 2))
            await asyncio.sleep(tts_seconds)
            yield bytes(max(2, int(seconds * 32000)))

        async def reply(system: str, messages: list[MessageParam]) -> AsyncIterator[str]:
            result.answered.append((round(loop.time() - began, 2), str(messages[-1]["content"])))
            result.prompts.append((system, messages))
            result.open_streams += 1
            result.most_streams = max(result.most_streams, result.open_streams)
            try:
                await asyncio.sleep(reply_seconds)
                if len(result.answered) - 1 in failures:
                    raise ProblemError(503, "UPSTREAM_UNAVAILABLE", "down", retryable=True)
                first, *more = next(answers, "그래.").split("|")
                yield first
                for chunk in more:
                    await asyncio.sleep(chunk_seconds)
                    yield chunk
                await asyncio.sleep(tail_seconds)
            finally:
                result.open_streams -= 1
                result.closed.append(round(loop.time() - began, 2))

        async def finished(text: str) -> bool:
            result.judged.append(text)
            seconds, verdict = next(left)
            await asyncio.sleep(seconds)
            return verdict

        async def cuts_in(text: str) -> bool | None:
            result.asked.append(text)
            seconds, verdict = next(cut_in_verdicts)
            await asyncio.sleep(seconds)
            return verdict

        async def act(sid: str, commands: Sequence[ActionCommand]) -> list[ActionResult] | None:
            result.acted.append((now(), [c.kind for c in commands]))
            seconds, outcome = next(outcomes)
            await asyncio.sleep(seconds)
            result.settled.append(now())
            return outcome

        async def read_result(sid: str, action_id: int) -> ActionResult | None:
            result.read.append((now(), action_id))
            seconds, found = next(phone_results)
            await asyncio.sleep(seconds)
            return found

        async def look_up(sid: str, question: str, previous: str | None) -> LifeLookup | None:
            result.looked.append((now(), question, previous))
            seconds, found = next(lookups)
            await asyncio.sleep(seconds)
            return found

        def needed(text: str) -> bool:
            result.needed.append(text)
            return needs

        async def find(text: str, limit: float) -> Found | None:
            result.searched.append((now(), text))
            seconds, found = next(web_results)
            await asyncio.sleep(min(seconds, limit))
            return found if seconds <= limit else None

        def summarize(system: str, prompt: str) -> CallSummary:
            result.summarized.append(prompt)
            found = [TaskCandidate(title=t) for t in tasks or []]
            return CallSummary(summary="요약", tasks=found)

        steps = iter([*(controls or []), (end, "end")])

        class Socket:
            async def send_bytes(self, data: bytes) -> None:
                # 재생 버퍼링(#273)으로 한 문장이 여러 조각으로 나뉘어 올 수 있다. 같은 시각에
                # 온 조각은 앱이 소리를 새로 듣기 시작한 게 아니므로 한 번만 남긴다
                now = round(loop.time() - began, 2)
                if not result.heard_at or result.heard_at[-1] != now:
                    result.heard_at.append(now)

            async def send_text(self, data: str) -> None:
                result.sent.append(json.loads(data))
                if result.sent[-1]["type"] == "interrupt":
                    result.interrupted.append(round(loop.time() - began, 2))
                    await asyncio.sleep(interrupt_seconds)

            async def close(self) -> None: ...

            async def receive(self) -> dict[str, Any]:
                at, control = next(steps)
                await until(at)
                message = {"type": control} if isinstance(control, str) else control
                return {"type": "websocket.receive", "text": json.dumps(message)}

        call = Call(
            cast(Any, Socket()),
            context or CallContext(style="gentle"),
            CallTicket(
                sub="u",
                sid="s",
                ctx_hash="0" * 64,
                exp=0,
                jti="j",
                language=language,
                check_in=check_in,
                can_act=can_act and plan is not None,
                can_lookup=can_lookup and look_ups is not None,
                device_capabilities=capabilities,
                wake_up_proposal=proposal,
                can_search=can_search and finds is not None,
            ),
            CallDeps(
                transcribe=transcribe,
                speak=speak,
                reply=reply,
                retrieve=retrieve,
                summarize=summarize,
                finished=None if verdicts is None else finished,
                barge_in=barge_in,
                early=early,
                cuts_in=None if cut_ins is None else cuts_in,
                plan=planner if plan else None,
                act=act if plan else None,
                read_result=read_result if plan else None,
                can_change_on_phone=can_change_rule(with_device(NO_GROUPS)),
                look_up=None if look_ups is None else look_up,
                web=None if finds is None else WebSearch(needed, find),
            ),
            max_seconds,
        )
        result.call = call
        if judge:
            async with turn_end.open_judge(SETTINGS, judge) as real:
                assert real is not None
                object.__setattr__(call.deps, "finished", real.finished)
                await call.run()
        else:
            await call.run()
        result.crisis = call._crisis
        result.leftover_tasks = len(asyncio.all_tasks()) - 1

    with asyncio.Runner(loop_factory=FakeTimeLoop) as runner:
        runner.run(main())
    assert result.leftover_tasks == 0
    return result


SPLIT: dict[Language, tuple[str, str, str]] = {
    "ko": ("우유랑", "계란은 어디 둬?", "우유랑 계란은 어디 둬?"),
    "en": ("Where do I put", "the eggs?", "Where do I put the eggs?"),
    "ja": ("卵は", "どこに置くの？", "卵はどこに置くの？"),
}
LANGUAGES: list[Language] = ["ko", "en", "ja"]


@pytest.mark.parametrize("language", LANGUAGES)
def test_finished_speech_is_answered_right_after_verdict(
    monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    text = SPLIT[language][2]
    r = talk(monkeypatch, [(1, text)], [(0.1, True)], language=language)
    assert (r.judged, r.answered) == ([text], [(1.1, text)])
    # 판단을 기다린 시간도 지연에 들어간다
    assert r.latencies == [100]


def test_unfinished_speech_is_answered_after_silence_of_1500ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """확정 전사가 올 때 침묵이 이미 0.4초 지났으므로 1.1초 뒤에 답한다."""
    r = talk(monkeypatch, [(1, "우유랑")], [(0.3, False)])
    assert r.answered == [(2.1, "우유랑")]
    assert r.latencies == [1100]


@pytest.mark.parametrize("language", LANGUAGES)
def test_resumed_speech_is_joined_and_judged_again(
    monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    first, second, joined = SPLIT[language]
    # 부분 전사가 멈춘 뒤 확정이 원래 기한(2.1초)보다 늦게 온다
    script = [(1.0, first), (1.5, f"…{second[:2]}"), (3.0, second)]
    r = talk(monkeypatch, script, [(0.1, False), (0.1, True)], language=language)
    assert r.judged == [first, joined]
    assert r.answered == [(3.1, joined)]
    assert r.latencies == [100]


def test_late_verdict_does_not_apply_to_new_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """앞말의 '끝남'이 돌아오기 전에 부분 전사나 확정 전사가 오면 그 판단은 버린다."""
    script = [(1.0, "우유랑"), (1.1, "…계"), (2.0, "계란은"), (2.2, "어디 둬?")]
    r = talk(monkeypatch, script, [(0.3, True), (0.3, True), (0.1, True)])
    assert r.judged == ["우유랑", "우유랑 계란은", "우유랑 계란은 어디 둬?"]
    assert r.answered == [(2.3, "우유랑 계란은 어디 둬?")]


def test_held_speech_is_answered_when_no_final_follows_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = talk(monkeypatch, [(1.0, "우유랑"), (1.5, "…계"), (2.0, "…계란")], [(0.1, False)])
    assert r.answered == [(5.0, "우유랑")]


@pytest.mark.parametrize("dropped", ["", "AI 통화라는 것만 짧게 알려줄게."], ids=["empty", "echo"])
def test_dropped_final_after_partial_returns_to_original_deadline(
    monkeypatch: pytest.MonkeyPatch, dropped: str
) -> None:
    r = talk(monkeypatch, [(1.0, "우유랑"), (1.3, "…음"), (1.8, dropped)], [(0.1, False)])
    assert r.answered == [(2.1, "우유랑")]


def test_empty_partial_does_not_stop_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, "우유랑"), (1.5, "… ")], [(0.1, False)])
    assert r.answered == [(2.1, "우유랑")]


def test_silence_is_not_prompted_while_holding(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "음"), *((1.0 + i, f"…말{i}") for i in range(1, 15)), (16.0, "끝")]
    r = talk(monkeypatch, script, [(0.1, False), (0.1, True)], end=17)
    assert r.answered == [(16.1, "음 끝")]
    assert service.SILENCE_PROMPT["ko"] not in r.spoken


@pytest.mark.parametrize(
    ("end", "max_seconds"), [(1.05, 600), (1.5, 600), (60, 1.5)], ids=["judging", "holding", "time"]
)
def test_held_speech_is_summarized_when_call_ends(
    monkeypatch: pytest.MonkeyPatch, end: float, max_seconds: float
) -> None:
    r = talk(monkeypatch, [(1.0, "우유랑")], [(0.1, False)], end=end, max_seconds=max_seconds)
    assert r.answered == []
    assert "사용자: 우유랑" in r.summarized[0]


def test_answered_speech_is_summarized_once(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, "우유 어디 둬?")], [(0.1, True)])
    assert r.summarized[0].count("우유 어디 둬?") == 1


@pytest.mark.parametrize(
    ("language", "first", "second"),
    [
        ("ko", "나 정말 죽고...", "싶어."),
        ("en", "i want...", "to die."),
        ("ja", "もう死に。", "たい"),
    ],
)
def test_crisis_split_by_short_pause_is_noticed(
    monkeypatch: pytest.MonkeyPatch, language: Language, first: str, second: str
) -> None:
    script = [(1.0, first), (1.5, second)]
    assert talk(monkeypatch, script, [(0.1, False), (0.1, True)], language=language).crisis


def test_speech_while_ai_speaks_is_not_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    """AI가 말하는 중의 처리는 그대로다: 맞장구는 버리고 질문은 모아 뒀다가 이어서 답한다."""
    script = [(1.0, "첫 질문이야"), (1.5, "응"), (1.6, "두 번째 질문이야")]
    r = talk(monkeypatch, script, [(0.1, True)], reply_seconds=1.0)
    assert r.judged == ["첫 질문이야"]
    assert r.answered == [(1.1, "첫 질문이야"), (2.1, "두 번째 질문이야")]


def test_stop_word_and_app_interrupt_still_stop_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [(1.0, "첫 질문이야"), (1.5, "잠깐만"), (3.0, "다음 질문이야")]
    r = talk(
        monkeypatch,
        script,
        [(0.1, True), (0.1, True)],
        reply_seconds=1.0,
        controls=[(3.5, "interrupt")],
    )
    assert [m["type"] for m in r.sent].count("interrupt") == 2
    assert [text for _, text in r.answered] == ["첫 질문이야", "다음 질문이야"]


def test_app_interrupt_and_mute_do_not_drop_held_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    controls = [(1.2, "interrupt"), (1.3, "mute")]
    r = talk(monkeypatch, [(1.0, "우유랑")], [(0.1, False)], controls=controls)
    assert r.answered == [(2.1, "우유랑")]


def test_check_in_speaks_first_and_next_speech_is_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, "잘 지내")], [(0.1, True)], check_in=True)
    assert r.answered == [(0.0, service.CHECK_IN_CUE), (1.1, "잘 지내")]


def test_turned_off_answers_every_final_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [(1.0, "우유랑"), (2.0, "…계"), (2.5, "계란은"), (3.0, "")]
    r = talk(monkeypatch, script, None)
    assert r.answered == [(1.0, "우유랑"), (2.5, "계란은")]
    assert r.latencies == [0, 0]


# --- 위급한 말 (#131과 함께) ---


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("살려줘", "ko"),
        ("불났어", "ko"),
        ("가스 냄새가 나는데", "ko"),
        ("남자친구가 자꾸 때려서", "ko"),
        ("그냥 사라지고 싶고", "ko"),
        ("Help me!", "en"),
        ("There's a fire and", "en"),
        ("Someone is following me and", "en"),
        ("助けて", "ja"),
        ("火事で", "ja"),
        ("もう消えたいし", "ja"),
    ],
)
def test_urgent_speech_never_waits_and_says_the_same_as_when_off(
    monkeypatch: pytest.MonkeyPatch, text: str, language: Language
) -> None:
    # 바로 뒤에 부분 전사가 와도 답을 미루지 않는다
    script = [(1.0, text), (1.0, "…음")]
    on = talk(monkeypatch, script, [(0.4, False)], language=language)
    off = talk(monkeypatch, script, None, language=language)
    assert on.answered == off.answered == [(1.0, text)]
    assert on.spoken[1:] == off.spoken[1:]
    assert on.judged == []


@pytest.mark.parametrize(
    ("first", "second", "joined", "number"),
    [
        # 사이에 찍힌 문장부호가 위험 낱말을 가리면 빼고 넘긴다
        ("부엌에 가스...", "냄새가 나.", "부엌에 가스 냄새가 나", "119"),
        ("남편한테 자꾸", "맞아.", "남편한테 자꾸 맞아.", "112"),
    ],
)
def test_danger_split_by_short_pause_gets_emergency_number(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str, joined: str, number: str
) -> None:
    r = talk(monkeypatch, [(1.0, first), (1.6, second)], [(0.1, False)])
    assert r.answered == [(1.6, joined)]
    assert r.spoken[-1] == to_speech(service.EMERGENCY_LINE[number]["ko"])


def test_ordinary_help_request_is_still_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    r = talk(monkeypatch, [(1.0, "Can you help me")], [(0.1, False)], language="en")
    assert r.judged == ["Can you help me"] and r.answered == [(2.1, "Can you help me")]


@pytest.mark.parametrize("failure", ["status", "connect", "slow"])
def test_failed_judge_falls_back_to_1500ms_silence(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    async def respond(request: httpx.Request) -> httpx.Response:
        if failure == "status":
            return httpx.Response(500)
        if failure == "connect":
            raise httpx.ConnectError("down", request=request)
        await asyncio.sleep(1.0)
        return _probability(1.0)

    script = [(1.0, "우유 어디 둬?"), (4.0, "불났어")]
    r = talk(monkeypatch, script, [], judge=httpx.MockTransport(respond))
    assert r.answered == [(2.1, "우유 어디 둬?"), (4.0, "불났어")]
    assert r.latencies == [1100, 0]
    assert r.spoken[-1] == to_speech(service.EMERGENCY_LINE["119"]["ko"])


# --- 판단 요청 ---

KEY = "og-secret-key"
SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("t"),
    call_turn_end=True,
    opengateway_api_key=SecretStr(KEY),
)


def _probability(value: Any) -> httpx.Response:
    return httpx.Response(200, json={"answers": {"finished": {"noul": value}}})


def ask(
    respond: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]],
    *texts: str,
    settings: Settings = SETTINGS,
) -> list[bool]:
    async def run() -> list[bool]:
        transport = httpx.MockTransport(cast(Any, respond))
        async with turn_end.open_judge(settings, transport) as judge:
            assert judge is not None
            verdicts = [await judge.finished(text) for text in texts]
        assert len(asyncio.all_tasks()) == 1
        return verdicts

    with asyncio.Runner(loop_factory=FakeTimeLoop) as runner:
        return runner.run(run())


def test_judge_sends_only_what_was_just_said() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _probability(0.95)

    assert ask(respond, "우유 어디 둬?") == [True]
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://apis.opengateway.ai/v1/decisions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert body["model"] == "sionic-ai/jev-omni"
    assert body["state"] == {"user_so_far": "우유 어디 둬?"}
    assert set(body) == {"model", "state", "questions"}


@pytest.mark.parametrize(("value", "expected"), [(0.9, True), (0.89, False), (1, True), (0, False)])
def test_judge_threshold(value: float, expected: bool) -> None:
    assert ask(lambda _: _probability(value), "응") == [expected]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="secret words"),
        httpx.Response(401),
        httpx.Response(200, text="secret words"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"answers": {}}),
        _probability(None),
        _probability(True),
        _probability("0.99"),
        _probability(1.5),
    ],
)
def test_bad_response_means_unfinished_without_retry(
    response: httpx.Response, caplog: pytest.LogCaptureFixture
) -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response

    caplog.set_level(logging.DEBUG)
    assert ask(respond, "secret words") == [False]
    assert calls == 1
    assert "secret words" not in caplog.text and KEY not in caplog.text


def test_connection_failure_means_unfinished() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    assert ask(respond, "응") == [False]


def test_slow_judge_gives_up_in_400ms_but_lets_request_finish() -> None:
    """늦은 요청을 끊으면 연결도 닫혀 다음 판단까지 늦어진다. 결과만 버리고 요청은 둔다."""
    done: list[float] = []

    async def run() -> None:
        loop = asyncio.get_running_loop()

        async def respond(_: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.6)
            done.append(loop.time())
            return _probability(1.0)

        async with turn_end.open_judge(SETTINGS, httpx.MockTransport(respond)) as judge:
            assert judge is not None
            began = loop.time()
            assert await judge.finished("응") is False
            assert loop.time() - began == pytest.approx(0.4, abs=0.01)
            await asyncio.sleep(0.5)
            assert len(done) == 1
            # 통화가 끝날 때 남은 요청은 취소한다
            assert await judge.finished("응") is False
        assert len(asyncio.all_tasks()) == 1

    with asyncio.Runner(loop_factory=FakeTimeLoop) as runner:
        runner.run(run())
    assert len(done) == 1


def test_log_has_only_time_probability_and_verdict(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    ask(lambda _: _probability(0.953), "secret words")
    messages = [r.getMessage() for r in caplog.records if r.name == turn_end.__name__]
    assert len(messages) == 1 and "0.953" in messages[0] and "ms" in messages[0]
    assert "secret words" not in caplog.text and KEY not in caplog.text


# --- 설정 ---


def _stt_query(monkeypatch: pytest.MonkeyPatch, **update: Any) -> tuple[bool, dict[str, Any]]:
    """이 설정의 통화가 판단을 쓰는지와 실시간 STT 요청 파라미터."""
    queries: list[dict[str, Any]] = []

    def connect(url: str, **_: Any) -> Any:
        queries.append(parse_qs(urlsplit(url).query))
        raise OSError("연결하지 않는다")

    monkeypatch.setattr("app.voice.service.websockets.connect", connect)
    monkeypatch.setattr("app.calls.router.get_embedder", lambda settings: None)

    async def frames() -> AsyncIterator[bytes]:
        yield b""

    async def run() -> bool:
        deps_iter = get_call_deps(SETTINGS.model_copy(update=update))
        deps = await anext(deps_iter)
        with pytest.raises(ProblemError):
            async for _ in deps.transcribe(frames(), "ko"):
                pass
        with pytest.raises(StopAsyncIteration):
            await anext(deps_iter)
        return deps.finished is not None

    return asyncio.run(run()), queries[0]


@pytest.mark.parametrize(
    "update",
    [
        {"call_turn_end": False},
        {"opengateway_api_key": None},
        {"opengateway_api_key": SecretStr("")},
    ],
    ids=["off", "no-key", "empty-key"],
)
@pytest.mark.parametrize("silence", [None, 0.8])
def test_turned_off_keeps_stt_request_as_before(
    monkeypatch: pytest.MonkeyPatch, update: dict[str, Any], silence: float | None
) -> None:
    on, query = _stt_query(monkeypatch, **update, call_stt_silence_secs=silence)
    expected = {
        "model_id": ["scribe_v2_realtime"],
        "language_code": ["ko"],
        "audio_format": ["pcm_16000"],
        "commit_strategy": ["vad"],
        "filter_background_audio": ["true"],
    }
    if silence is not None:
        expected["vad_silence_threshold_secs"] = [str(silence)]
    assert (on, query) == (False, expected)


@pytest.mark.parametrize("silence", [None, 0.8])
def test_turned_on_confirms_speech_after_400ms(
    monkeypatch: pytest.MonkeyPatch, silence: float | None
) -> None:
    on, query = _stt_query(monkeypatch, call_stt_silence_secs=silence)
    assert on and query["vad_silence_threshold_secs"] == ["0.4"]


def test_turn_end_is_off_by_default_and_threshold_is_a_probability() -> None:
    settings = Settings(_env_file=None, service_token=SecretStr("t"))
    assert (settings.call_turn_end, settings.call_turn_end_threshold) == (False, 0.9)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, service_token=SecretStr("t"), call_turn_end_threshold=1.1)
