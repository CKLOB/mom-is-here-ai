"""첫 소리를 기다리는 침묵의 상한. 시각은 가짜 이벤트 루프 시계로 재고 실제로 기다리지 않는다."""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.calls import service
from app.calls.schemas import CallContext
from app.calls.service import SAFETY_LINES, Call, CallDeps, run_call
from app.calls.ticket import CallTicket
from app.errors import ProblemError
from app.language import Language
from app.voice.service import Heard
from tests.calls.test_turn_end import FakeTimeLoop

SAFETY_LINE = next(iter(SAFETY_LINES))
HANG = 3600.0


class Provider:
    """시도마다 차례로 정한 시간 뒤에 소리나 오류를 낸다. 다 쓰면 마지막 것을 되풀이한다."""

    def __init__(self, *script: float | tuple[float, str], stall: bool = False) -> None:
        self.script = script
        self.stall = stall
        self.tried: list[tuple[float, str, str | None]] = []
        self.open = 0

    async def speak(
        self, text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        step = self.script[min(len(self.tried), len(self.script) - 1)]
        self.tried.append((asyncio.get_running_loop().time(), text, voice_id))
        self.open += 1
        try:
            wait, code = step if isinstance(step, tuple) else (step, "")
            await asyncio.sleep(wait)
            if code:
                raise ProblemError(404 if code == "VOICE_NOT_FOUND" else 503, code, "x")
            yield b"\x00\x00"
            if self.stall:  # 소리가 온 뒤에는 HTTP 읽기 제한이 끊는다
                await asyncio.sleep(30)
                raise ProblemError(504, "UPSTREAM_TIMEOUT", "x", retryable=True)
        finally:
            self.open -= 1


class Socket:
    """leave초에 앱이 message를 보낸다."""

    headers: dict[str, str] = {}

    def __init__(self, leave: float = HANG, message: dict[str, Any] | None = None) -> None:
        self.leave = leave
        self.message = message or {"type": "websocket.disconnect", "code": 1001}

    async def receive(self) -> dict[str, Any]:
        await asyncio.sleep(self.leave)
        return self.message

    async def send_bytes(self, data: bytes) -> None: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = 1000) -> None: ...


def make(provider: Provider, *, picked: bool = False) -> tuple[CallTicket, CallDeps]:
    async def reply(system: str, messages: Any) -> AsyncIterator[str]:
        yield "얼른 밖으로 나가야 해. "

    async def transcribe(audio: AsyncIterator[bytes], language: Language) -> AsyncIterator[Heard]:
        yield Heard(final=True, text="집에 불이 났어")
        await asyncio.sleep(HANG)

    deps = CallDeps(
        transcribe=transcribe,
        speak=provider.speak,
        reply=reply,
        retrieve=lambda query, family_id: [],
        summarize=lambda system, prompt: None,
        persona_voices={"dad": "persona"},
        persona_voice_fallbacks={"dad": "fallback"},
    )
    ticket = CallTicket(
        sub="u",
        sid="s",
        ctx_hash="0" * 64,
        exp=0,
        jti="j",
        language="ko",
        persona="dad",
        voice_id="picked" if picked else None,
        voice_source="default" if picked else None,
    )
    return ticket, deps


def timed(monkeypatch: pytest.MonkeyPatch, work: Coroutine[Any, Any, None]) -> tuple[float, str]:
    """걸린 가짜 시간과 오류 코드. 남은 태스크가 있으면 실패한다."""

    async def inline(func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    async def main() -> tuple[float, str]:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(service, "time", SimpleNamespace(perf_counter=loop.time))
        monkeypatch.setattr(asyncio, "to_thread", inline)
        began, code = loop.time(), ""
        try:
            await work
        except ProblemError as e:
            code = e.code
        took = loop.time() - began
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return took, code

    with asyncio.Runner(loop_factory=FakeTimeLoop) as runner:
        return runner.run(main())


def speak(call: Call, text: str, heard: list[bytes] | None = None) -> Coroutine[Any, Any, None]:
    async def run() -> None:
        async for pcm in call._speak_safely(text, safety=text in SAFETY_LINES):
            if heard is not None:
                heard.append(pcm)

    return run()


def make_call(provider: Provider, *, picked: bool = False) -> Call:
    ticket, deps = make(provider, picked=picked)
    return Call(cast(Any, Socket()), CallContext(style="gentle"), ticket, deps, 600)


@pytest.mark.parametrize(("text", "limit", "tries"), [("안녕.", 12, 3), (SAFETY_LINE, 20, 4)])
def test_silent_provider_fails_within_the_sentence_limit(
    monkeypatch: pytest.MonkeyPatch, text: str, limit: float, tries: int
) -> None:
    provider = Provider(HANG)
    took, code = timed(monkeypatch, speak(make_call(provider), text))
    assert took == pytest.approx(limit)
    assert code == "UPSTREAM_TIMEOUT"
    began = provider.tried[0][0]
    # 시도마다 5초에 끊고 0.3초 쉰다
    assert [at - began for at, *_ in provider.tried] == pytest.approx(
        [5.3 * i for i in range(tries)]
    )
    assert provider.open == 0


@pytest.mark.parametrize(("first", "took", "tries"), [(4.9, 4.9, 1), (5.1, 5.4, 2)])
def test_late_first_audio_counts_as_a_failed_try(
    monkeypatch: pytest.MonkeyPatch, first: float, took: float, tries: int
) -> None:
    provider, heard = Provider(first, 0.1), list[bytes]()
    spent, code = timed(monkeypatch, speak(make_call(provider), "안녕.", heard))
    assert spent == pytest.approx(took)
    assert not code
    assert (len(provider.tried), heard) == (tries, [b"\x00\x00"])


def test_missing_voices_share_the_sentence_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """대체 음성으로 바꿔도 시간을 새로 주지 않는다."""
    provider = Provider((4.0, "VOICE_NOT_FOUND"), (4.0, "VOICE_NOT_FOUND"), HANG)
    took, code = timed(monkeypatch, speak(make_call(provider, picked=True), "안녕."))
    assert took == pytest.approx(12)
    assert code == "UPSTREAM_TIMEOUT"
    assert [voice for *_, voice in provider.tried] == ["picked", "persona", "fallback"]


def test_stall_after_audio_keeps_the_provider_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, heard = Provider(1.0, stall=True), list[bytes]()
    took, code = timed(monkeypatch, speak(make_call(provider), "안녕.", heard))
    assert took == pytest.approx(31)
    assert code == "UPSTREAM_TIMEOUT"
    assert (len(provider.tried), heard) == (1, [b"\x00\x00"])


def test_danger_answer_fails_within_thirty_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """답이 실패하면 안전 문장을 이어서 시도하고, 둘을 합쳐 30초를 넘지 않는다."""
    provider = Provider(HANG)
    call = make_call(provider)
    took, code = timed(monkeypatch, call._turn("집에 불이 났어", 0.0))
    assert took == pytest.approx(30)
    assert code == "UPSTREAM_TIMEOUT"
    texts = [text for _, text, _ in provider.tried]
    assert texts[0] == "얼른 밖으로 나가야 해."
    assert "일일구" in texts[-1]


@pytest.mark.parametrize("message", [None, {"type": "websocket.receive", "text": '{"type":"end"}'}])
# 첫 시도를 기다릴 때, 다시 시도하기 전에 쉴 때, 안전 문장을 기다릴 때
@pytest.mark.parametrize("leave", [2.0, 5.1, 14.0])
def test_hanging_up_ends_the_wait_at_once(
    monkeypatch: pytest.MonkeyPatch, leave: float, message: dict[str, Any] | None
) -> None:
    provider = Provider(0.0, HANG)  # 시작 안내만 들린다
    ticket, deps = make(provider)
    socket = cast(Any, Socket(leave, message))
    took, _ = timed(monkeypatch, run_call(socket, CallContext(style="gentle"), ticket, deps, 600))
    assert took == pytest.approx(leave)
    assert len(provider.tried) > 1
    assert provider.open == 0
