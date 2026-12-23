"""안전 안내를 끝까지 들려주지 못하고 통화를 닫으면 같은 안내를 글로 보낸다 (#214)."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from typing import Any, cast

import pytest

from app.calls.schemas import CallContext
from app.calls.service import DANGER_RETRY, EMERGENCY_LINE, run_call
from app.errors import ProblemError
from app.language import Language
from app.voice.service import Heard
from tests.calls.test_tts_limits import HANG, Provider, Socket, make, timed

SECOND = b"\x00\x00" * 16000
FIRE: dict[Language, str] = {
    "ko": "집에 불이 났어",
    "en": "My house is on fire",
    "ja": "家が火事だ",
}
ADVICE = "얼른 밖으로 나가야 해."
TTS_DOWN = "음성 합성 실패"
STT_DOWN = "음성 인식 연결이 끊겼습니다."


class Recorder(Socket):
    def __init__(self) -> None:
        super().__init__()
        self.sent: list[dict[str, Any]] = []
        self.code = 0

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def close(self, code: int = 1000) -> None:
        self.code = code


def closing(
    monkeypatch: pytest.MonkeyPatch,
    *said: tuple[float, str],
    fails: Callable[[str], bool] = lambda text: False,
    partly: bool = False,
    reply: Sequence[str | Exception] = (ADVICE,),
    language: Language = "ko",
    stt_ends: float = HANG,
) -> tuple[str, list[str]]:
    """said(쉰 뒤에 한 말)를 듣고 오류로 닫힌 통화의 (error의 detail, summary들).

    시작 안내 뒤로 fails인 문장은 소리가 나지 않고, partly면 앞 1초만 나온다. 나머지는 3초다.
    """
    greeted = False

    async def speak(
        text: str, voice_id: str | None, language: Language, voice_settings: Any = None
    ) -> AsyncIterator[bytes]:
        nonlocal greeted
        failing, greeted = greeted and fails(text), True
        if not failing or partly:
            yield SECOND
        if failing:
            raise ProblemError(503, "UPSTREAM_UNAVAILABLE", TTS_DOWN, retryable=True)
        yield SECOND * 2

    async def transcribe(audio: AsyncIterator[bytes], language: Language) -> AsyncIterator[Heard]:
        for wait, text in said:
            await asyncio.sleep(wait)
            yield Heard(final=True, text=text)
        if stt_ends:
            await asyncio.sleep(stt_ends)

    async def answer(system: str, messages: Any) -> AsyncIterator[str]:
        for part in reply:
            if isinstance(part, Exception):
                raise part
            yield f"{part} "

    ticket, deps = make(Provider(0.0))
    deps = replace(deps, speak=speak, transcribe=transcribe, reply=answer)
    ticket = ticket.model_copy(update={"language": language})
    socket = Recorder()
    timed(monkeypatch, run_call(cast(Any, socket), CallContext(style="gentle"), ticket, deps, 600))
    assert socket.code > 4000
    assert socket.sent[-1]["type"] == "error"
    assert said[-1][1] not in json.dumps(socket.sent, ensure_ascii=False)
    summaries = [m["summary"] for m in socket.sent if m["type"] == "summary"]
    return socket.sent[-1]["problem"]["detail"], summaries


LLM_DOWN = ProblemError(503, "UPSTREAM_QUOTA_EXHAUSTED", "답변 생성 실패")


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
@pytest.mark.parametrize("reply", [(ADVICE,), (LLM_DOWN,)])
def test_unspoken_safety_line_is_written(
    monkeypatch: pytest.MonkeyPatch, language: Language, reply: Sequence[str | ProblemError]
) -> None:
    """음성이 안 나오면, 답변 생성까지 실패했어도 통화 언어의 안전 안내를 글로 보낸다."""
    detail, summaries = closing(
        monkeypatch, (10, FIRE[language]), fails=lambda _: True, reply=reply, language=language
    )
    assert detail == DANGER_RETRY[language]
    assert summaries == [detail]


def test_safety_line_cut_off_midway_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    detail, summaries = closing(
        monkeypatch, (10, FIRE["ko"]), fails=lambda text: "일일구" in text, partly=True
    )
    assert detail == EMERGENCY_LINE["119"]["ko"]
    assert summaries == [detail]


def test_line_is_written_when_the_sentence_before_it_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """남아 있던 답을 먼저 읽다 실패해 안전 문장을 시도조차 못 해도 글로 보낸다."""
    detail, _ = closing(
        monkeypatch,
        (10, "불이 나면 어떻게 해?"),
        fails=lambda _: True,
        reply=("응.", LLM_DOWN),
    )
    assert detail == DANGER_RETRY["ko"]


# 답 3초와 안전 문장 3초를 이어 재생한다
@pytest.mark.parametrize("stt_ends", [0.0, 1.0, 5.0])
def test_other_failure_before_playback_ends_is_written(
    monkeypatch: pytest.MonkeyPatch, stt_ends: float
) -> None:
    """앱은 통화가 닫히면 남은 소리를 버린다. 보냈어도 재생이 끝나지 않았으면 들은 것이 아니다."""
    detail, summaries = closing(monkeypatch, (10, FIRE["ko"]), stt_ends=stt_ends)
    assert detail == EMERGENCY_LINE["119"]["ko"]
    assert summaries == [detail]


def test_danger_still_waiting_for_an_answer_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """안전 문장을 읽는 동안 모아 둔 말에 필요한 번호도 함께 적는다."""
    detail, _ = closing(monkeypatch, (10, FIRE["ko"]), (4, "나 죽고 싶어"), stt_ends=1)
    assert detail == DANGER_RETRY["ko"]


def test_self_harm_line_is_written_as_spoken(monkeypatch: pytest.MonkeyPatch) -> None:
    detail, _ = closing(
        monkeypatch, (10, "나 죽고 싶어"), fails=lambda text: "일공구" in text, partly=True
    )
    assert detail == EMERGENCY_LINE["109"]["ko"]


def test_unexpected_error_is_written_too(monkeypatch: pytest.MonkeyPatch) -> None:
    detail, _ = closing(monkeypatch, (10, FIRE["ko"]), reply=(RuntimeError("x"),))
    assert detail == EMERGENCY_LINE["119"]["ko"]


def test_heard_safety_line_leaves_the_error_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    for reply, stt_ends, detail in (
        ((LLM_DOWN,), HANG, "답변 생성 실패"),
        ((ADVICE,), 7.0, STT_DOWN),
        (("바로 119에 신고해.",), 4.0, STT_DOWN),
    ):
        got = closing(monkeypatch, (10, FIRE["ko"]), reply=reply, stt_ends=stt_ends)
        assert got == (detail, [])
    # 안내를 다 들은 뒤의 평범한 말에 답하다 닫힌다
    got = closing(monkeypatch, (10, FIRE["ko"]), (8, "고마워"), stt_ends=1)
    assert got == (STT_DOWN, [])


def test_ordinary_failure_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    said = (10, "저녁 뭐 먹지")
    assert closing(monkeypatch, said, fails=lambda _: True) == (TTS_DOWN, [])
    assert closing(monkeypatch, said, stt_ends=1) == (STT_DOWN, [])
