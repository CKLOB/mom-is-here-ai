"""CALL_TTS_MODEL이 v3·v4일 때 _turn()이 Text to Dialogue로 이어 합성하는지, 연결이
실패하면 들려준 부분을 되풀이하지 않고 Flash로 이어가는지 본다 (#273)."""

import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

from app.calls.service import SAFETY_LINES, Call
from app.calls.speech_text import to_speech
from app.voice.dialogue import DialogueError, DialogueSession
from tests.calls.test_service import make_call

# make_call 기본 language="ko" 호출이라, 한국어 가드·숫자 변환을 그대로 통과하는 한국어
# 고정 문장을 고른다. 다른 언어 문장을 쓰면 통화 언어와 안 맞아 숫자 읽기 등에서 틀어진다
SAFETY_LINE = next(s for s in SAFETY_LINES if re.search(r"[가-힣]", s))


class FakeDialogue:
    """DialogueSession 흉내. script의 각 항목은 한 번의 drain()이 낼 조각 목록이거나,
    (그 전까지 낼 조각, 그 뒤 던질 예외) 튜플이다."""

    def __init__(self, script: list[list[bytes] | tuple[list[bytes], Exception]]) -> None:
        self.said: list[tuple[str, bool, Any, bool]] = []
        self.abandoned = False
        self._script = list(script)

    async def say(
        self, text: str, *, new_turn: bool, voice_settings: Any, flush: bool
    ) -> None:
        self.said.append((text, new_turn, voice_settings, flush))

    async def drain(self) -> AsyncIterator[bytes]:
        item = self._script.pop(0)
        if isinstance(item, tuple):
            chunks, exc = item
            for c in chunks:
                yield c
            raise exc
        for c in item:
            yield c

    async def abandon(self) -> None:
        self.abandoned = True


def with_dialogue(call: Call, fake: FakeDialogue) -> list[str | None]:
    """call.deps에 open_dialogue를 달아 주고, 연 voice_id 목록을 돌려준다."""
    opened: list[str | None] = []

    async def open_dialogue(voice_id: str | None) -> DialogueSession:
        opened.append(voice_id)
        return fake  # type: ignore[return-value]

    call.deps = replace(call.deps, open_dialogue=open_dialogue)
    return opened


def test_turn_uses_dialogue_instead_of_flash_for_ordinary_sentences() -> None:
    call, flash_read = make_call(["짧은 대답이야."])
    fake = FakeDialogue([[b"\x00\x00"]])
    opened = with_dialogue(call, fake)

    asyncio.run(call._turn("질문", 0.0))

    assert flash_read == []  # Flash는 한 번도 안 불렀다
    assert [text for text, *_ in fake.said] == ["짧은 대답이야."]
    assert opened == [call.voice_id]


def test_safety_line_always_uses_flash_even_with_dialogue_available() -> None:
    """say_all()이 LLM 스트림을 문장 단위로 쪼개는 것과 달리, 안전 문장(SAFETY_LINES)은
    emergency_line()이 통째로 say()에 바로 건넨다(service.py의 "if line := emergency_line
    (...): await say(line)"). 그래서 여기서도 _utter를 바로 불러 그 경로를 그대로 본다."""
    call, _ = make_call(["(안 쓴다)"])
    fake = FakeDialogue([])
    flash_read: list[str] = []

    async def speak(text: str, *_: Any) -> AsyncIterator[bytes]:
        flash_read.append(text)
        yield b"\x00\x00"

    call.deps = replace(call.deps, speak=speak)
    with_dialogue(call, fake)

    async def consume() -> None:
        async for _ in call._utter(SAFETY_LINE):
            pass

    asyncio.run(consume())

    assert fake.said == []  # 안전 문장은 Dialogue로 보내지 않았다
    assert flash_read == [to_speech(SAFETY_LINE)]  # 말하기 직전 숫자를 한국어로 읽는다


# 첫 문장만으로 _TTS_FIRST_BATCH_MIN_LETTERS(6자)를 넘겨 혼자 첫 묶음이 되고, 둘째 문장은
# 스트림이 끝날 때 force 플러시로 나뉜다(batched() 참고)
TWO_BATCHES: list[str | float] = ["찬물에 먼저 담가 둬. ", "소금을 조금 넣어."]
BATCH_1, BATCH_2 = "찬물에 먼저 담가 둬.", "소금을 조금 넣어."


def test_new_turn_flag_is_true_only_for_first_batch_of_the_turn() -> None:
    call, _ = make_call(TWO_BATCHES)
    fake = FakeDialogue([[b"\x00\x00"], [b"\x00\x00"]])
    with_dialogue(call, fake)

    asyncio.run(call._turn("질문", 0.0))

    assert [text for text, *_ in fake.said] == [BATCH_1, BATCH_2]
    new_turn_flags = [flag for _, flag, _, _ in fake.said]
    assert new_turn_flags == [True, False]


def test_failure_before_any_audio_falls_back_to_flash_for_rest_of_turn() -> None:
    call, flash_read = make_call(TWO_BATCHES)
    fake = FakeDialogue([([], DialogueError("연결 실패")), [b"\x00\x00"]])
    with_dialogue(call, fake)

    asyncio.run(call._turn("질문", 0.0))

    # 첫 묶음은 소리를 하나도 못 받고 실패해 Flash로 넘어갔고, 되풀이하지 않았다
    assert flash_read == [BATCH_1, BATCH_2]
    assert fake.abandoned is True


def test_failure_after_partial_audio_does_not_repeat_what_was_already_played() -> None:
    call, flash_read = make_call(TWO_BATCHES)
    fake = FakeDialogue([([b"\x00\x00"], DialogueError("중간에 끊김")), [b"\x00\x00"]])
    with_dialogue(call, fake)

    asyncio.run(call._turn("질문", 0.0))

    # 첫 묶음은 일부 소리를 이미 들려줘서 다시 부르지 않았다(Flash에 없다) - 두 번째 묶음부터
    # Flash로 이어간다
    assert flash_read == [BATCH_2]


def test_next_turn_retries_dialogue_after_a_previous_failure() -> None:
    call, flash_read = make_call(["첫 턴이야."], ["두 번째 턴이야."])
    fake = FakeDialogue([([], DialogueError("연결 실패")), [b"\x00\x00"]])
    with_dialogue(call, fake)

    asyncio.run(call._turn("질문1", 0.0))
    assert flash_read == ["첫 턴이야."]

    flash_read.clear()
    asyncio.run(call._turn("질문2", 0.0))
    # 새 턴이라 Dialogue를 다시 시도해 성공했다 - Flash로 넘어가지 않았다
    assert flash_read == []
