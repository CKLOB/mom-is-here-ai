import asyncio
import json
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.voice.dialogue import DialogueError, DialogueSession, dialogue_model

SETTINGS = Settings(service_token=SecretStr("t"), elevenlabs_api_key=SecretStr("xi"))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("eleven_v4_turbo", True),
        ("eleven_v4", True),
        ("eleven_v3", True),
        ("eleven_flash_v2_5", False),
        ("eleven_multilingual_v2", False),
    ],
)
def test_dialogue_model_detects_v3_v4_only(model: str, expected: bool) -> None:
    settings = SETTINGS.model_copy(update={"call_tts_model": model})
    assert dialogue_model(settings) == expected


class FakeConnection:
    """websockets.connect()가 돌려주는 연결 흉내. send는 보낸 걸 쌓고, recv는 미리 정한
    메시지를 순서대로 낸다."""

    def __init__(
        self, recv_script: Sequence[dict[str, Any]], *, fail_on_send: bool = False
    ) -> None:
        self.sent: list[dict[str, Any]] = []
        self.recv_queue = list(recv_script)
        self.closed = False
        self._fail_on_send = fail_on_send

    async def send(self, data: str) -> None:
        if self._fail_on_send:
            raise OSError("보낼 수 없다")
        self.sent.append(json.loads(data))

    async def recv(self) -> str:
        if not self.recv_queue:
            raise OSError("더 올 메시지가 없다")
        return json.dumps(self.recv_queue.pop(0))

    async def close(self) -> None:
        self.closed = True


def _patch_connect(
    monkeypatch: pytest.MonkeyPatch, connection: FakeConnection | Exception
) -> None:
    async def connect(uri: str, **_: Any) -> FakeConnection:
        if isinstance(connection, Exception):
            raise connection
        return connection

    monkeypatch.setattr("app.voice.dialogue.websockets.connect", connect)


def _open(monkeypatch: pytest.MonkeyPatch, conn: FakeConnection) -> DialogueSession:
    _patch_connect(monkeypatch, conn)
    return asyncio.run(DialogueSession.open(SETTINGS, "voice-1"))


def test_open_registers_voice_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection([])
    _open(monkeypatch, conn)
    assert conn.sent == [{"voices": ["voice-1"], "xi_api_key": "xi"}]


def test_open_falls_back_to_default_voice_when_none_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection([])
    _patch_connect(monkeypatch, conn)
    asyncio.run(DialogueSession.open(SETTINGS, None))
    assert conn.sent == [{"voices": [SETTINGS.tts_voice_id], "xi_api_key": "xi"}]


def test_open_raises_dialogue_error_on_connection_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_connect(monkeypatch, OSError("연결 실패"))
    with pytest.raises(DialogueError):
        asyncio.run(DialogueSession.open(SETTINGS, "voice-1"))


def test_say_sends_input_with_new_turn_and_voice_settings_then_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection([])
    session = _open(monkeypatch, conn)
    conn.sent.clear()
    asyncio.run(session.say("안녕", new_turn=True, voice_settings={"stability": 0.5}, flush=True))
    assert conn.sent == [
        {
            "inputs": [
                {
                    "text": "안녕",
                    "voice_id": "voice-1",
                    "new_turn": True,
                    "voice_settings": {"stability": 0.5},
                }
            ]
        },
        {"flush": True},
    ]


def test_say_omits_flush_message_when_not_flushing(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection([])
    session = _open(monkeypatch, conn)
    conn.sent.clear()
    asyncio.run(session.say("안녕", new_turn=False, voice_settings=None, flush=False))
    assert conn.sent == [{"inputs": [{"text": "안녕", "voice_id": "voice-1", "new_turn": False}]}]


def test_say_raises_dialogue_error_when_send_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection([])
    session = _open(monkeypatch, conn)
    conn._fail_on_send = True  # open()의 등록 메시지는 보냈으니 이제부터 실패하게 한다
    with pytest.raises(DialogueError):
        asyncio.run(session.say("안녕", new_turn=True, voice_settings=None, flush=True))


def _drain(session: DialogueSession) -> list[bytes]:
    async def run() -> list[bytes]:
        return [pcm async for pcm in session.drain()]

    return asyncio.run(run())


def test_drain_stops_exactly_at_is_final_audio_for_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection(
        [
            {"audio": "AAA="},
            {"audio": "AAE="},
            {"is_final_audio_for_turn": True},
            {"audio": "AAI="},  # drain 뒤에도 남아 있다 - 다음 배치의 소리다
        ]
    )
    session = _open(monkeypatch, conn)
    chunks = _drain(session)
    assert len(chunks) == 2
    assert conn.recv_queue == [{"audio": "AAI="}]


def test_drain_raises_dialogue_error_on_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection([{"error": "모델 오류"}])
    session = _open(monkeypatch, conn)
    with pytest.raises(DialogueError):
        _drain(session)


def test_drain_raises_dialogue_error_when_connection_closes_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConnection([{"audio": "AAA="}])  # is_final_audio_for_turn 없이 끝난다
    session = _open(monkeypatch, conn)
    with pytest.raises(DialogueError):
        _drain(session)


def test_abandon_closes_quietly_even_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConnection([])
    session = _open(monkeypatch, conn)
    asyncio.run(session.abandon())
    assert conn.closed

    async def failing_close() -> None:
        raise OSError("이미 닫혔다")

    conn.close = failing_close  # type: ignore[method-assign]
    asyncio.run(session.abandon())  # 예외를 올리지 않는다
