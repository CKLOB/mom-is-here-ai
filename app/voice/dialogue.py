"""ElevenLabs Text to Dialogue WebSocket(eleven_v4_turbo류) 클라이언트 (#273).

통화 답변은 문장 묶음(배치) 여러 개로 나눠 차례로 합성한다. Flash 모델은 배치마다 새
HTTP 요청을 열어 억양이 매번 새로 시작한다. 이 모듈은 답변 하나를 연결 하나로 이어 써서
모델이 앞뒤 맥락을 유지한 채 합성하게 한다.

https://elevenlabs.io/docs/api-reference/text-to-dialogue/stream-input 프로토콜:
- 첫 메시지로 목소리·키를 등록한다.
- `inputs`로 텍스트를 보낸다. 서버가 약 40자·8단어를 모아야 소리를 낸다.
- `{"flush": true}`를 보내면 모인 만큼 바로 합성해 `is_final_audio_for_turn`으로 끝을 알린다.
  그 뒤에도 연결은 열려 있어 이어서 보낼 수 있다(맥락이 끊기지 않는다 - 운영 키로 직접 확인:
  flush 뒤 같은 연결에 보낸 다음 문장도 그대로 합성된다).
- `{"close_socket": true}`를 보내면 남은 소리를 다 낸 뒤 `is_final`로 연결을 닫는다.
- 다중 컨텍스트(context_id로 여러 대화를 한 연결에 묶는 것)는 지원하지 않는다 - 턴 하나에
  연결 하나만 쓰고, 끼어들면 그 연결은 버리고 새로 연다.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress

import websockets

from app.config import Settings
from app.voice.service import CALL_SAMPLE_RATE

_URL = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
# 첫 연결과 각 recv 사이의 상한. 이보다 느리면 Flash로 넘어간다
CONNECT_TIMEOUT_SECONDS = 10.0
RECV_TIMEOUT_SECONDS = 15.0


class DialogueError(Exception):
    """연결·프로토콜이 실패해 이 턴은 Flash로 이어가야 한다는 신호."""


def dialogue_model(settings: Settings) -> bool:
    """CALL_TTS_MODEL이 Text to Dialogue WS로 불러야 하는 v3·v4 계열인지."""
    return settings.call_tts_model.startswith(("eleven_v3", "eleven_v4"))


class DialogueSession:
    """답변 한 턴 동안 이어 쓰는 연결 하나. 끼어들면 [abandon]으로 버리고 새로 연다."""

    def __init__(self, ws: websockets.ClientConnection, voice_id: str) -> None:
        self._ws = ws
        self._voice_id = voice_id

    @staticmethod
    async def open(settings: Settings, voice_id: str | None) -> "DialogueSession":
        """voice_id가 없으면(복제 음색이 아닌 기본 음성) settings.tts_voice_id를 쓴다 - speak()와
        같은 기본값이다."""
        resolved = voice_id or settings.tts_voice_id
        key = settings.elevenlabs_api_key
        uri = f"{_URL}?model_id={settings.call_tts_model}&output_format=pcm_{CALL_SAMPLE_RATE}"
        try:
            ws = await websockets.connect(uri, open_timeout=CONNECT_TIMEOUT_SECONDS)
            await ws.send(
                json.dumps(
                    {"voices": [resolved], "xi_api_key": key.get_secret_value() if key else None}
                )
            )
        except (OSError, TimeoutError, websockets.WebSocketException) as e:
            raise DialogueError("연결·초기화 실패") from e
        return DialogueSession(ws, resolved)

    async def say(
        self, text: str, *, new_turn: bool, voice_settings: Mapping[str, float] | None, flush: bool
    ) -> None:
        """텍스트를 보낸다. flush면 모인 만큼 바로 합성하게 한다."""
        item: dict[str, object] = {"text": text, "voice_id": self._voice_id, "new_turn": new_turn}
        if voice_settings:
            item["voice_settings"] = dict(voice_settings)
        try:
            await self._ws.send(json.dumps({"inputs": [item]}))
            if flush:
                await self._ws.send(json.dumps({"flush": True}))
        except (OSError, websockets.WebSocketException) as e:
            raise DialogueError("문장 전송 실패") from e

    async def drain(self) -> AsyncIterator[bytes]:
        """flush 뒤 is_final_audio_for_turn이 올 때까지 온 소리를 낸다. 연결은 그대로 열어 둔다.

        배치마다 flush를 보내고 끝까지 받으므로, 답이 자연스럽게 끝날 때도 연결에 남은 소리가
        없다 - 끝낼 때·끼어들 때 모두 [abandon]만으로 충분하고, close_socket과 is_final을
        기다리는 별도 마무리 단계가 필요 없다. 그 단계가 있으면 끼어들기로 취소되는 도중에
        또 await가 걸려 바로 닫히지 않을 위험이 있다.
        """
        while True:
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=RECV_TIMEOUT_SECONDS)
            except (OSError, TimeoutError, websockets.WebSocketException) as e:
                raise DialogueError("소리 받기 실패") from e
            msg = json.loads(raw)
            if msg.get("error"):
                raise DialogueError(f"제공자 오류: {msg['error']}")
            if audio := msg.get("audio"):
                yield base64.b64decode(audio)
            if msg.get("is_final_audio_for_turn") or msg.get("is_final"):
                return

    async def abandon(self) -> None:
        """답이 끝나거나 끼어들었을 때 응답을 기다리지 않고 바로 닫는다. 이미 닫혀 있어도
        조용히 넘어간다."""
        with suppress(OSError, websockets.WebSocketException):
            await self._ws.close()
