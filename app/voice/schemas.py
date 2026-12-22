from pydantic import Field

from app.language import LanguageModel
from app.schemas import CamelModel


class TranscriptionResponse(CamelModel):
    text: str = Field(description="음성에서 받아 적은 텍스트. /v1/chat의 message로 넘긴다")


class VoiceCloneResponse(CamelModel):
    voice_id: str = Field(
        description="등록된 음색 ID. server가 저장하고 /v1/voice/speech의 voiceId로 넘긴다"
    )


class SpeechRequest(LanguageModel):
    # eleven_v3 한 요청 글자 수 한도
    text: str = Field(min_length=1, max_length=5000, description="음성으로 읽을 답변 텍스트")
    voice_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9]{1,64}$",
        description="ElevenLabs 음성 ID. 없으면 기본 합성 음성을 씁니다",
    )
