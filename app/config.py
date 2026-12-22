from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_token: SecretStr
    # 무중단 교체용 직전 토큰 (ADR 0002 §2)
    service_token_previous: SecretStr | None = None
    # 비우면 SDK가 ANTHROPIC_API_KEY 환경변수를 읽는다
    anthropic_api_key: SecretStr | None = None
    llm_provider: Literal["anthropic", "ai_hub"] = "anthropic"
    embedding_provider: Literal["voyage", "ai_hub"] = "voyage"
    ai_hub_api_key: SecretStr | None = None
    ai_hub_base_url: str = "https://jeb.https.gsmsv.site/v1"
    embedding_dimensions: int = 768
    # 문구 생성·분류 같은 대량 경량 작업 모델 (ADR 0001)
    light_model: str = "claude-haiku-5-5"
    main_model: str = "claude-sonnet-5-5"

    database_url: SecretStr = SecretStr("postgresql://postgres:postgres@localhost:5432/postgres")
    # None이면 voyageai가 VOYAGE_API_KEY 환경변수를 읽는다
    voyage_api_key: SecretStr | None = None
    # ponytail: 기본 후보일 뿐이다. 최종 모델은 한국어 평가셋(#13)으로 고정한다 (ADR 0001)
    embedding_model: str = "voyage-4"
    # 공통 지식 검색 최소 유사도 기준. 미만 청크는 프롬프트 참고자료와 출처에서 제외한다
    knowledge_min_score: float = 0.7

    # 음성 STT·TTS 제공자 (ADR 0003 §3)
    elevenlabs_api_key: SecretStr | None = None
    stt_model: str = "scribe_v2"
    # ponytail: 잠정 기본값이다. TTS 모델과 음성은 청취 테스트로 고른다 (ADR 0003 §3·§6)
    tts_model: str = "eleven_v3"
    tts_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    # 실시간 통화(AI-06)는 지연 우선 모델을 쓴다 (ADR 0003 §3)
    realtime_stt_model: str = "scribe_v2_realtime"
    call_tts_model: str = "eleven_flash_v2_5"

    # 통화 페르소나별 기본 음성. 비면 tts_voice_id를 쓴다.
    # 복제 음색(티켓 voiceId)과 달리 합성 음성 안내를 하지 않는다
    call_mom_voice_id: str | None = None
    call_dad_voice_id: str | None = None
    # 통화 티켓 HS256 서명 키. 서비스 토큰과 분리한다 (ADR 0002 §2). 없으면 통화를 모두 거부한다
    call_ticket_secret: SecretStr | None = None
    # 연결 하나의 최대 통화 시간(초). 닿으면 마무리 문장·요약 뒤 닫는다. 제공자 비용 상한이다
    call_max_seconds: float = 30 * 60

    # 실시간 STT 배경음 필터 (ElevenLabs scribe_v2_realtime). include_timestamps와 같이 켤 수 없다
    realtime_stt_filter_background_audio: bool = True
    # 말이 끝났다고 보는 침묵(초). 허용 범위 0.192~3.0
    realtime_stt_vad_silence_threshold_secs: float = 0.8
    # 이보다 짧은 발화는 소음으로 보고 무시한다(ms)
    realtime_stt_min_speech_duration_ms: int = 200

    # AI Hub LLM 동시 요청 상한. AI Hub 운영자에게 허용량을 확인하기 전에는 올리지 않는다
    ai_hub_max_concurrency: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]
