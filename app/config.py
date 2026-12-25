from functools import lru_cache
from typing import Annotated, Literal, Self

from fastapi import Depends
from pydantic import (
    BeforeValidator,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# 말로 시킬 수 있는 일의 묶음 (#237). 어떤 일인지는 app/actions/groups.py에 있다
ActionGroup = Literal["tip", "recipe", "guide", "bill", "parent", "post", "edit"]


def _split_names(value: object) -> object:
    return [v for v in map(str.strip, value.split(",")) if v] if isinstance(value, str) else value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        # 설정 오류 메시지에 다른 환경변수의 비밀값이 실리지 않게 한다
        hide_input_in_errors=True,
    )

    service_token: SecretStr
    # 무중단 교체용 직전 토큰 (ADR 0002 §2)
    service_token_previous: SecretStr | None = None
    # 비우면 SDK가 ANTHROPIC_API_KEY 환경변수를 읽는다
    anthropic_api_key: SecretStr | None = None
    llm_provider: Literal["anthropic", "ai_hub"] = "anthropic"
    # opengateway면 검색어(사용자가 한 말)와 가족 지식 원문이 OpenGateway로 나간다 (#168)
    embedding_provider: Literal["voyage", "ai_hub", "opengateway"] = "voyage"
    ai_hub_api_key: SecretStr | None = None
    ai_hub_base_url: str = "https://jeb.https.gsmsv.site/v1"
    # AI Hub LLM 동시 요청 상한. AI Hub 운영자에게 허용량을 확인하기 전에는 올리지 않는다
    ai_hub_max_concurrency: int = 1
    embedding_dimensions: int = 768
    # 문구 생성·분류 같은 대량 경량 작업 모델 (ADR 0001)
    light_model: str = "claude-haiku-5-5"
    main_model: str = "claude-sonnet-5-5"
    # 통화·채팅·가이드의 스트리밍 답변만 OpenGateway의 이 모델로 만든다 (#140). 비우면 꺼진다.
    # 대화가 OpenGateway와 모델 제공자로 나간다. 켜기 전에 docs/policy/reply-model-data.md
    reply_model: str = ""
    # 구조화 출력과 짧은 문구(브리핑, 잔소리, 요리, 팁, 요약 등)를 OpenGateway의 이 모델로 만든다
    # (#168). 비우면 꺼진다. 사진은 보내지 않는다. 나가는 내용은 위 문서에 있다
    task_model: str = ""
    # 부모 클론 인터뷰만 따로 정한다. 부모의 말 원문이 나가므로 task_model을 따라가지 않는다
    clone_model: str = ""
    # 냉장고 사진만 OpenGateway의 이 모델이 본다 (#169). 비우면 main_model이 본다. 집 안
    # 사진이 나가므로 task_model을 따라가지 않는다. 켜는 절차는 docs/bench/fridge-models.md
    vision_model: str = ""
    # reply_model, task_model, clone_model, vision_model, call_turn_end와 말로 앱 바꾸기의 빠른
    # 판단(app.actions.judge, 키가 있으면 늘 쓴다)이 함께 쓴다
    opengateway_api_key: SecretStr | None = None

    database_url: SecretStr = SecretStr("postgresql://postgres:postgres@localhost:5432/postgres")
    # None이면 voyageai가 VOYAGE_API_KEY 환경변수를 읽는다
    voyage_api_key: SecretStr | None = None
    # ponytail: 기본 후보일 뿐이다. 최종 모델은 한국어 평가셋(#13)으로 고정한다 (ADR 0001)
    embedding_model: str = "voyage-4"
    # 임베딩 모델을 옮기는 동안 가족 지식을 저장할 때 이 모델의 벡터도 넣는다 (#168). 검색에는
    # 쓰지 않는다. 비우면 꺼진다. 절차는 docs/setup/embedding-migration.md
    embedding_next_model: str = ""
    embedding_next_provider: Literal["voyage", "ai_hub", "opengateway"] = "opengateway"
    embedding_next_dimensions: int = 2048
    # 공통 지식 검색 최소 유사도 기준. 미만 청크는 프롬프트 참고자료와 출처에서 제외한다
    knowledge_min_score: float = 0.7
    # 가족 지식 검색 최소 유사도 기준. 임베딩 모델을 바꾸면 다시 정한다
    family_min_score: float = 0.5

    # 음성 STT·TTS 제공자 (ADR 0003 §3)
    elevenlabs_api_key: SecretStr | None = None
    stt_model: str = "scribe_v2"
    # ponytail: 잠정 기본값이다. TTS 모델과 음성은 청취 테스트로 고른다 (ADR 0003 §3·§6)
    tts_model: str = "eleven_v3"
    tts_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    # 실시간 통화(AI-06)는 지연 우선 모델을 쓴다 (ADR 0003 §3)
    realtime_stt_model: str = "scribe_v2_realtime"
    call_tts_model: str = "eleven_flash_v2_5"
    # 기본 엄마·아빠(한국어)의 답에 웃음·따뜻함·부드럽고 차분함 오디오 태그를 가끔 넣는다
    # (#286). CALL_TTS_MODEL이 Flash뿐이거나(open_dialogue 없음) Dialogue 연결이 실패해
    # Flash로 넘어간 턴에는 꺼도 켜도 적용되지 않는다 - 태그는 Flash가 그대로 읽어 버린다
    call_voice_emotion: bool = False
    # 말이 끝났다고 보는 침묵 시간(초). 비우면 보내지 않아 제공자 기본값(1.5초)을 쓴다.
    # 너무 짧으면 천천히 말하는 사용자의 말이 끊긴다. 값 고르기는 docs/bench, 범위는 제공자 문서:
    # https://elevenlabs.io/docs/eleven-api/guides/how-to/speech-to-text/realtime/transcripts-and-commit-strategies
    call_stt_silence_secs: Annotated[
        Annotated[float, Field(ge=0.192, le=3.0)] | None,
        BeforeValidator(lambda value: None if value == "" else value),
    ] = None
    # 물은 사실을 웹에서 찾아 답한다 (#251). 요청이나 티켓의 canSearch와 opengateway_api_key도
    # 있어야 켜진다. 찾을 말이 OpenGateway로 나가므로 개인정보 안내가 먼저다 (ADR 0013)
    web_search: bool = False
    # 말이 끝났는지 jev-omni로 판단해 끝났으면 침묵 1.5초를 기다리지 않고 답한다 (#129).
    # 전사가 OpenGateway로 나가므로 개인정보 안내가 먼저다. 키가 없으면 꺼진 것과 같다.
    # 켜면 call_stt_silence_secs 대신 0.4초를 쓴다. docs/bench/turn-end-detection.md
    call_turn_end: bool = False
    # 끝났다고 볼 최소 확률. 올리면 말을 덜 끊고 더 기다린다 (#108)
    call_turn_end_threshold: Annotated[float, Field(ge=0, le=1)] = 0.9
    # AI가 말하는 중에 온 분명한 새 말에 멈추고 답한다 (#130). 스피커폰에서 AI 목소리에 스스로
    # 끊기지 않는지 실기기로 확인한 뒤 켠다. call_turn_end도 켜져 있으면 끼어든 말인지 jev-omni에
    # 한 번 더 묻는다 (#219). 개인정보 안내가 먼저다. docs/bench/barge-in.md
    call_barge_in: bool = False
    # 말이 끝났는지 판단하는 동안 답을 미리 만든다 (#218). 버린 답의 생성 비용이 더 든다.
    # call_turn_end가 꺼져 있거나 AI Hub만 쓰면(REPLY_MODEL이 비면) 켜도 쓰지 않는다.
    # docs/bench/turn-end-detection.md
    call_early_answer: bool = True
    # 배경 소음·주변 말소리로 잘못 반응하는 것을 줄인다. include_timestamps와는 같이 켤 수
    # 없다(제공자 제약) - 쓰지 않으니 상관없다
    call_stt_filter_background_audio: bool = True
    # 이보다 짧은 발화는 소음으로 보고 무시한다(ms). 비우면 보내지 않아 제공자 기본값을 쓴다
    call_stt_min_speech_duration_ms: int | None = None

    # 통화 페르소나별 기본 음성. 비면 tts_voice_id를 쓴다.
    # 복제 음색(티켓 voiceId)과 달리 합성 음성 안내를 하지 않는다
    call_mom_voice_id: str | None = None
    call_dad_voice_id: str | None = None
    # 기본 음성(call_mom_voice_id·call_dad_voice_id) 합성이 실패하면(VOICE_NOT_FOUND 등)
    # 통화 중에도 이걸로 바꿔 이어간다. 아빠는 이 음성으로 바뀌면 말투도 standard로 돌아간다
    call_mom_voice_id_fallback: str | None = None
    call_dad_voice_id_fallback: str | None = None
    # 통화 티켓 HS256 서명 키. 서비스 토큰과 분리한다 (ADR 0002 §2). 없으면 통화를 모두 거부한다
    call_ticket_secret: SecretStr | None = None
    # 통화에서 말로 시킨 일을 실행해 달라고 부를 server의 안쪽 주소(예: http://app:8080)와 그 비밀값
    # (#226). 하나라도 비었거나 티켓 canAct가 없으면 실행하지 않는다. 앱의 기록을 찾을 때(#241, 티켓
    # canLookup)도 같은 값을 쓴다. server → AI 방향의
    # service_token과 다른 값이다
    server_base_url: str = ""
    ai_action_token: SecretStr | None = None
    # 일정, 할 일, 장보기, 집에 있는 것 말고 더 시킬 수 있는 일의 묶음을 쉼표로 적는다 (#237).
    # 비우면 프롬프트와 동작이 그 전과 같다. server가 실행할 수 있는 묶음만 켠다. 모르는 이름이면
    # 시작하지 않는다. 켜는 절차는 docs/bench/action-plan.md
    action_groups: Annotated[frozenset[ActionGroup], NoDecode, BeforeValidator(_split_names)] = (
        frozenset()
    )
    # 연결 하나의 최대 통화 시간(초). 닿으면 마무리 문장·요약 뒤 닫는다. 제공자 비용 상한이다
    call_max_seconds: float = 30 * 60

    @field_validator(
        "embedding_next_provider", "embedding_next_dimensions", "family_min_score", mode="before"
    )
    @classmethod
    def _blank_is_default(cls, value: object, info: ValidationInfo) -> object:
        return cls.model_fields[str(info.field_name)].default if value == "" else value

    @model_validator(mode="after")
    def _embedding_settings_are_complete(self) -> Self:
        if self.embedding_next_model and self.embedding_next_model == self.embedding_model:
            raise ValueError("EMBEDDING_NEXT_MODEL은 EMBEDDING_MODEL과 달라야 합니다")
        next_provider = self.embedding_next_provider if self.embedding_next_model else None
        gateway_key = self.opengateway_api_key
        if "opengateway" in (self.embedding_provider, next_provider) and not (
            gateway_key and gateway_key.get_secret_value()
        ):
            raise ValueError("OpenGateway 임베딩을 쓰려면 OPENGATEWAY_API_KEY가 필요합니다")
        if next_provider == "ai_hub" and not self.ai_hub_api_key:
            raise ValueError("다음 모델로 AI Hub를 쓰려면 AI_HUB_API_KEY가 필요합니다")
        return self

    @model_validator(mode="after")
    def _gateway_models_need_key(self) -> Self:
        models = (self.reply_model, self.task_model, self.clone_model, self.vision_model)
        if any(models) and not self.opengateway_api_key:
            raise ValueError(
                "REPLY_MODEL, TASK_MODEL, CLONE_MODEL, VISION_MODEL을 쓰려면 "
                "OPENGATEWAY_API_KEY가 필요합니다"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]
