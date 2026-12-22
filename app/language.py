"""요청별 언어 (#89). STT·TTS·LLM 답변이 같은 값을 쓴다. 없으면 한국어다."""

from typing import Any, Literal

from pydantic import Field

from app.schemas import CamelModel

Language = Literal["ko", "en", "ja"]

_DESCRIPTION = "듣고 말하고 답할 언어. 없으면 한국어"

# multipart 요청의 openapi_extra에 넣는 language 필드
FORM_PROPERTY: dict[str, Any] = {
    "type": "string",
    "enum": ["ko", "en", "ja"],
    "default": "ko",
    "description": _DESCRIPTION,
}


class LanguageModel(CamelModel):
    """language를 받는 요청과 통화 티켓의 공통 부모."""

    language: Language = Field(default="ko", description=_DESCRIPTION)


_NAMES: dict[Language, str] = {"ko": "한국어", "en": "영어", "ja": "일본어"}

# 계약의 부모 호칭(엄마·아빠)을 그 언어로 부르는 말
PARENT_LABEL: dict[Language, dict[str, str]] = {
    "ko": {"엄마": "엄마", "아빠": "아빠"},
    "en": {"엄마": "Mom", "아빠": "Dad"},
    "ja": {"엄마": "お母さん", "아빠": "お父さん"},
}


def in_language(rules: str, language: Language) -> str:
    """시스템 프롬프트의 출력 언어를 바꾼다. ko면 그대로 돌려준다.

    rules의 "한국어"를 언어 이름으로 바꾸므로 사용자 데이터가 섞이지 않은 지시문만 넣는다.
    """
    if language == "ko":
        return rules
    name = _NAMES[language]
    # 글자 수 제한은 한글 기준이라 영어에는 좁다
    length = " 글자 수 제한은 1.5배까지 늘려도 된다." if language == "en" else ""
    return (
        f"{rules.replace('한국어', name)} "
        f"사용자에게 보이는 글은 모두 자연스러운 {name}로만 쓴다. "
        f"이 지시문의 예시 문구와 다른 언어로 된 자료는 뜻을 살려 {name}로 옮긴다. "
        "다만 부모 말 인용 원문과 사용자·가족이 적은 이름은 번역하지 않고 적힌 그대로 쓴다."
        f"{length}"
    )
