"""AI-02 안내 스타일 프리셋과 금지 표현 가드 (기획서 04 AI-02)."""

import re
from typing import Literal, get_args

from app.language import Language

StyleId = Literal["gentle", "thorough", "cheerful", "practical"]
STYLE_IDS: tuple[StyleId, ...] = get_args(StyleId)

# 모든 스타일에 붙는 공통 가드. 출력 검사(find_forbidden_expressions)와 함께 쓴다.
_GUARD = (
    "사용자를 비난하거나 수치심을 주는 표현을 쓰지 않는다. "
    "잘못이나 미룬 일을 탓하지 말고, 지금 할 수 있는 다음 행동을 제안한다."
)

_PRESETS: dict[StyleId, str] = {
    "gentle": (
        "부드러운 안내 스타일로 답한다. 따뜻하고 차분한 말투로 공감을 먼저 표현하고, "
        "부담 없이 한 걸음씩 권한다."
    ),
    "thorough": (
        "꼼꼼한 안내 스타일로 답한다. 빠뜨리기 쉬운 준비물과 주의점을 순서대로 짚고, "
        "필요하면 체크리스트로 정리한다."
    ),
    "cheerful": (
        "유쾌한 안내 스타일로 답한다. 밝고 가벼운 말투와 적당한 농담으로 기운을 북돋우되, "
        "사용자를 놀리지 않는다."
    ),
    "practical": (
        "실용적인 안내 스타일로 답한다. 군더더기 없이 핵심과 바로 할 행동만 짧게 말한다."
    ),
}

# ponytail: 정규식 목록 기반 가드. 우회 표현을 놓치면 분류 모델(Haiku) 검사로 올린다.
_FORBIDDEN = re.compile(
    "|".join(
        [
            r"그것도\s*못",
            r"한심",
            r"멍청",
            r"바보\s*같",
            r"창피한\s*줄",
            r"부끄러운\s*줄",
            r"쓸모\s*없",
            r"몇\s*번을\s*말해",
            r"정신\s*(?:좀\s*)?차려",
            r"게을러\s*터",
            r"너\s*때문에",
            r"네\s*탓",
            r"철이\s*없",
        ]
    )
)

# 언어별 최소 목록. 한국어 목록에 더해서 검사한다
_FORBIDDEN_BY_LANGUAGE: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"\b(?:pathetic|stupid|idiot|moron|useless|shame on you"
        r"|ashamed of yourself|(?:it(?:'|’)s|this is) (?:all )?your (?:own )?fault"
        r"|what(?:'|’)?s wrong with you|how many times (?:do|did|have) I)\b",
        re.IGNORECASE,
    ),
    "ja": re.compile(
        r"情けない|バカ(?!ンス)|馬鹿|アホ|役立たず|恥を知|恥ずかしくないの|だらしない"
        r"|(?:あなた|お前|おまえ)のせい(?!じゃ|では)|何度言(?:えば|わせ|ったら)|しっかりしなさい"
    ),
}


def style_prompt(style: str) -> str:
    """스타일 ID에 맞는 시스템 프롬프트 조각. 요청마다 호출해 스타일 변경을 바로 반영한다."""
    if style not in _PRESETS:
        raise ValueError(f"알 수 없는 스타일: {style}")
    return f"{_PRESETS[style]} {_GUARD}"


def find_forbidden_expressions(text: str, language: Language = "ko") -> list[str]:
    """모델 출력에서 비난·수치심 유발 표현을 찾는다. 빈 목록이면 통과다."""
    patterns = [_FORBIDDEN]
    if language in _FORBIDDEN_BY_LANGUAGE:
        patterns.append(_FORBIDDEN_BY_LANGUAGE[language])
    return [m.group() for p in patterns for m in p.finditer(text)]
