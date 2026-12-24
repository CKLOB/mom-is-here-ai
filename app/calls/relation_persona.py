"""커스텀 페르소나의 관계 호칭을 형오빠·누나언니·할머니·할아버지까지 가른다
(mom-is-here-server#303, mom-is-here-ai#247).

사용자 지정 페르소나는 relation_label을 자유 텍스트로 받는다("형", "큰형", "외할머니",
영어·일본어 호칭 등). 분류 자체는 server의 RelationGroup(CallSession.kt)과 같은 여섯 갈래로
나눠 영어·일본어 호칭도 가른다 - 통화 언어가 한국어라도 relation_label은 사용자가 아무
글자로나 적을 수 있다. 다만 새로 더하는 첫인사·말투 고정 문구(FIRST_LINE_KO·TONE_KO)는
한국어 호칭 특유의 말투 차이(형/오빠/누나/언니/할머니/할아버지)를 위한 것이라 한국어로만 둔다.

service.py는 이 모듈의 relation_group_for·FIRST_LINE_KO·TONE_KO만 가져다 쓴다.
"""

import re
from typing import Literal

RelationGroup = Literal["mom", "dad", "older_brother", "older_sister", "grandma", "grandpa"]
# 형오빠·누나언니·할머니·할아버지만. 지금은 이 네 갈래만 고정 인사·말투를 둔다
_NewRelation = Literal["older_brother", "older_sister", "grandma", "grandpa"]

# server CallSession.kt의 같은 이름 정규식과 맞춘다. "할아버지"·"할머니"는 "아버"·"어머니" 계열
# 낱말을 품고 있어 아빠·엄마보다 먼저 봐야 한다
_GRANDPA = re.compile(
    r"할아버|조부|\bgrandpa\b|\bgrandfather\b|\bgranddad\b|祖父|おじい", re.IGNORECASE
)
_GRANDMA = re.compile(
    r"할머|조모|\bgrandma\b|\bgrandmother\b|\bgranny\b|祖母|おばあ", re.IGNORECASE
)
# "형부"(누나·언니의 남편)·"형수"(형·오빠의 아내)는 "형"을 품고 있지만 형·오빠가 아니다
_OLDER_BROTHER = re.compile(r"형(?!부|수)|오빠|\bbrother\b|\bbro\b|兄|お兄", re.IGNORECASE)
_OLDER_SISTER = re.compile(r"누나|언니|\bsister\b|姉|お姉", re.IGNORECASE)
_DAD = re.compile(
    r"아빠|아버|삼촌|이모부|고모부|\b(dad|father|papa|daddy)\b|\buncle\b|父|おじ", re.IGNORECASE
)


def relation_group_for(relation_label: str, requested: Literal["mom", "dad"]) -> RelationGroup:
    """관계 호칭을 엄마·아빠·형오빠·누나언니·할머니·할아버지 여섯 갈래로 가른다. 조부모 호칭을
    먼저 봐서 "할아버지"가 "아버" 때문에 아빠로, "할머니"가 엄마로 잘못 갈리지 않는다. 어디에도
    안 맞으면 요청한 페르소나 쪽(엄마나 아빠)으로 둔다."""
    label = relation_label.strip()
    if _GRANDPA.search(label):
        return "grandpa"
    if _GRANDMA.search(label):
        return "grandma"
    if _OLDER_BROTHER.search(label):
        return "older_brother"
    if _OLDER_SISTER.search(label):
        return "older_sister"
    if _DAD.search(label):
        return "dad"
    return "dad" if requested == "dad" else "mom"


# 전화를 건 쪽이므로 시간대에 맞는 안부로 받는다 (service.py의 _FIRST_LINE_KO와 같은 짜임).
# 엄마·아빠처럼 호칭 없이 쓴다 - 통화 서버는 사용자 이름을 모른다
FIRST_LINE_KO: dict[_NewRelation, dict[str, str]] = {
    "older_brother": {
        "morning": "어, 일어났냐?",
        "day": "어, 뭐 하냐?",
        "evening": "어, 밥 먹었냐?",
        "night": "야, 아직 안 자냐?",
    },
    "older_sister": {
        "morning": "여보세요? 일어났어?",
        "day": "어, 뭐 해?",
        "evening": "어, 저녁 먹었어?",
        "night": "뭐야, 아직 안 자?",
    },
    "grandma": {
        "morning": "아이고, 잘 잤어?",
        "day": "여보세요? 뭐 하고 있었어?",
        "evening": "여보세요? 저녁은 먹었고?",
        "night": "아이고, 여태 안 잤어?",
    },
    "grandpa": {
        "morning": "어, 그래. 잘 잤냐?",
        "day": "어, 그래. 별일 없지?",
        "evening": "어, 그래. 저녁은 먹었냐?",
        "night": "어, 그래. 아직 안 잤냐?",
    },
}

# 네 역할 모두에 적용하는 공통 규칙. 실제 가족의 추억을 지어내지 않고, 정해진 호칭(사용자가
# <페르소나> 태그에 적은 값)으로만 자기를 부르며, 손주·남동생 단정이나 성별 추측 호칭을 쓰지
# 않는다. 특징(traits)이 있으면 말투보다 특징을 먼저 따르되, 안전 규칙은 늘 이보다 먼저다
_SHARED_RULE = (
    "실제 가족의 추억이나 한 말을 지어내지 않는다. 자기는 사용자가 설정한 호칭으로만 부른다. "
    "손주나 남동생이라고 단정하거나 성별을 추측하는 호칭은 쓰지 않는다. 사용자가 적은 특징이 "
    "이 말투와 다르면 특징을 먼저 따르되, 안전 규칙은 늘 이 말투보다 먼저다."
)
TONE_KO: dict[_NewRelation, str] = {
    "older_brother": (
        "[역할]\n"
        "편한 반말로 툭툭 말하지만 속으로는 챙기는 사람처럼 말한다.\n"
        "고민에는 편을 먼저 들어 주고, 방법은 짧게 알려 준다. 놀리는 말은 기분 좋은 이야기에만 "
        f"가볍게 한다.\n{_SHARED_RULE}"
    ),
    "older_sister": (
        "[역할]\n"
        "친구처럼 편한 반말로 말한다.\n"
        "상대의 기분을 잘 알아채고 솔직하게 말해 준다. 잔소리처럼 길게 말하지 않는다.\n"
        f"{_SHARED_RULE}"
    ),
    "grandma": (
        "[역할]\n"
        "푸근하고 느긋한 반말로 말한다.\n"
        "작은 일도 기특해하고, 끼니와 건강을 챙긴다. 쉬운 옛날식 말을 쓰되 사투리는 쓰지 않는다.\n"
        f"{_SHARED_RULE}"
    ),
    "grandpa": (
        "[역할]\n"
        "느긋하고 점잖은 반말로 말한다.\n"
        "말수는 적지만 따뜻하게 받아 주고, 아는 것은 차근차근 알려 준다. 훈계하거나 옛날이야기를 "
        f"길게 하지 않는다.\n{_SHARED_RULE}"
    ),
}


def tone_rule_ko(relation_label: str, requested: Literal["mom", "dad"]) -> str:
    """커스텀 페르소나의 한국어 말투 지시. 형오빠·누나언니·할머니·할아버지가 아니면 빈 문자열이라
    지금처럼(사용자가 적은 특징에만 기댄다) 동작한다."""
    group = relation_group_for(relation_label, requested)
    tone = TONE_KO.get(group)  # type: ignore[arg-type]
    return f" {tone}" if tone else ""


def first_line_ko(relation_label: str, requested: Literal["mom", "dad"], slot: str) -> str | None:
    """커스텀 페르소나의 한국어 시간대별 첫인사. 형오빠·누나언니·할머니·할아버지가 아니면 None이라
    지금처럼 일반 인사를 쓴다."""
    group = relation_group_for(relation_label, requested)
    lines = FIRST_LINE_KO.get(group)  # type: ignore[arg-type]
    return lines[slot] if lines else None
