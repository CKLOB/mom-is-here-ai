"""한국어 통화에서 모델이 섞어 낸 영어·코드 조각 판정 (#104).

안부는 다시 만들 수 있어 엄격하게(has_english_or_code), 일반 답변은 문장을 고쳐 읽으므로
조심스럽게(remove_fragments) 본다.

ponytail: 일반 답변은 규칙 기반이다. 애매하면 조각이 아니라고 본다. 상표명(카카오talk)이나
확장자(사진.jpg)와 구별할 수 없는 "속deep", "저녁.time"은 놓친다. 운영에서 새 모양이 보이면 표
테스트와 함께 더한다.
"""

import re

# 소문자 영어가 한글에 바로 붙어도 상표명·신조어(회원only, 커피time)로 보기 어려운 낱말
_WORD = (
    r"(?:have|has|had|having|does|did|are|was|were|been|that|this|these|those|from|your|they"
    r"|their|would|could|should|because|which|about|very|want|need|know|think|went"
    r"|[a-z]*(?:fully|[a-z]{2}ally|tely|ently|antly|ously|edly|ingly|ibly|ably))"
)
_FRAGMENT = re.compile(
    r"(?<=[가-힣])(?:"
    r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?"  # 저녁$file
    r"|=[a-z_][A-Za-z0-9_]{2,}"  # 저녁=time
    r"|\.[a-z]+[A-Z][A-Za-z0-9]*(?:\(\))?"  # 저녁.getTime
    rf"|[-–—]?{_WORD}"  # 시간-have, 속fully
    r")(?![A-Za-z0-9_])"
)
_LATIN = re.compile(r"[A-Za-z]+")
_CODE_SYMBOL = re.compile(r"[=${}<>_\\/]")
# 조각을 지운 자리에 이어져도 자연스러운 말. 받침에 따라 모양이 바뀌는 조사는 따로 본다
_ANY = "쯤|무렵|까지|부터|처럼|보다|마다|에|도|만|의|인데"
_AFTER_CONSONANT = re.compile(rf"{_ANY}|은|이|을|과|으로")
_AFTER_RIEUL = re.compile(rf"{_ANY}|은|이|을|과|로")
_AFTER_VOWEL = re.compile(rf"{_ANY}|는|가|를|와|로|야")


def _unsaid(text: str, user_text: str) -> bool:
    """사용자가 쓴 적 없는 영어 낱말이 있다."""
    said = _LATIN.findall(user_text.casefold())
    return not set(_LATIN.findall(text.casefold())).issubset(said)


def has_english_or_code(text: str, user_text: str = "") -> bool:
    """안부용 엄격한 판정. 잘못 걸려도 다시 만들 뿐이라 정상 표현(USB)까지 걸리는 쪽을 고른다."""
    return _CODE_SYMBOL.search(text) is not None or _unsaid(text, user_text)


def _natural_without(m: re.Match[str]) -> bool:
    after = m.string[m.end() :]
    if not re.match(r"[가-힣]", after):
        return True
    final = (ord(m.string[m.start() - 1]) - ord("가")) % 28
    joins = {0: _AFTER_VOWEL, 8: _AFTER_RIEUL}.get(final, _AFTER_CONSONANT)
    return joins.match(after) is not None


def remove_fragments(text: str, user_text: str = "") -> str:
    """지워도 자연스러운 조각만 지운다. 나머지는 말뜻을 잃지 않게 그대로 둔다."""
    for m in reversed(list(_FRAGMENT.finditer(text))):
        if _unsaid(m.group(), user_text) and _natural_without(m):
            text = text[: m.start()] + text[m.end() :]
    return text
