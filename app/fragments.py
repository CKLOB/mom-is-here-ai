"""한국어 문장에 모델이 섞어 낸 외국어·코드 조각 판정. 통화(#104)와 알림·브리핑(#121),
채팅(#167)이 쓴다.

안부(has_english_or_code)와 알림·브리핑(has_foreign_or_code)은 다시 만들 수 있어 엄격하게, 통화의
일반 답변과 채팅은 문장을 고쳐 내보내므로 조심스럽게(remove_fragments) 본다.

ponytail: 일반 답변은 규칙 기반이다. 애매하면 조각이 아니라고 본다. 상표명(카카오talk)이나
확장자(사진.jpg)와 구별할 수 없는 "속deep", "저녁.time"은 놓친다. 운영에서 새 모양이 보이면 표
테스트와 함께 더한다.
"""

import re
from collections.abc import Iterable, Iterator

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
# 한글도 기본 로마자도 아닌 글자. 한자·가나·키릴 문자 등
_OTHER_SCRIPT = re.compile(r"[^\W\d_A-Za-z가-힣\u1100-\u11ff\u3131-\u318e]+")
# 조각이 시작될 수 있는 자리. 답 끝의 마침표를 늦추지 않게 마침표만으로는 보지 않는다
_FRAGMENT_START = re.compile(r"(?<=[가-힣])(?:[$=A-Za-z–—-]|\.[A-Za-z])")
# 주소와 긴급 번호가 든 낱말은 고치지 않는다
_KEEP_WORD = re.compile(r"://|www\.|\d{3}")
# 외국어·코드가 아닌 표기: 12/8, 5°C
_NOTATION = re.compile(r"(?<=\d)/(?=\d)|[°º]C(?![A-Za-z])")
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


def has_foreign_or_code(text: str, user_text: str = "") -> bool:
    """알림·브리핑용 엄격한 판정. 한자·가나 등도 보고, 사용자가 쓴 코드 기호(A/S)는 허용한다."""
    text = _NOTATION.sub(" ", text)
    for symbol in _CODE_SYMBOL.findall(user_text):
        text = text.replace(symbol, " ")
    # ①, ½ 같은 숫자 기호는 글자가 아니다
    return has_english_or_code(text, user_text) or any(
        run.isalpha() and run not in user_text for run in _OTHER_SCRIPT.findall(text)
    )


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


def remove_fragments_from_stream(chunks: Iterable[str], user_text: str = "") -> Iterator[str]:
    """받은 조각을 그대로 내보내며 remove_fragments를 적용한다 (#167).

    외국어·코드 조각은 한 낱말(공백 사이) 안에서 정해진다. 보낸 글자는 되돌릴 수 없어, 한글 뒤에
    조각이 시작될 수 있는 자리부터 그 낱말이 끝날 때까지만 붙잡는다.
    """
    word = ""  # 아직 끝나지 않은 낱말
    sent = 0  # 그중 이미 보낸 글자 수

    def clean(m: re.Match[str]) -> str:
        return m[0] if _KEEP_WORD.search(m[0]) else remove_fragments(m[0], user_text)

    def finish(text: str) -> str:
        cleaned = re.sub(r"\S+", clean, text)
        # 이미 보낸 자리가 조각의 시작이었으면("날씨." 다음의 "getTime") 고치지 않는다
        return (cleaned if cleaned.startswith(text[:sent]) else text)[sent:]

    for chunk in chunks:
        text = word + chunk
        end = len(text) - len(re.split(r"\s", text)[-1])
        out = ""
        if end:
            out = finish(text[:end])
            sent = 0
        word = text[end:]
        start = _FRAGMENT_START.search(word)
        safe = max(sent, start.start() if start else len(word))
        out += word[sent:safe]
        sent = safe
        if out:
            yield out
    if rest := finish(word):
        yield rest
