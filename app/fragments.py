"""한국어 문장에 모델이 섞어 낸 외국어·코드 조각 판정. 통화(#104)와 알림·브리핑(#121),
채팅(#167)이 쓴다. 한글에 붙은 조각과 띄어 쓴 외국어 낱말(#184)을 본다.

안부(has_english_or_code)와 알림·브리핑(has_foreign_or_code)은 다시 만들 수 있어 엄격하게, 통화의
일반 답변과 채팅은 문장을 고쳐 내보내므로 조심스럽게(remove_fragments) 본다.

ponytail: 일반 답변은 규칙 기반이다. 애매하면 조각이 아니라고 본다. 상표명(카카오talk)이나
확장자(사진.jpg)와 구별할 수 없는 "속deep", "저녁.time"은 놓친다. 운영에서 새 모양이 보이면 표
테스트와 함께 더한다.
"""

import re
import unicodedata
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

# 로마자·한글이 아닌 글자: 그리스·키릴·아랍·인도·태국 문자 등, 크메르 문자, 가나, 한자
_LETTER = (
    r"[\u0370-\u10ff\u1780-\u17ff\u1f00-\u1fff"
    r"\u3005\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
# 한 글자면 "中 사이즈", "π"처럼 한국어 글에도 쓰므로 키릴 문자와 가나만 본다
_FOREIGN = rf"(?:{_LETTER}(?:[-'’・]?{_LETTER})+|[\u0400-\u052f\u3041-\u309f\u30a1-\u30fa])"
# 앞뒤가 띄어진 외국어 낱말. "спасибо 라고 해"처럼 조사가 이어지면 지울 때 말이 깨져 보지 않는다
_FOREIGN_WORDS = re.compile(
    rf"(?<!\S)(?>(?P<open>\()?{_FOREIGN}(?:[ \t]+{_FOREIGN})*)(?(open)\))"
    r"[.,!?…~。、！？]*+(?=\s|\Z)"
    r"(?!\s+(?:은|는|이|가|을|를|와|과|의|도|에|로|으로|처럼|이?란|이?라는|이?라고[가-힣]?"
    r"|이고|이?야|예요|이에요)(?![가-힣]))[ \t]*"
)
# 글 끝에서 아직 위의 낱말인지 정해지지 않은 부분. 뒤의 한글은 조사일 수 있는 길이까지 본다
_FOREIGN_TAIL = re.compile(
    rf"(?<!\S)\(?(?:{_LETTER}(?:{_LETTER}|[-\s'’・().,!?…~。、！？])*[가-힣]{{0,4}})?\Z"
)
# 사용자가 외국어를 물었거나 외국 이야기를 한다
_ASKS_FOREIGN = re.compile(
    r"외국|[가-힣]어로|영어|일본|중국(?!집)|러시아|대만|홍콩|태국|몽골"
    r"|베트남|아랍|그리스|우크라이나|힌디|한자|한문|히라가나|가타카나|키릴|번역|통역|원어|나라 말"
)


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


def _remove_attached(text: str, known: str) -> str:
    """한글에 붙은 조각 가운데 지워도 자연스러운 것만 지운다."""
    for m in reversed(list(_FRAGMENT.finditer(text))):
        if _unsaid(m.group(), known) and _natural_without(m):
            text = text[: m.start()] + text[m.end() :]
    return text


def _scripts(text: str) -> set[str]:
    """글에 쓰인 문자 이름. 한자와 가나는 섞어 쓰므로 하나로 본다."""
    names = {unicodedata.name(c, "").split(" ")[0] for c in text if c.isalpha()}
    return {"CJK" if n.startswith(("CJK", "HIRAGANA", "KATAKANA")) else n for n in names}


def _remove_words(text: str, user_text: str, reference: str) -> str:
    """띄어 쓴 외국어 낱말을 뒤따르는 부호·공백과 함께 지운다 (#184)."""
    if _ASKS_FOREIGN.search(user_text):
        return text
    said, known = _scripts(user_text), reference.casefold()

    def clean(m: re.Match[str]) -> str:
        words = re.findall(_FOREIGN, m[0].casefold())
        return m[0] if _scripts(m[0]) & said or any(w in known for w in words) else ""

    return _FOREIGN_WORDS.sub(clean, text)


def remove_fragments(text: str, user_text: str = "", reference: str = "") -> str:
    """지워도 자연스러운 조각만 지운다. 나머지는 말뜻을 잃지 않게 그대로 둔다.

    user_text는 사용자가 한 말이고 reference는 참고자료·프로필처럼 모델이 본 글이다. 둘에 나온
    낱말은 남긴다. 외국어를 물었는지는 user_text로만 본다. 다 지워지면 빈 글을 돌려준다.
    """
    text = _remove_attached(text, f"{user_text} {reference}")
    return _remove_words(text, user_text, reference)


def remove_fragments_from_stream(
    chunks: Iterable[str], user_text: str = "", reference: str = ""
) -> Iterator[str]:
    """받은 조각을 그대로 내보내며 remove_fragments를 적용한다 (#167).

    띄어 쓴 외국어 낱말은 다음 낱말까지 봐야 정해진다. 그 낱말이 나올 때만 붙잡는다. 지우면
    답이 비면 빈 답 대신 받은 그대로 내보낸다.
    """
    chunks = _attached_removed(chunks, f"{user_text} {reference}")
    before = " "  # 이미 보낸 글이 공백으로 끝났으면 " ", 아니면 "가"
    held = dropped = ""
    empty = True  # 아직 보낸 글이 없다

    for chunk in chunks:
        held += chunk
        tail = _FOREIGN_TAIL.search(before + held)
        end = tail.start() - 1 if tail else len(held)
        ready, held = held[:end], held[end:]
        if not ready:
            continue
        out = _remove_words(before + ready, user_text, reference)[1:]
        before = " " if ready[-1].isspace() else "가"
        if empty and not out.strip():
            dropped += ready
            continue
        empty = False
        if out:
            yield out
    out = _remove_words(before + held, user_text, reference)[1:]
    if empty and not out.strip():
        out = dropped + held
    if out:
        yield out


def _attached_removed(chunks: Iterable[str], known: str) -> Iterator[str]:
    """받은 조각을 그대로 내보내며 한글에 붙은 조각을 지운다.

    외국어·코드 조각은 한 낱말(공백 사이) 안에서 정해진다. 보낸 글자는 되돌릴 수 없어, 한글 뒤에
    조각이 시작될 수 있는 자리부터 그 낱말이 끝날 때까지만 붙잡는다.
    """
    word = ""  # 아직 끝나지 않은 낱말
    sent = 0  # 그중 이미 보낸 글자 수

    def clean(m: re.Match[str]) -> str:
        return m[0] if _KEEP_WORD.search(m[0]) else _remove_attached(m[0], known)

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
