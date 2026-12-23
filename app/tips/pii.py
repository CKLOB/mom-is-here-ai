"""노하우 글의 개인정보 결정적 탐지와 가림 (KNW-04 개인정보 노출 방지).

ponytail: 정규식 탐지. 이름은 잡지 않는다. 놓친 사례가 쌓이면 패턴을 늘리거나 LLM 탐지를 덧붙인다.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.tips.invisible import replace_invisible

PiiType = Literal["rrn", "phone", "email", "account", "address"]

LABELS: dict[PiiType, str] = {
    "rrn": "주민등록번호",
    "phone": "전화번호",
    "email": "이메일",
    "account": "계좌번호",
    "address": "주소",
}

_SEP = r"[ .-]?"

# 도로명 뒤 숫자가 이 단위로 이어지면 주소가 아니다 (그대로 5분, 가로 30cm, 찬물로 2번)
# ponytail: 단위 목록. "실제로 10" 같은 단위 없는 오탐이 쌓이면 도로명 사전으로 바꾼다
_UNITS = (
    r"분|초|시간|시|일|주|개월|달|년|개|번|회|명|원|도|칸|살|배|장|알|컵|큰술|작은술|스푼|방울"
    r"|cm|mm|km|kg|ml|m|g|l|L|%"
)

# 겹치면 앞 패턴의 종류로 합친다 (주민등록번호·전화번호를 계좌번호보다 먼저 본다)
_PATTERNS: list[tuple[PiiType, re.Pattern[str]]] = [
    (
        "rrn",
        # 생년월일 6자리(월·일 범위 검사) + 성별 1~8 + 6자리(마스킹된 *도 포함)
        re.compile(
            r"(?<![\d-])\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-?[1-8](?:\d{6}|\*{6})(?![\d*])"
        ),
    ),
    (
        "phone",
        # 휴대폰·지역번호·인터넷전화·안심번호. 1588 같은 대표번호는 개인정보가 아니라 뺀다
        re.compile(
            rf"(?<![\d+])(?:\+82{_SEP}1[016789]|01[016789]|02|0[3-6][1-5]|070|050\d)"
            rf"{_SEP}\d{{3,4}}{_SEP}\d{{4}}(?!\d)"
        ),
    ),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    (
        "account",
        # 하이픈으로 묶인 숫자 2~4묶음이나 11~14자리 숫자. 자릿수는 _ACCOUNT_DIGITS로 다시 본다
        re.compile(r"(?<![\d-])(?:\d{2,6}(?:-\d{2,7}){1,3}|\d{11,14})(?![\d-])"),
    ),
    (
        "address",
        re.compile(
            r"[가-힣]{1,10}(?:동|리|가)\s?\d{1,5}(?:-\d{1,5})?\s?번지"
            r"|(?<!\d)\d{1,4}\s?동\s?\d{1,5}\s?호"
            # 도로명 주소: 두 글자 이상 이름 + 로·길 + 건물번호 (테헤란로 427, 성미산로12길 3)
            rf"|(?<![가-힣0-9])[가-힣][가-힣0-9]*[가-힣0-9](?:로|길)\s?\d{{1,4}}(?:-\d{{1,4}})?"
            rf"(?![\d-]|[.,]\d|\s?(?:{_UNITS}))"
        ),
    ),
]

_ACCOUNT_DIGITS = range(10, 15)

# 영어·일본어 글의 전화번호와 주소. 오탐이 더 많아 자동 판정(moderation)에서만 켠다
_OVERSEAS: list[tuple[PiiType, re.Pattern[str]]] = [
    (
        "phone",
        re.compile(
            # +81 90-1234-5678, (415) 555-1234, 090-1234-5678, 09012345678
            rf"(?<![\d+])(?:\+\d{{1,3}}{_SEP}\(?\d{{1,4}}\)?(?:{_SEP}\d{{2,4}}){{2,3}}"
            r"|\(?[2-9]\d{2}\)?[ .-]\d{3}[ .-]\d{4}"
            r"|\(?0\d{1,3}\)?[ .-]?\d{2,4}[ .-]\d{4}"
            r"|0[789]0\d{8})(?!\d)"
        ),
    ),
    (
        "address",
        re.compile(
            # 123 Main Street, 〒150-0001, 神南1丁目2-3, 渋谷区神南1-2-3
            r"\b\d{1,5} (?:[A-Z][A-Za-z.]{0,20} ){1,3}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln)\b"
            r"|〒 ?\d{3}-\d{4}"
            r"|[一-龥ぁ-んァ-ヶ]{1,12}\d{1,4}(?:丁目|番地)[\d番地号-]*"
            r"|[市区町村][一-龥ぁ-んァ-ヶ]{0,10}\d{1,4}-\d{1,4}(?:-\d{1,4})?"
        ),
    ),
]
# 계좌번호 패턴이 해외 전화번호를 먼저 가져가지 않게 앞에 둔다
_WITH_OVERSEAS = [*_PATTERNS[:3], *_OVERSEAS, *_PATTERNS[3:]]


@dataclass(frozen=True)
class Pii:
    type: PiiType
    start: int
    end: int


def find_pii(text: str, *, overseas: bool = False) -> list[Pii]:
    """개인정보 위치를 글 순서대로 찾는다. 오프셋은 text의 문자(코드 포인트) 인덱스다.

    overseas면 영어·일본어 글의 전화번호와 주소도 찾는다.
    폭 없는 문자는 없는 것으로 본다. 빈칸처럼 보이는 문자는 없는 것으로도, 빈칸으로도 본다.
    지우기만 하면 앞 숫자와 붙어 놓친다. 겹치는 구간은 합치고 종류는 앞 패턴을 따른다.
    """
    patterns = _WITH_OVERSEAS if overseas else _PATTERNS
    # (볼 글, 그 글의 위치 -> text의 위치)
    views = [replace_invisible(text, blank) for blank in ("", " ")]
    spans: list[tuple[int, int, int]] = []  # 시작, 끝, 패턴 순서
    for rank, (kind, pattern) in enumerate(patterns):
        for view, at in views:
            for m in pattern.finditer(view):
                if kind == "account" and sum(c.isdigit() for c in m.group()) not in _ACCOUNT_DIGITS:
                    continue
                spans.append((at[m.start()], at[m.end() - 1] + 1, rank))
    merged: list[tuple[int, int, int]] = []
    for start, end, rank in sorted(spans):
        if merged and start < merged[-1][1]:
            first, last, best = merged.pop()
            start, end, rank = first, max(last, end), min(best, rank)
        merged.append((start, end, rank))
    return [Pii(patterns[rank][0], start, end) for start, end, rank in merged]


def mask(text: str, found: list[Pii]) -> str:
    """찾은 개인정보를 [전화번호] 같은 종류 이름으로 바꾼다. found는 글 순서여야 한다."""
    parts, last = [], 0
    for p in found:
        parts += [text[last : p.start], f"[{LABELS[p.type]}]"]
        last = p.end
    return "".join(parts) + text[last:]
