"""노하우 글의 개인정보 결정적 탐지와 가림 (KNW-04 개인정보 노출 방지).

ponytail: 정규식 탐지. 도로명 주소(○○로 12)와 이름은 잡지 않는다. 놓친 사례가 쌓이면
패턴을 늘리거나 LLM 탐지를 덧붙인다.
"""

import re
from dataclasses import dataclass
from typing import Literal

PiiType = Literal["rrn", "phone", "email", "account", "address"]

LABELS: dict[PiiType, str] = {
    "rrn": "주민등록번호",
    "phone": "전화번호",
    "email": "이메일",
    "account": "계좌번호",
    "address": "주소",
}

_SEP = r"[ .-]?"

# 겹치면 앞 패턴이 이긴다 (주민등록번호·전화번호를 계좌번호보다 먼저 본다)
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
        ),
    ),
]

_ACCOUNT_DIGITS = range(10, 15)


@dataclass(frozen=True)
class Pii:
    type: PiiType
    start: int
    end: int


def find_pii(text: str) -> list[Pii]:
    """개인정보 위치를 글 순서대로 찾는다. 오프셋은 text의 문자(코드 포인트) 인덱스다."""
    found: list[Pii] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            if kind == "account" and sum(c.isdigit() for c in m.group()) not in _ACCOUNT_DIGITS:
                continue
            if any(m.start() < p.end and p.start < m.end() for p in found):
                continue
            found.append(Pii(kind, m.start(), m.end()))
    return sorted(found, key=lambda p: p.start)


def mask(text: str, found: list[Pii]) -> str:
    """찾은 개인정보를 [전화번호] 같은 종류 이름으로 바꾼다. found는 글 순서여야 한다."""
    parts, last = [], 0
    for p in found:
        parts += [text[last : p.start], f"[{LABELS[p.type]}]"]
        last = p.end
    return "".join(parts) + text[last:]
