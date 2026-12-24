"""외부 AI로 보내는 글에서 개인정보를 가리고, 답에서는 원래 값으로 되돌린다 (#257).

서비스가 엉뚱한 답을 하지 않도록 확실한 것만 가린다. 건강 정보, 지역, 일정, 그냥 부른 이름은 가리지
않는다. 원래 값은 요청을 처리하는 동안 메모리에만 있고 로그에 남기지 않는다.
가리는 것과 가리지 않는 것: docs/policy/reply-model-data.md
"""

import re
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import Any

import pydantic

from app.tips.pii import find_pii

_LABELS = {
    "rrn": "주민등록번호",
    "phone": "전화번호",
    "email": "이메일",
    # 계좌번호와 모양이 같은 면허번호, 운송장 번호도 걸리므로 넓게 부른다
    "account": "번호",
    "address": "주소",
}

_SURNAMES = (
    "김이박최정강조윤장임한오서신권황안송류유홍전고문양손배백허남심노하곽성차주우구민진지엄채원"
    "천방공현함변염여추도소석선설마길연위표명기반라왕금옥육인맹제모탁국어은편용"
)
_SPOKEN = r"[공영일이삼사오육륙칠팔구]"

# (표시 이름, 패턴). 묶음(group 1)이 있으면 그 부분만 가린다. 겹치면 먼저 시작한 것, 긴 것을 쓴다
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("카드번호", re.compile(r"(?<![\d-])\d{4}([ -]?)\d{4}\1\d{4}\1\d{4}(?![\d-])")),
    (
        "전화번호",
        # 말한 그대로 적힌 번호(공일공 일이삼사 오육칠팔), 국제번호, 일본 휴대폰, 미국 번호
        re.compile(
            rf"[공영]일[공영](?:[ -]*{_SPOKEN}){{8}}(?![가-힣]*[십백천만])"
            r"|(?<![\d+])\+\d{1,3}[ .-]?\(?\d{1,4}\)?(?:[ .-]?\d{2,4}){2,3}(?!\d)"
            r"|(?<![\d-])0[789]0-\d{4}-\d{4}(?![\d-])"
            r"|(?<![\d(-])(?:\([2-9]\d{2}\) ?|[2-9]\d{2}-)\d{3}-\d{4}(?![\d-])"
        ),
    ),
    ("여권번호", re.compile(r"(?<![A-Za-z0-9])[MSRODG](?:\d{8}|\d{3}[A-Z]\d{4})(?![A-Za-z0-9])")),
    (
        "주소",
        # 시·군·구가 앞에 있는 도로명 주소. 도로명만으로는 "실제로 10" 같은 말과 가를 수 없다
        re.compile(
            r"(?:[가-힣]{2,4}(?:시|도)\s+)?(?:[가-힣]{2,4}[시군구]|[중동서남북]구)\s+"
            r"(?:[가-힣]{1,5}[읍면동]\s+)?[가-힣][가-힣0-9]*(?:로|길)\s?\d{1,4}(?:-\d{1,4})?"
            r"(?![\d-]|\s?(?:분|초|시|일|주|개|달|년|번|회|명|원|도|%))"
        ),
    ),
    (
        "비밀번호",
        re.compile(
            r"(?:비밀\s?번호|비번|패스워드|암호|暗証番号|パスワード|\b(?:password|passcode)\b)"
            r"\s*(?:는|은|가|이|は|is|[::=])?\s*"
            r"((?=[^\s가-힣]*\d)[A-Za-z0-9!@#$%^&*_-]{4,})(?!\s?(?:년|원|개|일|번|자리))",
            re.IGNORECASE,
        ),
    ),
    (
        "이름",
        # 스스로 밝힌 성과 두 글자 이름, 영어 이름만. "민수한테"의 민수는 가리지 않는다
        re.compile(
            rf"(?:내|제|본인|나의|저의)\s?(?:이름|성함)[은이]?\s*([{_SURNAMES}][가-힣]{{2}})"
            r"(?=\s?(?:이?야|이?에요|예요|입니다|이?라고|이고|고[ ,])|\s*(?:$|[.,!\n]))"
        ),
    ),
    ("이름", re.compile(r"\b[Mm]y name is ([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b")),
]

_KINDS = sorted({*_LABELS.values(), *(kind for kind, _ in _PATTERNS)}, key=len, reverse=True)
_TOKEN = re.compile(rf"\[\s*({'|'.join(_KINDS)})\s*(\d+)\s*\]")
# 조각 끝에 걸친 표시를 기다리는 최대 길이. 넘으면 표시가 아니다
_TOKEN_MAX = 16

_NOTICE = (
    "[주민등록번호1], [전화번호1]처럼 대괄호와 숫자로 된 표시는 가린 값이다. 그 값을 말하거나 "
    "옮겨 적을 때는 표시를 대괄호까지 글자 그대로 쓴다. 번역하거나 바꾸지 않고, 가렸다는 말도 "
    "하지 않는다."
)


def _find(text: str) -> list[tuple[int, int, str]]:
    """가릴 곳을 글 순서대로, 겹치지 않게."""
    spans: list[tuple[int, int, str]] = []
    for p in find_pii(text):
        # 도로명만 있는 주소는 _PATTERNS가 더 좁게 본다
        if p.type == "address" and not text[p.start : p.end].endswith(("번지", "호")):
            continue
        spans.append((p.start, p.end, _LABELS[p.type]))
    for kind, pattern in _PATTERNS:
        group = 1 if kind in ("비밀번호", "이름") else 0
        spans += [(*m.span(group), kind) for m in pattern.finditer(text)]
    found: list[tuple[int, int, str]] = []
    for start, end, kind in sorted(spans, key=lambda s: (s[0], -s[1], s[2] == "번호")):
        if not found or start >= found[-1][1]:
            found.append((start, end, kind))
    return found


def redact(text: str) -> str:
    """되돌릴 필요가 없는 곳(검색 질의, 판단 모델)에 보낼 글. [전화번호]처럼 종류만 남긴다."""
    for start, end, kind in reversed(_find(text)):
        text = f"{text[:start]}[{kind}]{text[end:]}"
    return text


class Mask:
    """요청 하나의 개인정보 표. 같은 값은 같은 표시가 된다."""

    def __init__(self) -> None:
        self._tokens: dict[str, str] = {}  # 원래 값 -> 표시
        self._values: dict[str, str] = {}  # 표시 -> 원래 값
        self._counts: dict[str, int] = {}

    def hide(self, text: str) -> str:
        parts, last = [], 0
        for start, end, kind in _find(text):
            parts += [text[last:start], self._token(text[start:end], kind)]
            last = end
        return "".join(parts) + text[last:]

    def _token(self, value: str, kind: str) -> str:
        if value not in self._tokens:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            token = f"[{kind}{self._counts[kind]}]"
            self._tokens[value], self._values[token] = token, value
        return self._tokens[value]

    def notice(self, system: str) -> str:
        """가린 것이 있을 때만 지시를 앞에 붙인다. 없으면 요청이 전과 똑같다."""
        return f"{_NOTICE}\n\n{system}" if self._values else system

    def show(self, text: str) -> str:
        if not self._values:
            return text
        # 모델이 지어낸 표시는 괄호와 숫자를 떼고 종류만 남긴다
        return _TOKEN.sub(lambda m: self._values.get(f"[{m[1]}{int(m[2])}]", m[1]), text)

    def show_in[T](self, value: T) -> T:
        """구조화 출력 안의 모든 글을 되돌린다."""
        return self._walk(value) if self._values else value

    def _walk(self, value: Any) -> Any:
        if isinstance(value, str):
            # Enum 값은 글이 아니다
            return self.show(value) if type(value) is str else value
        if isinstance(value, pydantic.BaseModel):
            old = {name: getattr(value, name) for name in value.model_fields_set}
            return value.model_copy(update={name: self._walk(v) for name, v in old.items()})
        if isinstance(value, list):
            return [self._walk(v) for v in value]
        if isinstance(value, dict):
            return {k: self._walk(v) for k, v in value.items()}
        return value

    def _split(self, text: str) -> tuple[str, str]:
        """(지금 내보낼 글, 표시가 잘렸을 수 있어 남겨 둘 글)"""
        at = text.rfind("[")
        if not self._values or at < 0 or "]" in text[at:] or len(text) - at > _TOKEN_MAX:
            return self.show(text), ""
        return self.show(text[:at]), text[at:]

    def show_stream(self, chunks: Iterable[str]) -> Iterator[str]:
        rest = ""
        for chunk in chunks:
            text, rest = self._split(rest + chunk)
            if text:
                yield text
        if rest:
            yield rest

    async def show_astream(self, chunks: AsyncIterator[str]) -> AsyncIterator[str]:
        rest = ""
        async for chunk in chunks:
            text, rest = self._split(rest + chunk)
            if text:
                yield text
        if rest:
            yield rest
