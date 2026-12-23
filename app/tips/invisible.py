"""화면에 보이지 않는 문자 (#155). 규칙을 피하려고 낱말이나 숫자 사이에 끼운 것을 걷어 낸다."""

import re
import unicodedata

# 제어·서식 문자(Cc·Cf)가 아닌데 보이지 않는 문자. 유니코드 Default_Ignorable_Code_Point 중
# Cf가 아닌 것과, 그 속성은 없지만 빈칸으로 보이는 점자 공백·음표·거란 문자 채움이다
_INVISIBLE = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2065\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\ufff0-\ufff8\U00016fe4\U0001d159\U000e0000-\U000e0fff]"
)
# 그중 빈칸처럼 보이는 문자: 한글 채움(NFKC로 바뀌는 꼴 포함), 점자 공백, 거란 문자 채움, 빈 음표
_BLANK = frozenset("\u115f\u1160\u2800\u3164\uffa0\U00016fe4\U0001d159")


def _is_invisible(ch: str) -> bool:
    """줄바꿈과 공백은 보이는 간격이라 뺀다."""
    if ch.isspace():
        return False
    return unicodedata.category(ch) in ("Cc", "Cf") or _INVISIBLE.match(ch) is not None


def replace_invisible(text: str, blank: str) -> tuple[str, list[int]]:
    """폭 없는 문자는 지우고 빈칸처럼 보이는 문자는 blank("" 또는 " ")로 바꾼다.

    바꾼 글과, 그 글의 각 글자가 text에서 있던 위치를 돌려준다.
    """
    kept = [
        (blank if ch in _BLANK else ch, i)
        for i, ch in enumerate(text)
        if not _is_invisible(ch) or (blank and ch in _BLANK)
    ]
    return "".join(ch for ch, _ in kept), [i for _, i in kept]
