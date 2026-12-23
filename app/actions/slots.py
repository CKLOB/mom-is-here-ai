"""고치거나 미루라는 말에서 지금 때와 새 때를 가른다 (#225).

실제 모델은 "내일 치과 4시로"의 4시를 지금 시각 칸에 넣거나 두 칸에 다 넣는다. 그래서 모델이 고른
칸보다 말에 붙은 "~로", "말고", "~の" 같은 표시를 먼저 믿는다. 표시도 없고 모델도 두 칸에 넣었으면
새 때를 모두 비운다. server가 값이 없다고 답하고 사용자에게 다시 묻는다.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

type Slot = Literal["old", "new"]


class Spoken(NamedTuple):
    text: str
    # 모델이 문맥으로 계산한 값
    guess: str | None
    slot: Slot


@dataclass
class _Item:
    text: str
    guess: str | None
    slots: set[Slot] = field(default_factory=set)
    role: Slot | None = None


class Split(NamedTuple):
    date: Spoken | None = None
    new_date: Spoken | None = None
    time: Spoken | None = None
    new_time: Spoken | None = None
    # 새 때가 어느 것인지 갈려 비웠다
    unclear: bool = False


# "돌릴게", "할래"처럼 ㄹ 받침으로 끝나는 하겠다는 말. "빨래"는 아니다
_WILL = f"[{''.join(chr(c) for c in range(ord('갈'), ord('힣') + 1, 28))}]"
_NEW_AFTER = re.compile(
    r"\s*(?:반|쯤|정도)?\s*으?로(?![가-힣])"
    r"|\s*(?:만|쯤|정도|더|씩)?\s*(?:더\s*)?(?:미[루뤄룰]|늦[춰추출]|당[겨기길]|옮[겨기길]|연기|뒤로|앞으로)"
    rf"|\s*에?\s*(?:[가-힣]+\s+)?[가-힣]{{0,5}}(?!빨래){_WILL}(?:게|래)(?![가-힣])"
    r"|\s*에?\s*하자(?![가-힣])"
    r"|\s*(?:이?야|이?에요|예요|이?다)(?![가-힣])"
    r"|(?:に|へ)(?!\s*(?:ある|あった|予定|入って|なって))"
)
_NEW_BEFORE = re.compile(
    r"(?:말고|아니고|아니라|じゃなくて|ではなく)\s*$|\b(?:to|till|until|into)\s+$"
)
_OLD_AFTER = re.compile(
    r"\s*(?:말고|아니고|아니라)|에서|의\s|\s*(?:거|것|꺼|짜리)(?!로)"
    r"|\s*에\s*(?:있|하는|잡|예약|시작|가는)|의?\s*の|から|じゃなくて|ではなく|に(?:ある|あった)|'s\b"
)
_OLD_BEFORE = re.compile(r"\b(?:from|not|instead of)\s+(?:at\s+)?$")
_RANGE_AFTER = re.compile(r"\s*부터|から")
# 날짜와 시각이 붙은 말: "금요일 4시로", "金曜の五時に", "to friday at 4"
_JOIN = r"\s*(?:에|の|,|\bat\b|\bon\b)?\s*"
_PARTICLES = re.compile(r"^(?:to|at|on|from|by|until|till)\s+|(?<=.)(?:으로|로|에|に|へ|の)$")
_THAT_TIME = re.compile(r"(?:그|이)\s*(?:때|날|시간)|then|that (?:day|time)|その(?:時|日|とき)")


def _plain(text: str) -> str:
    # 빈칸을 하나로 모아 긴 빈칸에서 정규식이 느려지지 않게 한다
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def _bare(text: str) -> str:
    return _PARTICLES.sub("", _plain(text).strip())


def _pattern(text: str) -> str:
    """띄어쓰기가 달라도 찾는 패턴. "14시"에서 "4시"를 찾지 않는다."""
    letters = [re.escape(c) for c in _bare(text) if not c.isspace()]
    latin = r"(?<![a-z\d])" if letters and text.strip()[0].isascii() else ""
    return latin + r"\s*".join(letters) + (r"(?!\d)" if text.strip()[-1:].isdigit() else "")


def _find(text: str, message: str) -> str | None:
    """message에서 text가 나온 자리를 찾을 패턴. "저녁 8시"가 떨어져 있으면 끝 낱말로 찾는다."""
    for part in (text, text.split()[-1] if text.split() else ""):
        if _bare(part) and re.search(_pattern(part), message):
            return _pattern(part)
    return None


def _role(pattern: str, message: str, *, ranged: bool) -> Slot | None:
    roles: set[Slot] = set()
    for m in re.finditer(pattern, message):
        before, after = message[: m.start()], message[m.end() :]
        if _RANGE_AFTER.match(after):
            # "4시부터 5시로"는 새 시작과 끝, "3時から4時に"는 지금과 새 시각이다
            roles.add("new" if ranged and after.lstrip().startswith("부터") else "old")
        elif _OLD_AFTER.match(after) or _OLD_BEFORE.search(before):
            roles.add("old")
        elif _NEW_AFTER.match(after) or _NEW_BEFORE.search(before):
            roles.add("new")
    return "new" if "new" in roles else "old" if roles else None


def _items(spoken: list[Spoken], message: str, *, ranged: bool) -> list[tuple[str, _Item]]:
    """같은 말은 하나로 합친 것들과 그 자리. 이번 말에 없는 말은 새 때로 쓰지 않는다."""
    out: dict[str, _Item] = {}
    # 긴 말을 먼저 두어 "저녁 8시"와 "8시"를 하나로 본다
    for s in sorted(spoken, key=lambda s: -len(s.text)):
        pattern = _find(s.text, message)
        if pattern is None:
            if s.slot == "old":
                out.setdefault(f"(?!){re.escape(s.text)}", _Item(s.text, s.guess, {"old"}, "old"))
            continue
        same = next(
            (p for p, i in out.items() if re.search(_pattern(s.text), _plain(i.text))), None
        )
        item = out.setdefault(same or pattern, _Item(s.text, s.guess))
        item.slots.add(s.slot)
        item.guess = item.guess or s.guess
    for pattern, item in out.items():
        item.role = item.role or _role(pattern, message, ranged=ranged)
    return list(out.items())


def is_that_time(text: str) -> bool:
    """ "그때"처럼 앞에 말한 때를 가리키는 말인지."""
    return _THAT_TIME.search(_plain(text)) is not None


def split(message: str, dates: list[Spoken], times: list[Spoken], *, ranged: bool) -> Split:
    """말한 날짜와 시각을 지금 것과 새 것으로 나눈다. ranged는 끝 시각도 말했는지다."""
    message = _plain(message)
    on, at = (_items(s, message, ranged=ranged) for s in (dates, times))
    for d, day in on:
        for t, time in at:
            if not re.search(rf"(?:{d}){_JOIN}(?:{t})", message):
                continue
            if "new" in (day.role, time.role):
                day.role = time.role = "new"
            else:
                day.role = time.role = day.role or time.role
    items = [*on, *at]
    marked = any(i.role == "new" for _, i in items)
    unclear = False
    for group in (on, at):
        for _, item in group:
            if item.role:
                continue
            others = {i.role for _, i in group if i is not item}
            if "old" in others:
                item.role = "new"
            elif marked:
                # "내일 치과 4시로"의 내일은 지금 날짜다
                item.role = "old"
            elif len(item.slots) == 1:
                [item.role] = item.slots
            else:
                unclear = True
    picked: dict[tuple[bool, Slot], Spoken] = {}
    for is_date, group in ((True, on), (False, at)):
        for _, item in group:
            if item.role is None:
                continue
            if (is_date, item.role) in picked:
                unclear = unclear or item.role == "new"
                continue
            picked[is_date, item.role] = Spoken(item.text, item.guess, item.role)
    if unclear:
        picked.pop((True, "new"), None)
        picked.pop((False, "new"), None)
    return Split(
        picked.get((True, "old")),
        picked.get((True, "new")),
        picked.get((False, "old")),
        picked.get((False, "new")),
        unclear,
    )
