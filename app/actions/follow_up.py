"""앞말에 이어진 말을 명령으로 풀 수 있게 한다 (#235).

server는 하지 못한 일(INVALID)을 저장하지 않고, plan은 상태가 없다. 그래서 대화에서 AI가 마지막에 한
고정 질문(app.actions.results)을 찾아 앞에서 시킨 말과 이번 말을 합친다. 채팅, 음성 메시지, 통화가
모두 대화를 넘기므로 계약은 그대로다.

합치는 것은 이번 말이 답이 분명할 때만이다. 시키지 않은 추가가 놓친 답보다 나쁘다.

ponytail: 낱말 규칙이라 "세 시에 친구랑"처럼 다른 말이 붙은 답은 합치지 않는다. 자주 놓치면
evals/action_plan.py의 "이어 말하기" 문항과 함께 _FILLER를 넓힌다.
"""

import re
from collections.abc import Sequence
from typing import NamedTuple

from app.actions.orders import (
    adds,
    hesitates,
    is_clear_order,
    is_small_talk,
    may_be_order,
    tells_news,
)
from app.actions.results import ActionKind, asked_question, mentions, plain, without_question
from app.actions.when import clock, without_when
from app.chat.schemas import ChatTurn

_ADD_KINDS: tuple[ActionKind, ...] = ("ADD_EVENT", "ADD_TASK", "ADD_SHOPPING", "ADD_PANTRY")
# 물은 것마다 합친 말이 만들 수 있는 명령. 앞말에 있던 다른 명령은 이미 했다
_KINDS: dict[str, tuple[ActionKind, ...]] = {
    **{k: (k,) for k in _ADD_KINDS},
    "date": ("ADD_EVENT",),
    "time": ("ADD_EVENT",),
    "postpone": ("POSTPONE_TASK", "UPDATE_EVENT"),
    "change": ("UPDATE_EVENT", "POSTPONE_TASK"),
    "name": (
        "UPDATE_EVENT",
        "DELETE_EVENT",
        "COMPLETE_TASK",
        "POSTPONE_TASK",
        "DELETE_TASK",
        "CHECK_SHOPPING",
        "DELETE_SHOPPING",
        "DELETE_PANTRY",
    ),
}
# 합친 말의 상한. PlanRequest.message와 같다
_MAX_LENGTH = 2000


class FollowUp(NamedTuple):
    # 모델과 코드가 볼 이번 말과 그 앞의 대화
    message: str
    history: list[ChatTurn]
    kinds: tuple[ActionKind, ...]
    # 앞 답에서 이미 했다고 말한 글. 여기 있는 이름의 명령은 다시 하지 않는다
    done: str
    # 합치기 전의 이번 말
    said: str
    # 이름을 말했는지. 이름은 said에서만 고른다. 아니면 때를 말한 것이고 명령은 하나다
    named: bool
    # said의 때가 옮길 때인지
    moves: bool
    # 모델에 주는 설명
    note: str


# 때를 답하는 말에 붙는 말. 이것 말고 다른 말이 남으면 딴 이야기일 수 있다
_FILLER = re.compile(
    r"(?>(?:음+|흠+|어+|아+|응+|네+|예|그래|그럼|그러면|그냥|아마|한|좀|쯤|정도|경|부터|까지"
    r"|(?:으로|로|에)(?:요)?|이?요|이?야|이에요|예요|입니다"
    r"|(?:넣어|추가해|등록해|잡아|적어|바꿔|옮겨|미뤄|부탁해|해)(?:줘|주세요|줄래|요)?"
    r"|줘|주세요|하자|할게|할래"
    r"|(?:um+|uh+|yes|yeah|ok(?:ay)?|at|on|around|about|by|to|for|maybe|like|please|the|in|make it"
    r"|let's do|let's say|it's|ish)\b"
    r"|うん|はい|えっと|くらい|ぐらい|ごろ|頃|に|の|で|から|まで|です|だよ|だ|ね|よ|かな|お願い(?:します)?|して)"
    r"[\s,、.。!~]*|[\s,、.。!~]+)*"
)
_NOT_NAMES = re.compile(
    r"(?:나|너|저|우리|걔|얘|그거|그것|이거|이것|엄마|아빠|친구|언니|오빠|누나|형|동생|남편|아내|애들|그래|그날|아직"
    r"|me|you|i|we|him|her|them|that|this|it|私|僕|俺|君|それ|これ|今|で)$"
)
_AND = r"(?:그리고|또|아\s*맞다|and|also|plus|あと|それと|それから)(?![가-힣a-z])"
_WELL = r"(?:(?:음+|아+|어+|참|응|um+|oh)[\s,、.]+)*"
# "계란도", "그리고 계란이랑 두부". 물건을 셋 넘게 풀어 말한 긴 말은 규칙과 모델이 그냥 본다
_MORE = (
    re.compile(
        rf"{_WELL}(?P<and>{_AND}[\s,]*)?(?P<items>(?:\S{{1,12}}?(?:이랑|랑|하고|도|,)\s*){{1,5}}\S{{0,12}})[\s.!~]*"
    ),
    re.compile(rf"{_WELL}(?P<and>{_AND}[\s,、]*)(?P<items>\S{{1,15}}(?:\s\S{{1,15}})?)[\s.!~]*"),
    re.compile(rf"{_WELL}(?P<items>[a-z]+(?: [a-z]+)?)(?:,? too| as well)[\s.!]*"),
    re.compile(rf"{_WELL}(?P<and>{_AND}[\s,、]*)?(?P<items>[^\s。、]{{1,12}})も[\s。!]*"),
)
_ITEM_END = re.compile(r"(?:이랑|랑|하고|도|,)$")
_NO_NAME = re.compile(
    r"(?:몰라|모르\S*|없어\S*|없는\S*|아무\s?거나|나중에\S*|다음에|비밀"
    r"|nothing|anything|none|later|not sure"
    r"|何でも|なんでも|特にない|ない|あとで)[\s.!。~]*$"
)
# 이름이 아니라 말이 끝나는 모양. "고등어"처럼 이름일 수도 있어 낱말이 여럿일 때만 본다
_SENTENCE_END = re.compile(r"[가-힣](?:다|네|지|죠|까|어|아|해|워|요|냐|래|자|대)[\s.!~]*$")


def _is_when(message: str, order: str, asked: str) -> bool:
    """날짜나 시각만 말했는지. 앞말에 있던 이름과 붙임말은 있어도 된다."""
    text = plain(message)
    if text.rstrip().endswith("?"):
        return False
    rest = without_when(message)
    heard = rest != text
    if not heard and asked == "time":
        # "three", "3"
        bare = _FILLER.sub("", text, count=1).strip(" .!。")
        return clock(bare) is not None and len(bare) <= 10
    words = [w for w in rest.split() if len(w) < 2 or not mentions(w, order)]
    return heard and _FILLER.fullmatch(" ".join(words)) is not None


def _is_name(message: str) -> bool:
    """이름만 답했을 수 있는 말인지. 맞는지는 모델이 한 번 더 본다."""
    text = plain(message).strip()
    if text.endswith("?") or len(text) > 60 or is_small_talk(message):
        return False
    if _NO_NAME.match(text):
        return False
    if hesitates(message) or tells_news(message) and not is_clear_order(message):
        return False
    listed = re.search(r"(?:랑|하고|,)\s", text) is not None or is_clear_order(message)
    return listed or len(text.split()) < 2 or not _SENTENCE_END.search(text)


def _goes_on(message: str) -> bool:
    """물건만 더 말했는지."""
    text = plain(message).strip()
    if len(text) > 60:  # 물건 몇 개보다 길다. 긴 입력에서 _MORE가 느려지는 것도 막는다
        return False
    m = next((m for p in _MORE if (m := p.fullmatch(text))), None)
    if m is None or tells_news(message) or hesitates(message):
        return False
    items = [_ITEM_END.sub("", w) for w in m["items"].split()]
    last = m["items"].split()[-1]
    if not _ITEM_END.search(last) and len(items) > 1 and _SENTENCE_END.search(last):
        return False
    return not is_small_talk(m["items"]) and all(
        i and not _NOT_NAMES.match(i) and without_when(i).strip() == i for i in items
    )


def _answer(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """AI가 빠진 것을 물은 바로 다음 말이 그 답이면 앞에서 시킨 말과 합친 것."""
    if len(history) < 2 or [t.role for t in history[-2:]] != ["user", "assistant"]:
        return None
    told = history[-1].content
    if (asked := asked_question(told)) is None:
        return None
    # 날짜를 묻고 다시 시각을 물었으면 처음 시킨 말까지 거슬러 간다
    first = _answer(history[-2].content, history[:-2])
    order = first.message if first else history[-2].content
    named = asked == "name" or asked in _ADD_KINDS
    if asked == "name" and not may_be_order(order):
        # 답변 모델도 평소에 할 수 있는 물음이다
        return None
    if not (_is_name(message) if named else _is_when(message, order, asked)):
        return None
    if len(joined := f"{order}\n{message}") > _MAX_LENGTH:
        return None
    return FollowUp(
        joined,
        first.history if first else list(history[:-2]),
        _KINDS[asked],
        " ".join(filter(None, [first.done if first else "", without_question(told)])),
        message,
        named,
        asked in ("postpone", "change"),
        "<이번말>의 마지막 줄은 앞줄에서 시킨 일에 빠진 것을 AI가 묻고 받은 답이다. 앞줄과 합쳐 "
        "그 일만 낸다. 마지막 줄이 답이 아니라 딴 이야기면 commands는 빈 목록이다.",
    )


def _more(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """앞에서 넣으라고 시킨 데 이어 물건만 더 말했으면 그 뜻을 모델에 알린다."""
    turns = list(history)
    while turns and turns[-1].role == "assistant":
        # 다른 것을 물었으면 그 답이다: "누구랑 가?" "엄마랑"
        if plain(turns.pop().content).rstrip().endswith("?"):
            return None
    if not turns or not _goes_on(message):
        return None
    if not adds(turns[-1].content) and _more(turns[-1].content, turns[:-1]) is None:
        return None
    return FollowUp(
        message,
        list(history),
        _ADD_KINDS,
        "",
        message,
        True,
        False,
        "<이번말>은 사용자가 앞에서 넣으라고 시킨 데 이어 더 말한 것이다. 앞에서 시킨 것과 같은 "
        "kind로 <이번말>에 있는 것만 낸다. 넣으라는 뜻이 아니면 commands는 빈 목록이다.",
    )


def follow_up(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """이번 말이 앞에서 시킨 말에 이어진 것이면 함께 풀 말. 아니면 None이다."""
    return _answer(message, history) or _more(message, history)


def is_asking(history: Sequence[ChatTurn]) -> bool:
    """AI가 빠진 것을 묻고 답을 기다리는지."""
    return bool(history and history[-1].role == "assistant" and asked_question(history[-1].content))
