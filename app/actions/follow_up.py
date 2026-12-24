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

from app.actions.corrected import Waiting, asked_again
from app.actions.orders import (
    adds,
    hesitates,
    is_clear_order,
    is_small_talk,
    list_order,
    may_be_order,
    only_duty,
    only_reported,
    tells_news,
)
from app.actions.results import ActionKind, asked_question, mentions, plain, without_question
from app.actions.said import month_day, won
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
        "UPDATE_TIP",
        "DELETE_TIP",
        "SAVE_TIP",
        "UNSAVE_TIP",
        "UPDATE_FAMILY_RECIPE",
        "DELETE_FAMILY_RECIPE",
        "DELETE_GUIDE",
        "CHECK_GUIDE_ITEM",
        "UPDATE_BILL",
        "PAY_BILL",
        "DELETE_BILL",
        "UPDATE_POST",
        "DELETE_POST",
        "UPDATE_TASK",
        "UPDATE_SHOPPING",
        "UPDATE_PANTRY",
    ),
    "body": ("ADD_TIP", "ADD_FAMILY_RECIPE", "ADD_POST"),
    "recipe": ("ADD_FAMILY_RECIPE",),
    "letter": ("ASK_PARENT", "ANSWER_PARENT", "SEND_SMS"),
    "rewrite": ("UPDATE_TIP", "UPDATE_FAMILY_RECIPE", "UPDATE_POST"),
    "title": ("ADD_TIP", "ADD_FAMILY_RECIPE"),
    "ADD_GUIDE": ("ADD_GUIDE",),
    "ADD_BILL": ("ADD_BILL",),
    "amount": ("ADD_BILL",),
    "dayOfMonth": ("ADD_BILL",),
    "edit": ("UPDATE_BILL", "UPDATE_TASK", "UPDATE_SHOPPING", "UPDATE_PANTRY"),
    "alarm": ("SET_ALARM",),
    "half": ("SET_ALARM", "CANCEL_ALARM"),
    "who": ("SEND_SMS", "CALL_CONTACT"),
    "store": ("FILL_DELIVERY_CART",),
    "menu": ("FILL_DELIVERY_CART",),
    "place": ("OPEN_APP",),
    "query": ("OPEN_APP",),
}
# 이름을 물은 것
_NAMES = ("name", "title", *_ADD_KINDS, "ADD_GUIDE", "ADD_BILL")
# 폰에서 찾을 이름을 물은 것. 명령의 title이 아니다
_PHONE_NAMES = ("who", "store", "menu", "place", "query")
# 글을 물은 것. 답이 길고 무엇이든 될 수 있다
TEXTS = ("body", "recipe", "letter", "rewrite")
# 합친 말의 상한. PlanRequest.message와 같다
_MAX_LENGTH = 2000


class FollowUp(NamedTuple):
    # 모델이 볼 이번 말과 그 앞의 대화. 첫 줄은 처음 시킨 말이다
    message: str
    history: list[ChatTurn]
    # 코드가 이름과 때, 수량을 찾을 글. 앞에서 이미 한 일의 것을 새 일에 붙이지 않는다
    own: str
    # 이어서 또 말하면 앞줄로 쓸 말
    order: str
    kinds: tuple[ActionKind, ...]
    # 이미 한 일이 적힌 글. 여기 있는 이름은 items에 그대로 있을 때만 새로 시킨 것이다
    done: str
    items: list[str]
    # 합치기 전의 이번 말
    said: str
    # 이름을 말했는지. 이름은 said에서만 고른다. 아니면 때를 말한 것이고 명령은 하나다
    named: bool
    # said의 때가 옮길 때인지
    moves: bool
    # 모델에 주는 설명
    note: str
    # AI가 물은 것(app.actions.results의 키). 묻지 않았으면 빈 글자다
    asked: str = ""
    # 확인을 묻는 말에 고쳐 말해 되물은 것이면 그 일 (#252)
    again: Waiting | None = None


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


def is_when(message: str, order: str, asked: str) -> bool:
    """날짜나 시각만 말했는지. 앞말에 있던 이름과 붙임말은 있어도 된다."""
    text = plain(message)
    if text.rstrip().endswith("?"):
        return False
    rest = without_when(message)
    heard = rest != text
    if not heard and asked in ("time", "alarm"):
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


def _is_text(message: str) -> bool:
    """올리거나 보낼 글일 수 있는 말인지. 무엇이든 되므로 대답이 아닌 게 분명한 것만 뺀다."""
    text = plain(message).strip()
    return not (is_small_talk(message) or _NO_NAME.match(text) or list_order(message))


def _answers(message: str, order: str, asked: str) -> bool:
    """AI가 물은 것의 답일 수 있는 말인지."""
    if asked in TEXTS:
        return _is_text(message)
    if asked in ("amount", "dayOfMonth"):
        value = won(message) if asked == "amount" else month_day(message)
        return value is not None and len(message) <= 30 and not tells_news(message)
    if asked == "who" and plain(message).strip(" .!。") in ("엄마", "아빠", "mom", "dad"):
        return True  # 인사로 보는 말이지만 여기서는 받을 사람이다
    if asked in _NAMES or asked in _PHONE_NAMES or asked == "edit":
        return _is_name(message)
    return is_when(message, order, asked)


def _items(message: str) -> list[str]:
    """물건만 더 말했으면 그 물건들. 아니면 빈 목록이다."""
    text = plain(message).strip()
    if len(text) > 60:  # 물건 몇 개보다 길다. 긴 입력에서 _MORE가 느려지는 것도 막는다
        return []
    m = next((m for p in _MORE if (m := p.fullmatch(text))), None)
    if m is None or tells_news(message) or hesitates(message) or is_small_talk(m["items"]):
        return []
    if only_duty(message) or only_reported(message):
        return []
    words = m["items"].split()
    if not _ITEM_END.search(words[-1]) and len(words) > 1 and _SENTENCE_END.search(words[-1]):
        return []
    items = [""]
    for word in words:
        name = _ITEM_END.sub("", word)
        if not name or _NOT_NAMES.match(name) or without_when(name).strip() != name:
            return []
        items[-1] += name
        if name != word:  # "저지방 우유랑 두부"는 두 가지다
            items.append("")
    return [i for i in items if i]


def _answer(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """AI가 빠진 것을 물은 바로 다음 말이 그 답이면 앞에서 시킨 말과 합친 것."""
    if len(history) < 2 or [t.role for t in history[-2:]] != ["user", "assistant"]:
        return None
    told = history[-1].content
    if (asked := asked_question(told)) is None:
        return None
    # 날짜를 묻고 다시 시각을 물었으면 처음 시킨 말까지 거슬러 간다
    first = follow_up(history[-2].content, history[:-2])
    order = first.message if first else history[-2].content
    named = asked in _NAMES
    if asked in ("name", "edit") and not may_be_order(order):
        # 답변 모델도 평소에 할 수 있는 물음이다
        return None
    if not _answers(message, order, asked):
        return None
    before = history[-3].content if len(history) > 2 else ""
    again = asked_again(history[-2].content, before)
    if len(joined := f"{order}\n{message}") > _MAX_LENGTH * (2 if asked in TEXTS else 1):
        return None
    return FollowUp(
        joined,
        first.history if first else list(history[:-2]),
        f"{first.own}\n{message}" if first else joined,
        " ".join(joined.split()),
        _KINDS[asked],
        " ".join(filter(None, [first.done if first else "", without_question(told)])),
        first.items if first else [],
        message,
        named,
        asked in ("postpone", "change", "edit"),
        "<이번말>의 마지막 줄은 앞줄에서 시킨 일에 빠진 것을 AI가 묻고 받은 답이다. 앞줄과 합쳐 "
        "그 일만 낸다. 마지막 줄이 답이 아니라 딴 이야기면 commands는 빈 목록이다.",
        asked,
        again if again and again.kind in _KINDS[asked] else None,
    )


def _more(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """앞에서 넣으라고 시킨 데 이어 물건만 더 말했으면 그 뜻을 모델에 알린다."""
    turns = list(history)
    while turns and turns[-1].role == "assistant":
        # 다른 것을 물었으면 그 답이다: "누구랑 가?" "엄마랑"
        if plain(turns.pop().content).rstrip().endswith("?"):
            return None
    if not turns or not (items := _items(message)):
        return None
    last = turns.pop().content
    # "계란도" 뒤에 또 "두부도"라고 하면 처음 시킨 말까지 거슬러 간다
    first = follow_up(last, turns)
    if first and first.kinds[0] in _ADD_KINDS:
        order, before, done = first.order, first.history, f"{first.done} {first.order} {last}"
    elif adds(last):
        order, before, done = " ".join(last.split()), turns, last
    else:
        return None
    if len(joined := f"{order}\n{message}") > _MAX_LENGTH:
        return None
    return FollowUp(
        joined,
        before,
        message,
        order,
        _ADD_KINDS,
        done,
        items,
        message,
        True,
        False,
        "<이번말>의 첫 줄은 앞에서 시켜 이미 한 일이고, 마지막 줄은 그 뒤에 이어서 더 시킨 말이다. "
        "마지막 줄의 물건을 첫 줄과 같은 kind로 낸다. 마지막 줄이 딴 이야기면 commands는 빈 "
        "목록이다.",
    )


def follow_up(message: str, history: Sequence[ChatTurn]) -> FollowUp | None:
    """이번 말이 앞에서 시킨 말에 이어진 것이면 함께 풀 말. 아니면 None이다."""
    return _answer(message, history) or _more(message, history)


def is_asking(history: Sequence[ChatTurn]) -> bool:
    """AI가 빠진 것을 묻고 답을 기다리는지."""
    return bool(history and history[-1].role == "assistant" and asked_question(history[-1].content))
