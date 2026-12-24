"""말로 시킬 수 있는 일의 묶음 (#237). ACTION_GROUPS로 켠 묶음만 모델에 알리고 명령으로 낸다.

server의 계약(docs/spec/ai-action.md)에 있는 이름과 값이다. 남에게 보이거나 전달되는 일은 server가
늘 먼저 묻지만, 묻는 것도 시키지 않은 일이라 모델이 낸 것을 asked_for로 한 번 더 거른다.
"""

import re
from collections.abc import Set
from typing import NamedTuple

from app.actions.orders import (
    asks_now,
    asks_to_share,
    may_be_order,
    only_duty,
    to_parent,
)
from app.actions.results import MoreKind, plain
from app.config import ActionGroup
from app.life import CAN_CHANGE

type Groups = Set[ActionGroup]
NO_GROUPS: Groups = frozenset()


class _Group(NamedTuple):
    # 답변 모델에 알리는 이름
    name: str
    # 빠른 판단에 알리는 이름
    english: str
    # 종류와, 모델에 주는 설명
    kinds: dict[MoreKind, str]


GROUPS: dict[ActionGroup, _Group] = {
    "tip": _Group(
        "노하우",
        "tips shared with every user",
        {
            "ADD_TIP": "모든 사용자에게 공개하는 노하우 올리기. 노하우나 팁으로 올려 달라고 할 "
            "때만. 가족에게만 보일 것은 아니다",
            "UPDATE_TIP": "내가 올린 노하우 고치기",
            "DELETE_TIP": "내가 올린 노하우 지우기",
            "SAVE_TIP": "다른 사람의 노하우를 저장해 두기",
            "UNSAVE_TIP": "저장해 둔 노하우를 저장 목록에서 빼기",
        },
    ),
    "recipe": _Group(
        "가족 레시피",
        "family recipes and family tips",
        {
            "ADD_FAMILY_RECIPE": "가족과 나누는 레시피나 가족 팁 올리기",
            "UPDATE_FAMILY_RECIPE": "올린 가족 레시피나 가족 팁 고치기",
            "DELETE_FAMILY_RECIPE": "올린 가족 레시피나 가족 팁 지우기",
        },
    ),
    "guide": _Group(
        "생활 가이드",
        "life guides",
        {
            "ADD_GUIDE": "생활 가이드 만들기. '가이드'를 만들어 달라고 할 때만. 방법을 알려 달라는 "
            "말은 아니다",
            "DELETE_GUIDE": "생활 가이드 지우기",
            "CHECK_GUIDE_ITEM": "생활 가이드의 준비물이나 단계를 했다고 표시하기. 이번 말에 "
            "'가이드'가 있을 때만. title은 가이드 이름, item은 항목이다",
        },
    ),
    "bill": _Group(
        "고정 지출",
        "monthly bills",
        {
            "ADD_BILL": "매달 내는 돈(월세, 관리비, 구독료) 추가",
            "UPDATE_BILL": "고정 지출의 이름, 금액, 내는 날 고치기",
            "PAY_BILL": "매달 내는 돈을 이번 달에 냈다고 알리거나 냈다고 표시하기 (월세 냈어)",
            "DELETE_BILL": "고정 지출 지우기",
        },
    ),
    "parent": _Group(
        "부모님께 보내는 질문과 답장",
        "questions and answers sent to the user's parents",
        {
            "ASK_PARENT": "실제 부모님께 물어보거나 전해 달라고 하기 (엄마한테 물어봐 줘). 너에게 "
            "묻는 말은 아니다",
            "ANSWER_PARENT": "부모님이 보낸 질문에 답장하기. title은 그 질문을 말했을 때만 쓴다",
        },
    ),
    "post": _Group(
        "가족 소식",
        "posts to the family feed",
        {
            "ADD_POST": "가족이 보는 소식에 글 올리기. title은 쓰지 않는다",
            "UPDATE_POST": "올린 소식 고치기. title은 지금 글의 일부, body는 새 글 전체다",
            "DELETE_POST": "올린 소식 지우기. title은 글의 일부다",
        },
    ),
    "edit": _Group(
        "할 일의 이름과 반복, 살 것과 집에 있는 것의 이름과 수량",
        "names, repeats, and amounts of to-dos and items",
        {
            "UPDATE_TASK": "할 일의 이름이나 반복 고치기. 날짜를 미루는 것은 POSTPONE_TASK다",
            "UPDATE_SHOPPING": "살 것의 이름이나 수량 고치기. quantity는 바꿀 수량이다",
            "UPDATE_PANTRY": "집에 있는 것의 이름이나 수량 고치기. quantity는 바꿀 수량이다",
        },
    ),
}
_GROUP_OF = {kind: name for name, group in GROUPS.items() for kind in group.kinds}


def kinds_of(groups: Groups) -> tuple[MoreKind, ...]:
    """켠 묶음의 종류. 켠 순서와 관계없이 늘 같은 차례다."""
    return tuple(k for name, group in GROUPS.items() if name in groups for k in group.kinds)


def kind_lines(groups: Groups) -> str:
    if not groups:
        return ""
    lines = "".join(
        f"- {kind}: {what}\n"
        for name, group in GROUPS.items()
        if name in groups
        for kind, what in group.kinds.items()
    )
    return lines + (
        "노하우, 레시피, 소식, 부모님께 보내는 글은 다른 사람이 읽는다. 올리거나 보내 달라고 "
        "분명히 시켰을 때만 낸다. 어떻게 올리는지 묻거나, 올릴까 고민하거나, 요리와 살림 이야기를 "
        "하거나, 이미 올렸다고 말하면 내지 않는다.\n"
    )


_TEXT_GROUPS = frozenset({"tip", "recipe", "parent", "post"})


def slot_lines(groups: Groups) -> str:
    """켠 묶음이 더 쓰는 slot의 설명."""
    lines = []
    if groups & _TEXT_GROUPS:
        lines.append(
            "body: 올리거나 보낼 글. 사용자가 한 말을 말한 차례대로 낱말까지 그대로 옮긴다. "
            "'음', '그' 같은 군더더기와 '노하우로 올려 줘' 같은 시킨 말만 빼고, 말끝만 글이나 "
            "물음에 맞게 다듬는다. 요약하거나 순서를 바꾸거나 하지 않은 말을 더하지 않는다. "
            "'방금 말한 거'처럼 가리키면 <앞대화>에서 사용자가 한 말을 옮긴다. AI가 한 말은 옮기지 "
            "않는다. 무엇을 쓸지 말하지 않았으면 넣지 않는다. 제목을 말하지 않았으면 title은 "
            "사용자가 말한 낱말만으로 짧게 짓는다"
        )
    if "recipe" in groups:
        lines.append("ingredient: 재료 하나의 이름. value는 말한 분량이다. 재료마다 하나씩 낸다")
        lines.append("step: 만드는 순서 하나. 말한 차례대로 하나씩 내고 body처럼 그대로 옮긴다")
    if "guide" in groups:
        lines.append("item: 생활 가이드에서 표시할 항목")
    if "parent" in groups:
        lines.append("person: 받을 사람을 부른 말 (엄마)")
    if "bill" in groups:
        lines.append("amount: 매달 내는 금액 (50만 원). 고칠 때는 새 금액")
        lines.append("dayOfMonth: 매달 내는 날 (25일). 고칠 때는 새 날")
    return "".join(f"- {line}\n" for line in lines)


_SLOTS: dict[ActionGroup, tuple[str, ...]] = {
    "tip": ("body",),
    "recipe": ("body", "ingredient", "step"),
    "guide": ("item",),
    "bill": ("amount", "dayOfMonth"),
    "parent": ("body", "person"),
    "post": ("body",),
}


def slots_of(groups: Groups) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(s for name, slots in _SLOTS.items() if name in groups for s in slots)
    )


def may_be_more(message: str, groups: Groups) -> bool:
    """늘 쓰는 규칙이 놓치는, 켠 묶음의 일을 시킨 말인지."""
    return bool(groups) and (asks_to_share(message) or ("parent" in groups and to_parent(message)))


# 어디에 올리거나 무엇을 지우라는 말인지 알 수 있는 이름. 없으면 시키지 않은 것으로 본다
_NAMED: dict[ActionGroup, re.Pattern[str]] = {
    "tip": re.compile(r"노하우|팁|비결|\btips?\b|ノウハウ|コツ|裏技|裏ワザ"),
    "recipe": re.compile(r"레시피|비법|팁|\brecipes?\b|\btips?\b|レシピ|コツ"),
    "guide": re.compile(r"가이드|\bguides?\b|ガイド"),
    "post": re.compile(
        r"소식|게시[글물]|피드|가족\S{0,4}\s.{0,200}?올려|\bpost\b|\bfeed\b|近況|投稿|フィード"
    ),
}
# 고치거나 지우거나 냈다는 말. 이 말이 없으면 모델이 종류를 잘못 고른 것이다
_CUES = {
    "UPDATE": re.compile(
        r"바꿔|바꾸|바꿀|고쳐|고치|고칠|수정|변경|늘려|줄여|로\s?해|\b(?:change|update|edit|rename|make|fix)\b"
        r"|変え|変更|直し|修正|にして"
    ),
    "DELETE": re.compile(
        r"지워|지우|지울|삭제|없애|내려|빼|취소|\b(?:delete|remove|take|cancel)\b|消し|消す|削除|外し"
    ),
    "PAY": re.compile(r"냈|납부|결제|이체|입금|송금|완료|처리|표시|체크|\bpa(?:id|y)\b|払|振り込"),
}
_BILL = re.compile(
    r"고정\s?(?:지출|비)|매[달월]|달마다|한\s?달에|월세|관리비|구독|요금|보험|공과금|통신비|\d\s?만|원"
    r"|\b(?:monthly|month|bills?|rent|subscription|won)\b|固定費|毎月|家賃|料金|ウォン"
)
# 가족에게만 보일 것. 모든 사용자에게 공개하지 않는다
_FAMILY_ONLY = re.compile(
    r"가족(?:들)?(?:한테|에게|끼리|만|\s*(?:팁|노하우|레시피|비법))|우리끼리"
    r"|\b(?:to|with|for) (?:(?:my|our|the) )?family\b|\bfamily (?:tip|recipe)"
    r"|家族(?:に|だけ|の(?:コツ|レシピ))"
)


def for_family(message: str) -> bool:
    return _FAMILY_ONLY.search(plain(message)) is not None


# 남에게 보이는 일을 확인하려고 묻는 글
_SHARED_ASK = re.compile(r"올릴까요|고칠까요|보낼까요|전할까요|내용: |바꿀 값: |되돌릴 수 없")


def asks_shared(pending: str | None) -> bool:
    """물어본 일이 남에게 보이는 일인지. 분명한 "응"만 확인으로 본다."""
    return pending is not None and _SHARED_ASK.search(pending) is not None


def asked_for(kind: str, message: str, pending: str | None = None) -> bool:
    """켜서 더한 종류를 이번 말이 분명히 시켰는지. 모델이 명령을 내도 아니면 버린다.

    올릴지 물어본 뒤의 "아니 제목은 얼룩 빼기로 해서 올려줘"는 pending이 무엇인지 알려 준다.
    """
    group = _GROUP_OF.get(kind)  # type: ignore[call-overload]
    if group is None:
        return True
    if group == "parent":
        again = pending is not None and "보낼까요" in pending and asks_to_share(message)
        return to_parent(message) or again
    said = plain(message)
    if (cue := _CUES.get(kind.partition("_")[0])) and not cue.search(said):
        return False
    if kind == "PAY_BILL":
        return may_be_order(message) and not only_duty(message)  # 냈다고 알리는 말도 받는다
    if kind == "ADD_BILL" and not _BILL.search(said):
        return False
    if (names := _NAMED.get(group)) is None:
        return asks_now(message)
    if kind == "CHECK_GUIDE_ITEM":
        return asks_now(message) and names.search(said) is not None
    named = names.search(plain(f"{message}\n{pending or ''}")) is not None
    return named and asks_to_share(message)


def can_change_rule(groups: Groups) -> str:
    """답변 모델에 알리는, 말로 바꿀 수 있는 것."""
    if not groups:
        return CAN_CHANGE
    names = ", ".join(group.name for name, group in GROUPS.items() if name in groups)
    return (
        f"{CAN_CHANGE} {names}도 시키면 앱에서 할 수 있다. 남에게 보이는 것은 앱이 내용을 보여 "
        "주고 확인을 받은 뒤에 올린다."
    )


def english_names(groups: Groups) -> str:
    return ", ".join(group.english for name, group in GROUPS.items() if name in groups)
