"""말로 시킬 수 있는 일의 묶음 (#237). ACTION_GROUPS로 켠 묶음만 모델에 알리고 명령으로 낸다.

server의 계약(docs/spec/ai-action.md)에 있는 이름과 값이다. 남에게 보이거나 전달되는 일은 server가
늘 먼저 묻지만, 묻는 것도 시키지 않은 일이라 모델이 낸 것을 asked_for로 한 번 더 거른다.
"""

import re
from collections.abc import Iterable, Set
from typing import Literal, NamedTuple

from app.actions.device import asks_device, device_kind, says_sms
from app.actions.orders import (
    asks_now,
    asks_to_share,
    may_be_order,
    names_list,
    only_duty,
    to_parent,
)
from app.actions.results import DeviceKind, MoreKind, mentions, plain
from app.config import ActionGroup
from app.life import CAN_CHANGE

# "device"는 폰이 실행하는 일이다 (#238). 설정이 아니라 앱이 deviceCapabilities를 보냈을 때 켠다
type GroupName = ActionGroup | Literal["device"]
type Groups = Set[GroupName]
NO_GROUPS: Groups = frozenset()


def with_device(groups: Groups) -> Groups:
    """설정에서 켠 묶음에 폰의 일을 더한 것. 앱이 deviceCapabilities를 보냈을 때 쓴다.

    빈 목록이어도 켠다. 꺼 둔 일을 시키면 어디서 켜는지 server가 안내한다.
    """
    return groups | {"device"}


class _Group(NamedTuple):
    # 답변 모델에 알리는 이름
    name: str
    # 빠른 판단에 알리는 이름
    english: str
    # 종류와, 모델에 주는 설명
    kinds: dict[MoreKind | DeviceKind, str]


GROUPS: dict[GroupName, _Group] = {
    "tip": _Group(
        "노하우",
        "tips shared with every user",
        {
            "ADD_TIP": "모든 사용자에게 공개하는 노하우 올리기. 노하우나 팁으로 올려 달라고 할 "
            "때만. 가족에게만 보일 것은 아니다",
            "UPDATE_TIP": "내가 올린 노하우 고치기",
            "DELETE_TIP": "내가 올린 노하우 지우기",
            "SAVE_TIP": "노하우를 저장해 두기 (얼룩 빼기 노하우 저장해 줘). 할 일이 아니다",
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
            "UPDATE_TASK": "할 일의 이름이나 반복, 반복하는 요일과 시각 고치기. '수요일 "
            "토요일로'처럼 바꿀 요일은 repeat, 새 시각은 newTime이다. "
            "날짜를 미루는 것은 POSTPONE_TASK다",
            "UPDATE_SHOPPING": "살 것의 이름이나 수량 고치기. quantity는 바꿀 수량이다",
            "UPDATE_PANTRY": "집에 있는 것의 이름이나 수량 고치기. quantity는 바꿀 수량이다",
        },
    ),
    "device": _Group(
        "폰의 알람 맞추기, 문자 보내기, 전화 화면 열기, 지도·택시·기차·영상·쇼핑 앱 열기, 배달 앱 "
        "장바구니에 담기",
        "things the user's phone does: alarms, text messages, phone calls, opening a map, taxi, "
        "train, video, or shopping app, and filling a food delivery cart",
        {
            "SET_ALARM": "알람 맞추기. 깨워 달라거나 알람을 맞춰 달라고 할 때만. 때가 되면 알려 "
            "달라는 말은 ADD_TASK이고, 약속이나 예약을 넣어 달라는 말은 ADD_EVENT다. title은 알람 "
            "이름을 말했을 때만 쓴다",
            "CANCEL_ALARM": "맞춘 알람 지우기. 알람 시각을 바꿔 달라면 CANCEL_ALARM과 SET_ALARM을 "
            "차례로 낸다",
            "SEND_SMS": "문자 보내기. '문자', 'text', 'SMS'라고 말했을 때만. 그렇게 말했으면 "
            "엄마나 아빠에게 보내도 이것이다 (Text Dad that I got home). 그 말 없이 물어보거나 "
            "전해 달라는 말은 아니다",
            "CALL_CONTACT": "다른 사람에게 전화 걸기",
            "OPEN_APP": "다른 앱 열기. 길 찾기, 근처 찾기, 택시 부르기, 기차 예매, 영상이나 물건 "
            "찾기를 시켰을 때",
            "FILL_DELIVERY_CART": "배달 앱 장바구니에 메뉴 담기. 배달을 시켜 달라는 말도 이것이다. "
            "살 것의 목록에 적어 달라는 말은 ADD_SHOPPING이다",
        },
    ),
}
_GROUP_OF = {kind: name for name, group in GROUPS.items() for kind in group.kinds}


def kinds_of(groups: Groups) -> tuple[MoreKind | DeviceKind, ...]:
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
    if groups - {"device"}:
        lines += (
            "노하우, 레시피, 소식, 부모님께 보내는 글은 다른 사람이 읽는다. 올리거나 보내 달라고 "
            "분명히 시켰을 때만 낸다. 어떻게 올리는지 묻거나, 올릴까 고민하거나, 요리와 살림 "
            "이야기를 하거나, 이미 올렸다고 말하면 내지 않는다.\n"
        )
    if "device" in groups:
        lines += (
            "알람, 문자, 전화, 앱, 배달은 폰이 바로 한다. 해 달라고 분명히 시켰을 때만 낸다. "
            "이야기(알람 소리 싫어, 엄마한테 문자 왔어, 택시 탔어), 바람(치킨 먹고 싶다), 고민"
            "(문자 보낼까), 할 수 있는지 묻는 말(알람은 어떻게 맞춰?)이면 내지 않는다.\n"
        )
    return lines


_TEXT_GROUPS = frozenset({"tip", "recipe", "parent", "post", "device"})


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
        lines.append(
            "ingredient: 재료 하나. text는 이름만(양파), value는 말한 분량만(두 개) 쓴다. "
            "재료마다 하나씩 낸다"
        )
        lines.append("step: 만드는 순서 하나. 말한 차례대로 하나씩 내고 body처럼 그대로 옮긴다")
    if "guide" in groups:
        lines.append("item: 생활 가이드에서 표시할 항목")
    if "parent" in groups or "device" in groups:
        lines.append("person: 받을 사람을 부른 말 (엄마)")
    if "bill" in groups:
        lines.append("amount: 매달 내는 금액 (50만 원). 고칠 때는 새 금액")
        lines.append("dayOfMonth: 매달 내는 날 (25일). 고칠 때는 새 날")
    if "device" in groups:
        lines += _DEVICE_LINES
    return "".join(f"- {line}\n" for line in lines)


_DEVICE_LINES = (
    "폰이 하는 일의 이름, 장소, 메뉴는 모두 사용자가 말한 낱말만 쓴다. person에 전화번호를 쓰지 "
    "않는다. 문자의 body는 '나 늦는다고'면 '나 늦는다'처럼 옮기는 말끝의 '고'만 뗀다",
    "app: 열 앱을 말한 낱말. value에는 MAP_ROUTE(길 찾기), MAP_SEARCH(근처나 지도에서 찾기), TAXI, "
    "TRAIN, VIDEO, SHOPPING 가운데 하나를 쓴다",
    "place: 길 찾기나 택시의 목적지",
    "query: 지도, 영상, 쇼핑 앱에서 찾을 말",
    "from, to, people: 기차의 출발역, 도착역, 사람 수. 타는 날과 시각은 date와 time이다",
    "store: 배달 가게 이름",
    "menu: 배달 메뉴 하나. text는 메뉴 이름만, value는 말한 수량만(두 개) 쓴다. 메뉴마다 "
    "하나씩 낸다",
    "option: 바로 앞 menu의 옵션 (순살, 안 맵게)",
)


_SLOTS: dict[GroupName, tuple[str, ...]] = {
    "tip": ("body",),
    "recipe": ("body", "ingredient", "step"),
    "guide": ("item",),
    "bill": ("amount", "dayOfMonth"),
    "parent": ("body", "person"),
    "post": ("body",),
    "device": (
        *("body", "person", "app", "place", "query", "from", "to", "people"),
        *("store", "menu", "option"),
    ),
}


def slots_of(groups: Groups) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(s for name, slots in _SLOTS.items() if name in groups for s in slots)
    )


def may_be_more(message: str, groups: Groups) -> bool:
    """늘 쓰는 규칙이 놓치는, 켠 묶음의 일을 시킨 말인지."""
    if "device" in groups and device_kind(message):
        return True
    more = groups - {"device"}
    return bool(more) and (asks_to_share(message) or ("parent" in more and to_parent(message)))


# 어디에 올리거나 무엇을 지우라는 말인지 알 수 있는 이름. 없으면 시키지 않은 것으로 본다
_NAMED: dict[GroupName, re.Pattern[str]] = {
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
        r"바꿔|바꾸|바꿀|고쳐|고치|고칠|수정|변경|늘려|줄여|옮겨|옮기|당겨|늦춰|로\s?해"
        r"|\b(?:change|update|edit|rename|make|fix|move)\b|変え|変更|直し|修正|にして"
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
_SHARED_ASK = re.compile(
    r"올릴까요|고칠까요|보낼까요|전할까요|내용: |바꿀 값: |되돌릴 수 없"
    r"|전화를 걸까요|장바구니에 담을까요|알람을 지울까요"
)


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
    if group == "device":
        return asks_device(kind, message, pending)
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


# 이 묶음에 하라는 말의 대상. 앞의 것이 먼저다: "가족 팁"은 노하우가 아니다
_TARGETS: dict[GroupName, tuple[str, str]] = {
    "recipe": (
        "FAMILY_RECIPE",
        r"레시피|가족\s?(?:팁|노하우)|\brecipe\b|\bfamily tip\b|レシピ|家族のコツ",
    ),
    "tip": ("TIP", r"노하우|팁|\btip\b|ノウハウ|コツ"),
    "guide": ("GUIDE", r"가이드(?!북|라인)|\bguide\b|ガイド"),
    "bill": ("BILL", r"고정\s?(?:지출|비)|\bmonthly bills?\b|固定費"),
    "post": ("POST", r"소식|게시[글물]|피드|\bfamily (?:post|feed)\b|近況"),
}
_DO = (
    r"(?:저장|등록|공유|추가|수정|변경|삭제|취소|체크|표시|완료|납부|결제)(?:을|를)?\s?(?:좀\s?)?(?:해|하고)"
    r"|올려|고쳐|바꿔|지워|빼|없애|내려|만들어|넣어|적어|(?:올리|고치|지우|만들|넣)고"
)
_DO_KO = rf"(?:{_DO})(?!야|서|도|라|지|진|졌|\s?싶)"
_DO_JA = r"(?:(?:保存|投稿|共有|追加|削除|変更|作成|登録)し|載せ|消し|直し|変え|作っ|外し)て"
_DO_EN = (
    r"^\s*(?:(?:please|now|can you|could you|will you|would you)\s+)*"
    r"(?P<en>save|unsave|post|share|publish|delete|remove|update|edit|change|add|make|create)\b"
)


def _order_to(name: str) -> re.Pattern[str]:
    """name에 바로 하라는 말. "노하우 글 쓰기 추가해줘"처럼 이름만 든 다른 일은 아니다."""
    return re.compile(
        rf"(?:{name})(?:[은는을를도만]|으?로)?\s*(?:(?:좀|하나|다시|새로|다|전부|모두|저장)\s*){{0,3}}{_DO_KO}"
        rf"|(?:{name})(?:에다?|에서)\s+(?!나온|나오|있는|적힌|들어가|필요한|쓰는).{{0,100}}?{_DO_KO}"
        rf"|(?:{name})(?:[을를]|.{{0,40}}?(?:제목|이름|내용|재료|금액)[을를]?).{{0,60}}?로\s?(?:고쳐|바꿔|(?:수정|변경)?해)"
        rf"|(?:{name}).{{0,40}}?{_DO_JA}"
        rf"|{_DO_EN}.{{0,100}}?(?:{name})"
    )


_ORDERS_TO = {group: _order_to(name) for group, (_, name) in _TARGETS.items()}
_DONE = r"[을를]?\s?(?:좀\s?)?(?:해|하고)"
# 시킨 말의 끝에 있는 동사. "얼룩 지워지는 법 올려줘"의 "지워"는 글이다
_VERBS_TO = tuple(
    (verb, re.compile(rf"(?:{words})$"))
    for verb, words in (
        ("UNSAVE", rf"저장\S*\s?(?:목록\S*\s?)?(?:(?:취소|삭제){_DONE}|지워|빼)|unsave"),
        ("SAVE", rf"저장{_DONE}|save|保存して"),
        (
            "DELETE",
            rf"지워|지우고|없애|내려|빼|(?:삭제|취소){_DONE}|delete|remove|削除して|(?:消し|外し)て",
        ),
        (
            "UPDATE",
            rf"고쳐|고치고|바꿔|(?:수정|변경){_DONE}|로\s?해|update|edit|change|(?:直し|変え|変更し)て",
        ),
        ("PAY", rf"(?:체크|표시|완료|납부|결제){_DONE}"),
    )
)
# 시킨 말이 끝나는 곳. 본문의 "김장하고"에서는 나누지 않는다
_CLAUSE = re.compile(
    r"[.!?。！？\n,、]|(?<=줘)\s|(?<=주고)\s|(?<=[장가록제정경유]하고)\s|(?<=[리치우들]고)\s(?!싶)"
    r"|\b(?:and|then)\b"
)


# 앞의 시킨 말을 잇는 "우유도"
_TOO = re.compile(r"도\s*$")


class Meant(NamedTuple):
    # None이면 무엇으로 할지 정할 수 없어 하지 않는다
    kind: str | None
    title: str
    group: GroupName


# 때를 잇는 말로 끝난 시킨 말: "내일 3시에 치과 넣고"
_ALSO = re.compile(r"(?:넣|적|추가하|등록하|잡|지우|빼)고\s*$")
_ALSO_THEN = re.compile(r"(?<=[넣적잡빼]고)\s|(?<=[가록우]고)\s|(?<=하고)\s")


def _meant_device(title: str, message: str) -> Meant | None:
    """전부터 있던 종류로 잘못 나온 폰의 일. 함께 시킨 다른 일이면 None이다."""
    clauses = [c for part in _CLAUSE.split(plain(message)) for c in _ALSO_THEN.split(part)]
    kinds = [device_kind(c) for c in clauses]
    kind = next(filter(None, kinds), None)
    if kind is None:
        return None
    others = [c for c, k in zip(clauses, kinds, strict=True) if k is None and c.strip()]
    if any(may_be_order(c) or _ALSO.search(c) or _TOO.search(c) for c in others) and (
        not title or any(mentions(title, c) for c in others)
    ):
        return None
    return Meant(kind, title, "device")


def right_kind(kind: str, message: str, pending: str | None, groups: Groups) -> str:
    """문자와 부모님께 보내는 질문을 가른다. 받는 사람과 글은 같고 보내는 길만 다르다 (#238)."""
    if "device" not in groups:
        return kind
    sms = says_sms(message, pending)
    if kind in ("ASK_PARENT", "ANSWER_PARENT") and sms:
        return "SEND_SMS"
    parent = kind == "SEND_SMS" and not sms and "parent" in groups and to_parent(message)
    return "ASK_PARENT" if parent else kind


def meant(title: str, message: str, groups: Groups) -> Meant | None:
    """전부터 있던 종류로 잘못 나온 켠 묶음의 일. 맞게 나왔으면 None이다.

    모델이 "냄비 닦기 노하우 저장해줘"를 할 일 추가로 냈다. 시키지 않은 다른 일이 실행된다.
    """
    if "device" in groups and (found_device := _meant_device(title, message)):
        return found_device
    clauses = [c for c in _CLAUSE.split(plain(message)) if c.strip()]
    for group, order in _ORDERS_TO.items():
        if group not in groups:
            continue
        noun, name = _TARGETS[group]
        for clause in clauses:
            if names_list(clause) or not (found := order.search(clause)):
                continue
            core = re.split(name, plain(title), maxsplit=1)[0].strip().removesuffix("の")
            if core and any(
                c is not clause and mentions(core, c) and (may_be_order(c) or _TOO.search(c))
                for c in clauses
            ):
                return None  # 함께 시킨 다른 일이다
            verb = next(
                (v for v, words in _VERBS_TO if words.search(found["en"] or found[0])), "ADD"
            )
            kind = f"{verb}_{noun}"
            if verb != "ADD" and core and not mentions(core, clause):
                kind = ""  # 다른 데서 말한 이름이다. 엉뚱한 것을 고치거나 지우지 않는다
            # 잘라 낸 것이 없으면 모델이 쓴 글자를 그대로 둔다
            kept = title if core == plain(title) else core
            return Meant(kind if kind in _GROUP_OF else None, kept, group)
    return None


def has_kind_of(group: GroupName, kinds: Iterable[str]) -> bool:
    return any(_GROUP_OF.get(k) == group for k in kinds)  # type: ignore[call-overload]


def can_change_rule(groups: Groups) -> str:
    """답변 모델에 알리는, 말로 바꿀 수 있는 것."""
    if not groups:
        return CAN_CHANGE
    names = ", ".join(group.name for name, group in GROUPS.items() if name in groups)
    rule = (
        f"{CAN_CHANGE} {names}도 시키면 앱에서 할 수 있다. 남에게 보이는 것은 앱이 내용을 보여 "
        "주고 확인을 받은 뒤에 올린다."
    )
    if "device" in groups:
        rule += (
            " 폰이 하는 일은 사용자가 앱 설정에서 켜야 하고 말로는 켤 수 없다. 예매, 호출, 주문, "
            "결제는 하지 못하고 앱을 여는 것까지만 한다. 이런 일을 했다고 말하지 않는다."
        )
    return rule


def english_names(groups: Groups) -> str:
    return ", ".join(group.english for name, group in GROUPS.items() if name in groups)
