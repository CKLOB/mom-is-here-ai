"""남에게 닿는 일의 확인을 기다릴 때, 고치거나 거절한 말인지 낱말로 본다 (#252).

server의 CONFIRM은 기다리는 일을 모두 한다. 고쳐 말했는데 모델이 비우거나 늦으면 앞의 일이 남아,
고치기 전의 문자가 나갈 수 있다. 그래서 모델의 결과와 관계없이 코드가 취소한다. 확인인지 고침인지
분명하지 않으면 하지 않는 쪽이다. 일정, 할 일, 장보기를 묻는 글에는 쓰지 않는다.

ponytail: 낱말 규칙이라 "아니"도 그 일의 동사도 없이 고친 말("20분이야")은 놓친다. 놓쳐도 실행하지
않고, 앞의 일이 기다릴 뿐이다. evals/action_plan.py의 CORRECTED와 함께 넓힌다.
"""

import re
from typing import Literal, NamedTuple

from app.actions.device import device_kind
from app.actions.orders import names_list, own_sentences, says_no, says_yes, yes_then
from app.actions.results import ActionKind, plain
from app.actions.schemas import ActionCommand, ActionDevice

_NAME = r"(?:'(?P<name>[^']{1,50})')?에게 "
_TITLE = r"(?:'(?P<title>[^']{1,100})' )?"
_RECIPE = r"가족 (?:레시피를|팁을)"
_UP = r"올려|등록해|공유해"
_FIX = rf"고쳐|바꿔|수정해|{_UP}"
# server가 묻는 글, 그 일을 부르는 이름, 그 일을 다시 시키는 동사
_ASKED: tuple[tuple[ActionKind, str, str, str], ...] = (
    (
        "SEND_SMS",
        rf"{_NAME}문자를 보낼까요\?",
        r"문자|메시지|메세지",
        r"보내|전송해|전해|문자\s?해",
    ),
    ("CALL_CONTACT", rf"{_NAME}전화를 걸까요\?", r"전화", r"걸어|연결해|전화(?:를)?\s?해"),
    (
        "FILL_DELIVERY_CART",
        r"(?:'(?P<store>[^']{1,100})'의 [^?]{1,200})?장바구니에 담을까요\?",
        r"(?:배달\s?)?(?:앱\s?)?장바구니에|배달",
        r"담아|시켜|주문해|넣어|빼",
    ),
    ("ASK_PARENT", rf"{_NAME}질문을 보낼까요\?", r"질문", r"보내|전해|전달해|물어봐|여쭤봐"),
    (
        "ANSWER_PARENT",
        r"질문 ?(?:'(?P<title>[^']{1,100})')?에 답을 보낼까요\?",
        r"답장?",
        r"보내|전해|전달해|답장?\s?해",
    ),
    ("ADD_POST", r"소식을 올릴까요\?", r"(?:가족\s)?소식", _UP),
    ("ADD_TIP", rf"{_TITLE}노하우를 올릴까요\?", r"노하우|팁", _UP),
    ("ADD_FAMILY_RECIPE", rf"{_TITLE}{_RECIPE} 올릴까요\?", r"(?:가족\s)?(?:레시피|팁)", _UP),
    ("UPDATE_TIP", rf"{_TITLE}노하우를 고칠까요\?", r"노하우|팁", _FIX),
    ("UPDATE_FAMILY_RECIPE", rf"{_TITLE}{_RECIPE} 고칠까요\?", r"(?:가족\s)?(?:레시피|팁)", _FIX),
    ("UPDATE_POST", rf"{_TITLE}소식을 고칠까요\?", r"(?:가족\s)?소식", _FIX),
)


class Waiting(NamedTuple):
    """확인을 기다리는, 남에게 닿는 일. 둘 이상이면 어느 것의 말인지 몰라 kind가 None이다."""

    kind: ActionKind | None
    noun: str = r"(?!)"
    verb: str = r"보내|걸어|담아|올려|고쳐"
    # 묻는 글에서 읽은 받는 사람, 가게, 제목. 없으면 빈 글자다
    name: str = ""
    title: str = ""

    def command(self) -> ActionCommand:
        """무엇으로 고칠지 비운 명령. server가 빠진 것을 묻는다."""
        assert self.kind
        return self.filled(ActionCommand(kind=self.kind))

    def filled(self, command: ActionCommand) -> ActionCommand:
        """이 일을 다시 시킨 명령에 빠진 받는 사람이나 제목을 채운 것."""
        if command.kind != self.kind:
            return command
        if self.kind in ("SEND_SMS", "CALL_CONTACT", "FILL_DELIVERY_CART"):
            key = "store" if self.kind == "FILL_DELIVERY_CART" else "name"
            device = command.device or ActionDevice()
            if not self.name or getattr(device, key):
                return command
            return command.model_copy(update={"device": device.model_copy(update={key: self.name})})
        update = {
            "title": command.title or self.title or None,
            "person": command.person or self.name or None,
        }
        return command.model_copy(update=update)


def waiting(pending: str | None) -> Waiting | None:
    """물어본 글에서 읽은, 남에게 닿는 일. 그런 일이 아니면 None이다."""
    found = [
        (kind, m, noun, verb)
        for kind, asked, noun, verb in _ASKED
        for m in re.finditer(asked, pending or "")
    ]
    if len(found) != 1:
        return Waiting(None) if found else None
    [(kind, m, noun, verb)] = found
    said = m.groupdict()
    return Waiting(
        kind, noun, verb, said.get("name") or said.get("store") or "", said.get("title") or ""
    )


# 확인이나 거절에 붙어도 뜻이 바뀌지 않는 말
_SAME = (
    r"그렇게|그대로|이대로|그냥|빨리|얼른|어서|바로|지금|당장|이제|꼭|딱|좋아|맞아|고마워|완벽해"
    r"|please|now"
)
_YES_MOM = re.compile(r"^((?:응+|웅|어+|네+|넵|예|그래)[\s,.!]+)(?:엄마|아빠)(?=[\s,.!]|$)")


def _bare(message: str, waits: Waiting) -> str:
    """뜻이 바뀌지 않는 말과, 물어본 그 일과 그 사람을 부른 말을 뺀 것."""
    text = _YES_MOM.sub(r"\1", plain(message).strip())
    to = rf"|{re.escape(plain(waits.name))}(?:한테|에게|께)" if waits.name else ""
    extra = rf"(?<!\S)(?:{_SAME}|(?:그\s?)?(?:{waits.noun})(?:를|을|도)?{to})(?=[\s,.!~]|$)"
    return " ".join(re.sub(extra, " ", text).split())


def confirms(message: str, pending: str) -> bool:
    """ "응 그렇게 보내 줘"처럼 남에게 닿는 일을 하라는 말뿐인지."""
    waits = waiting(pending)
    return waits is not None and says_yes(_bare(message, waits), pending)


_ACT = r"보내|전하|전해|걸|담|올리|고치|물어보|묻|답하|답장하|전화하|하"
# "보내지 말라고 전해 줘"는 옮길 말이다
_STOP = (
    rf"(?:{_ACT})지\s?(?:마(?:라|요|세요)?|말(?:자|아(?:\s?(?:줘|주세요|요))?))(?![가-힣])"
    r"|(?<![가-힣])안\s?(?:(?:보내|걸어|담아|올려|고쳐|물어봐|전해|해)도\s?[돼되]\S{0,2}"
    r"|(?:보낼|걸|담을|올릴|고칠|물어볼|전할|할)(?:래|게)(?:요)?)(?![가-힣])"
    r"|(?:don't|do not) (?:send|call|post|share|add|order)(?: (?:it|that|him|her|them))?\b"
    r"|(?:送ら|かけ|載せ|入れ|し)ないで(?:ください|ね)?"
)
_ONLY_STOP = re.compile(_STOP)
_REFUSES = re.compile(
    rf"{_STOP}|(?:{_ACT})지\s?(?:말고(?![가-힣])|말까|않(?:을|아도|는|았으면))"
    r"|(?<![가-힣])안\s?(?:보내|거|걸|담|올리|고치|물어보|전하|하)는\s?(?:게|걸로)"
    r"|(?<![가-힣])(?:나중에|내가|직접)\s(?:\S{1,10}\s)?(?:보낼|걸|담을|올릴|고칠|물어볼|전할)게"
    r"|(?<![가-힣])직접\s?할게|(?:^|(?:거|것|건)(?:는|을|를)?\s)취소"
)
_HUM = re.compile(r"^(?:(?:응+|어+|음+|아+|그거|그것|그)[\s,.]+)+")


def refuses(message: str, pending: str) -> bool:
    """ "아니 보내지 마"처럼 남에게 닿는 일을 그만두라는 말뿐인지."""
    waits = waiting(pending)
    if waits is None:
        return False
    text = _HUM.sub("", _bare(message, waits))
    rest = _ONLY_STOP.sub(" ", text)
    left = _HUM.sub("", rest.strip(" ,.!~。、"))
    return (rest != text and not left) or says_no(left)


_DO = (
    r"\s?(?:줘(?:요|라)?(?![가-힣])|주(?:라|세요|실래요?)|줄래|줄\s?수|봐(?![가-힣])"
    r"|라?요?[\s.!~]*$)"
)
_SAYS = r"보내|말해|얘기해|전해|해"
_QUOTE_KO = r"[다냐자라]고도?\s?(?:(?:다시|좀|문자|답장)\s?){0,2}"
# 무슨 일에든 쓰는 동사는 고칠 말이 붙어 있을 때만 본다. "재밌는 얘기 해 줘"는 다른 부탁이다
_CHANGES = re.compile(
    rf"{_QUOTE_KO}(?:{_SAYS}|적어|써|바꿔|고쳐|올려|물어봐|덧붙여|추가해|넣어){_DO}"
    rf"|[다냐자라]고\s\S{{1,20}}(?:한테|에게|께)\s(?:{_SAYS}){_DO}"
    rf"|(?:내용|제목|이름|메뉴|글)\S{{0,2}}\s.{{0,100}}?(?:바꿔|고쳐|수정해|해|써|적어){_DO}"
    r"|(?:^|[,.] ?)(?:(?:please|just|(?:can|could) you) ){0,2}"
    r"(?:say|make it|change (?:it|that)|tell (?:him|her|them))\b|\binstead\b"
    r"|って(?:送|言|伝)|(?:に|を)?(?:変えて|直して|変更して)|じゃなく"
)
_TO_NEW = re.compile(
    rf"(?:(?:한|두|세|네|다섯|\d+)\s)?\S{{1,20}}로\s?(?:바꿔|고쳐|수정해|변경해|해|보내){_DO}[\s.!~]*"
)
_NO_FIRST = re.compile(
    r"^(?:(?:응+|웅|어+|아+|음+|네|엄마|아빠|oh|um+|wait|えっと|あ)[\s,、.]+){0,5}"
    r"(?:아니(?:야|요|에요|지|다)?|아냐|아뇨|no(?! (?:problem|worries))|nope|nah|actually"
    r"|いやいや|いや|いいえ|ううん|違う|ちがう)(?=[\s,、.。!~]|$)[\s,、.。!~]*"
)
# "아니" 뒤에 이런 말이 있으면 고칠 말이 있는 것이다. "아니 배고파"는 그만두라는 말로만 본다
_CUE = re.compile(
    r"말고|아니고|아니라|다른|다르게|다시|대신|한테|에게|내용|제목|이름|메뉴|\d|[다냐자라]고[\s.!~]*$"
)
_NOT_THAT = re.compile(r"(\S{1,20})\s?(?:말고|아니고|아니라)(?![가-힣])")


def corrects(message: str, pending: str | None) -> Literal["", "no", "again"]:
    """남에게 닿는 일을 기다릴 때 한 말이 거절("no")인지 고침("again")인지. 확인이나 다른 이야기면
    빈 글자다."""
    waits = waiting(pending)
    if waits is None or not pending:
        return ""
    if says_yes(message, pending) or confirms(message, pending) or yes_then(message) == "also":
        return ""
    if refuses(message, pending):
        return "no"
    text = " ".join(own_sentences(message)).strip()
    no = _NO_FIRST.match(text)
    if _REFUSES.search(text) and not _CHANGES.search(text):
        return "no"
    rest = text[no.end() :] if no else text
    if re.search(rf"(?:{waits.noun})\s?말고", text) and not re.search(
        rf"말고.*(?:{waits.verb})", text
    ):
        return "no"  # "문자 말고 전화해 줘"는 다른 일이다
    if not no and re.fullmatch(
        rf"(?:(?:응+|어+|네+|예)[\s,.]+)?(?:{waits.verb}){_DO}", _bare(text, waits)
    ):
        return ""  # 고친 내용이 없다. 확인인지는 앞에서 봤다
    same_work = re.search(rf"(?<![가-힣])(?:{waits.verb}){_DO}", rest) and not names_list(rest)
    if same_work or _CHANGES.search(rest) or _TO_NEW.fullmatch(rest):
        return "again"
    if no:
        return "again" if _CUE.search(rest) else "no"
    replaced = _NOT_THAT.search(text)
    return "again" if replaced and replaced[1] in plain(pending) else ""


def without_old(message: str, pending: str | None) -> str:
    """ "10분 말고 20분 늦는다고"에서 물어본 글에 있던 "10분 말고"를 뺀 것."""
    old = plain(pending or "")
    return _NOT_THAT.sub(lambda m: "" if plain(m[1]) in old else m[0], message)


# 받는 사람이나 가게, 제목을 바꾼 말일 수 있다. 앞의 것을 다시 쓰지 않는다
_OTHER_TARGET = re.compile(
    r"한테|에게|께\s|말고|아니고|아니라|에서|사람|이름|가게|(?<![말걸글게])로\s?보내"
    r"|\b(?:to|from|text|call)\b|に|から"
)
_OTHER_TITLE = re.compile(r"제목|이름|말고|\btitle\b|タイトル")


def asked_again(message: str, pending: str | None) -> Waiting | None:
    """고친 말이 다시 시킨 일. 어느 일인지 모르거나 고친 말이 아니면 None이다."""
    waits = waiting(pending)
    if waits is None or waits.kind is None or corrects(message, pending) != "again":
        return None
    if (other := device_kind(message)) and other != waits.kind:
        return None  # 전화를 물었는데 문자를 시켰다
    text = plain(message)
    name = re.escape(plain(waits.name))
    # "민수한테 다르게 보내 줘"는 그 사람이고 "민수 말고"는 다른 사람이다
    left = without_old(re.sub(rf"(?<!\S){name}(?:한테|에게|께)\s", "", text), pending)
    renames = _OTHER_TARGET.search(left) or re.search(rf"{name}\s?(?:말고|아니고|아니라)", text)
    retitles = waits.kind.startswith("ADD_") and _OTHER_TITLE.search(left)
    return waits._replace(name="" if renames else waits.name, title="" if retitles else waits.title)


_LEAD = re.compile(r"^(?:(?:아니(?:야|요)?|아냐|응+|어+|아+|음+)[\s,.~]+)+")
_NEW_TEXT = re.compile(
    r"(?P<body>.{2,200}?(?:[다냐자](?=고)|[어아여해야요줘돼워져려](?=라고)))라?고"
    rf"(?P<do>\s?(?:(?:다시|좀|문자)\s?){{0,2}}(?:{_SAYS}){_DO})?[\s.!~]*"
)
# 내용이 아닌 말이 섞였을 수 있다. 모델에 묻는다
_MIXED = re.compile(
    r"[.!?\n]|말고|아니고|아니라|대신|근데|그리고|한테|에게|께\s|내용|(?:주|넣|빼|지우|보내)고\s"
    r"|다고\s|라고\s|^(?:엄마|아빠|다시|그냥|그럼|이거|그거|이게|그게)"
)


def new_text(message: str, *, answer: bool = False) -> str | None:
    """ "아니 20분 늦는다고 보내 줘"의 "20분 늦는다". 어디까지 보낼 글인지 분명하지 않으면 None이다.

    "보내 줘" 없이 "20분 늦는다고"만 말한 것은 "아니"로 시작했거나 무엇을 보낼지 물은
    답(answer)일 때만이다.
    """
    text = plain(message).strip()
    rest = _LEAD.sub("", text)
    m = _NEW_TEXT.fullmatch(rest)
    if m is None or not (m["do"] or answer or _NO_FIRST.match(text)):
        return None
    body = m["body"].strip()
    if _MIXED.search(body) or names_list(body) or device_kind(rest):
        return None
    return body
