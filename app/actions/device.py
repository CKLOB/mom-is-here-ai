"""폰이 실행하는 일을 시킨 말인지 낱말로 본다 (#238).

알람, 문자, 전화, 앱 열기, 배달 담기는 다른 사람에게 닿거나 바로 울린다. 모델이 명령을 내도 여기서
아니라고 하면 버린다. 부탁하는 말("깨워 줘")이 그 일의 낱말에 붙어 있을 때만 시킨 말로 본다.

ponytail: 낱말 규칙이라 "한 시간만 잘게, 부탁해"처럼 돌려 말한 것은 놓친다. 놓치면 하지 않을 뿐이다.
evals/action_plan.py의 --device 문항과 함께 넓힌다.
"""

import re
from collections.abc import Iterator

from app.actions.orders import names_list, own_sentences
from app.actions.results import DeviceKind, plain
from app.actions.when import clocks, day_words

# 부탁하는 말끝. "깨워 줘라고 문자 보내 줘"의 "줘"는 옮긴 말이고, "깨워 줘서 고마워"는 지난 일이다
_PLEASE = (
    r"\s?(?:(?:줘(?:요|라)?|주(?:라|세요|실래요?|십시오)|줄래요?|둬(?:요|라)?|놔(?:요|라)?)(?![가-힣])"
    r"(?!['\"”’]?\s?(?:이?라고|라는))|주고(?=\s.{0,200}(?:줘|주세요|줄래)))"
)
# "깨워", "문자 보내라"처럼 말이 거기서 끝난다
_BARE = r"라?\s*[.!~]*$"
_KO = rf"(?:{_PLEASE}|{_BARE})"
_JA = (
    r"[てで](?=\s*(?:$|[。.!、]|ください|くれ(?!た|て)|ほしい|もらえ(?!た|て)"
    r"|[ねよ]\s*(?:$|[。.!])))"
)
_EN = (
    r"(?:^|[,.!]\s*|\b(?:please|and|then|(?:can|could|will|would) you(?: please)?)\s)"
    r"(?:(?:hey|ok|okay|so|um|uh|now)[\s,]+)?"
)
_NOT_ME = r"(?!(?:me|us|you|it|that|this|them|off|in|out|back|from)\b)"
_TO = r"(?:한테|에게|께)"

_KINDS: dict[DeviceKind, re.Pattern[str]] = {
    "SET_ALARM": re.compile(
        rf"(?<!안\s)깨워{_KO}"
        r"|알람(?!\s?(?:소리|음)).{0,40}?"
        r"(?:맞춰|설정해|켜|걸어|잡아|넣어|추가해|등록해|울려|만들어|부탁해|바꿔|옮겨|미뤄|당겨"
        rf"|(?<![가-힣])해){_KO}"
        rf"|{_EN}(?:wake (?:me|us)\b|(?:set|make|add|change|move)\b.{{0,40}}\balarm\b)"
        rf"|起こし{_JA}|アラーム.{{0,20}}(?:かけ|セットし|設定し|つけ|入れ|鳴らし|変え|変更し|(?<!オフ)にし){_JA}"
    ),
    "CANCEL_ALARM": re.compile(
        r"알람(?!\s?(?:소리|음)).{0,40}?"
        rf"(?:꺼|취소해|지워|없애|삭제해|해제해|빼|바꿔|옮겨|미뤄|당겨){_KO}"
        r"|깨우지\s?(?:마|말아)(?![가-힣])"
        rf"|{_EN}(?:cancel|delete|remove|turn off|clear|change|move)\b.{{0,40}}\balarms?\b"
        rf"|アラーム.{{0,20}}(?:消し|止め|キャンセルし|取り消し|削除し|解除し|オフにし|変え|変更し){_JA}"
    ),
    "SEND_SMS": re.compile(
        rf"(?:문자|메시지|메세지|sms)(?:(?!문자).){{0,300}}?보내{_KO}"
        r"|(?:문자|sms)(?:를|도|로|라도)?\s*(?:좀|하나|한\s?통|한번)?\s*"
        rf"(?:해|넣어|날려|남겨|쳐|전송해){_KO}"
        rf"|{_EN}(?:text|sms|message)\s+{_NOT_ME}\w+"
        rf"|{_EN}send\s+(?!me\b|us\b).{{0,40}}\b(?:text|sms|message)\b"
        rf"|(?:sms|ショートメール|メッセージ|メール).{{0,60}}送っ{_JA}"
    ),
    "CALL_CONTACT": re.compile(
        rf"(?:{_TO}|(?<![\d시분])에)\s.{{0,20}}?전화(?:를|도)?\s*(?:좀|한번|한\s?통)?\s*해{_PLEASE}"
        # "엄마한테 전화해". 앞에 다른 말이 있으면 버릇이나 지난 일일 수 있다
        rf"|^(?:(?:음|어|저기|그럼)[\s,]+)?[가-힣]{{1,10}}{_TO}\s?전화(?:를)?\s*(?:좀\s*)?해{_BARE}"
        rf"|전화(?:를|도)?\s*(?:좀|한번|한\s?통)?\s*(?:걸어|연결해){_KO}"
        rf"|{_EN}(?:call|phone|ring|dial)\s+{_NOT_ME}(?!an?\b|center|for\b)\w+"
        rf"|(?<![私僕俺]に)電話を?(?:かけ|し|つない){_JA}"
    ),
    "OPEN_APP": re.compile(r"(?!)"),  # 아래 _APPS로 본다
    "FILL_DELIVERY_CART": re.compile(
        r"(?:배달|배민|쿠팡\s?이츠|요기요|땡겨요).{0,120}?(?:담아|시켜|주문해|넣어|불러)"
        rf"{_KO}"
        rf"|에서\s.{{0,80}}?(?:담아|시켜|주문해){_KO}"
        rf"|(?:^|\s)(?:시켜|주문해){_PLEASE}"
        rf"|{_EN}(?:order|add|get)\b.{{0,100}}\b(?:from|delivery|delivered)\b"
        rf"|{_EN}order\s+{_NOT_ME}(?!(?:an?\s)?(?:taxi|cab|uber))\w+"
        rf"|(?:出前|デリバリー|から|で).{{0,40}}頼ん{_JA}|注文し{_JA}"
    ),
}
_SHOP = (
    r"쿠팡(?!\s?이츠)|쇼핑(?!\s?(?:목록|리스트))|11번가|지마켓|옥션|최저가"
    r"|\bamazon\b|\bshopping\b"
)
# 붙여 쓴 지도 앱의 이름과 홀로 쓴 "맵". "로드맵", "マインドマップ"은 아니다 (#292)
_MAP_KO = r"(?:카카오|네이버|구글|애플)\s?맵|(?<![가-힣])맵(?=을|에서|(?![가-힣]))"
_MAP_EN = r"(?:kakao|naver|google|apple)\s?maps?"
_MAP_JA = r"(?:カカオ|ネイバー|グーグル|アップル)\s?マップ|(?<![ァ-ヶー])マップ"
# 앞의 것이 먼저다: "유튜브에서 서울역 가는 길 찾아 줘"는 영상이다
_APPS: dict[str, re.Pattern[str]] = {
    "VIDEO": re.compile(
        r"(?:유튜브|동영상|영상|뮤직\s?비디오|뮤비).{0,80}?"
        rf"(?:열어|켜|틀어|재생해|찾아|검색해|보여|띄워|실행해){_KO}"
        rf"|{_EN}(?:play|open|search|find|look up|launch|show)\b.{{0,100}}\b(?:youtube|videos?)\b"
        rf"|(?:youtube|ユーチューブ|動画).{{0,40}}(?:開い|つけ|流し|再生し|探し|検索し|見せ|調べ|かけ){_JA}"
    ),
    "SHOPPING": re.compile(
        rf"(?:{_SHOP}).{{0,80}}?(?:열어|켜|찾아|검색해|보여|주문해|시켜|(?<![가-힣])사|구매해|띄워){_KO}"
        rf"|(?:^|\s)(?:주문해|구매해){_PLEASE}"
        rf"|{_EN}(?:open|search|find|look up|order|buy)\b.{{0,100}}\b(?:amazon|shopping|online)\b"
        rf"|(?:amazon|アマゾン|通販|ショッピング).{{0,40}}(?:開い|探し|検索し|調べ|注文し){_JA}"
    ),
    "TAXI": re.compile(
        rf"택시(?!비).{{0,20}}?(?:불러|잡아|호출해|열어|켜|예약해|찾아){_KO}"
        rf"|{_EN}(?:call|get|order|book|hail|open)\b.{{0,20}}\b(?:taxi|cab|uber)\b"
        rf"|タクシー.{{0,10}}(?:呼ん|よん|手配し|つかまえ|予約し){_JA}"
    ),
    "TRAIN": re.compile(
        r"(?:기차|열차|ktx|srt|itx|무궁화호|새마을호|코레일).{0,40}?"
        rf"(?:예매해|예약해|끊어|잡아|열어|찾아|알아봐|검색해|켜|조회해){_KO}"
        rf"|{_EN}(?:book|reserve|find|get|open|buy)\b.{{0,60}}\btrain\b"
        rf"|(?:新幹線|電車|列車|切符).{{0,30}}(?:予約し|取っ|とっ|調べ|探し|開い){_JA}"
    ),
    "MAP_ROUTE": re.compile(
        r"(?:(?<![가-힣])길|경로|가는\s?(?:길|법|방법))(?:을|를|도)?\s*(?:좀\s*)?"
        rf"(?:찾아|안내해|알려|보여|검색해){_KO}"
        rf"|길\s?안내(?:를|도)?\s*(?:좀\s*)?(?:해|시작해|켜){_KO}"
        rf"|(?:내비|네비)\S*\s*(?:좀\s*)?(?:켜|열어|찍어|틀어){_KO}"
        rf"|{_EN}(?:navigate\b|(?:get|give me|show me|find|open)\b.{{0,20}}"
        r"\b(?:directions|route|way to)\b)"
        rf"|(?:道順|行き方|ルート|道)を?(?:教え|調べ|出し|見せ|案内し){_JA}"
        rf"|ナビを?(?:つけ|開い|し){_JA}"
    ),
    "MAP_SEARCH": re.compile(
        rf"(?:지도|{_MAP_KO}|근처|주변|가까운(?!\s?(?:시일|날|일정))).{{0,40}}?"
        rf"(?:찾아|검색해|열어|켜|보여|띄워){_KO}"
        rf"|{_EN}(?:find|search|look up|show me|open)\b.{{0,60}}"
        rf"\b(?:nearby|near|nearest|closest|maps?|{_MAP_EN})\b"
        rf"|(?:地図|{_MAP_JA}|近く).{{0,40}}(?:探し|検索し|調べ|開い|見せ){_JA}"
    ),
}
# 찾을 말이 아니라 여는 앱을 부른 말. 앱마다 달라 "쿠팡에서 지도 찾아 줘"의 "지도"는 남는다
_APP_NAMES = {
    "VIDEO": r"유튜브|동영상|영상|youtube|videos?|ユーチューブ|動画",
    "SHOPPING": r"네이버|쿠팡|쇼핑|11번가|지마켓|옥션|아마존|amazon|shopping"
    r"|アマゾン|ショッピング|通販",
    "MAP_SEARCH": r"네이버|카카오|구글|애플|kakao|naver|google|apple|지도|맵|maps?"
    r"|地図|カカオ|ネイバー|グーグル|アップル|マップ",
}
# 다른 사람이 늘 하는 일을 말했다: "엄마가 아침마다 깨워 줘". "아프다고"처럼 옮길 말의 앞은 아니다
_THEY_DO = re.compile(
    r"(?<![가-힣])(?:엄마|아빠|친구|동생|언니|오빠|누나|형|남편|아내|할머니|할아버지|룸메|선배|후배|이모|삼촌)"
    r"(?:이|가|는|은)\s(?!.*[다라냐자]고)"
)
_TO_ME = re.compile(r"(?:나|저|내|제)(?:한테|에게)|내\s?(?:폰|번호|핸드폰)")
# 긴급번호는 다루지 않는다. 답변의 긴급 안내에 맡긴다
_EMERGENCY = re.compile(
    r"(?<!\d)1(?:19|12|10|09)(?!\d)|일일[구이]|\b911\b|경찰|소방|\bpolice\b|警察|消防"
)
_CAN_YOU = re.compile(r"줄\s?수\s?(?:있|없)\S*")
# "알람"만 말해 동사가 없는 말: "내일 아침 여섯 시 반 알람"
_ONLY_ALARM = re.compile(r"\s*알람\s*(?:하나|좀)?[\s.!~]*")
# 앱에 물은 것마다 무엇을 물었는지. 고쳐 말한 답("20분 늦는다고 보내 줘")은 이것으로 알아본다
_ASKED: dict[DeviceKind, re.Pattern[str]] = {
    "SEND_SMS": re.compile(r"문자를 보낼까요"),
    "CALL_CONTACT": re.compile(r"전화를 걸까요"),
    "FILL_DELIVERY_CART": re.compile(r"장바구니에 담을까요"),
    "CANCEL_ALARM": re.compile(r"알람을 지울까요"),
}
_AGAIN = re.compile(
    rf"(?:보내|걸어|담아|바꿔|고쳐|빼|해){_PLEASE}|{_EN}(?:send|say|text|tell|call|make|change|add)\b|{_JA}"
)
_SMS = re.compile(r"문자|\bsms\b|\btext\b|ショートメール")
# 받는 사람도 내용도 없이 문자를 보내 달라는 말뿐이다: "문자 하나 보내 줘"
_ONLY_SMS = re.compile(
    r"(?:(?:음+|어+|저기|그럼|please|hey)[\s,.]+)?"
    r"(?:(?:문자|sms)(?:를)?\s*(?:좀\s*)?(?:(?:하나|한\s?통)만?\s*)?(?:좀\s*)?(?:보내|해)"
    rf"{_PLEASE}(?:(?<=줄래)\?|(?<=줄래요)\?)?"
    r"|send (?:an? )?(?:text|sms)(?: message)?(?:,? please)?"
    r"|(?:sms|ショートメール)を?送って(?:ください|ね)?)[\s.!。]*"
)


def _sentences(message: str) -> list[str]:
    out = []
    for sentence in own_sentences(message):
        if _THEY_DO.search(sentence):
            continue
        # "7시에 깨워 줄 수 있어?"는 부탁이지만 "알람도 맞춰 줄 수 있어?"는 할 수 있는지 묻는 말이다
        if clocks(sentence) or re.search(_TO, sentence):
            sentence = _CAN_YOU.sub("줘", sentence)
        out.append(sentence)
    return out


def _is_said(kind: DeviceKind, sentence: str) -> bool:
    if kind == "OPEN_APP":
        return bool(_apps_in(sentence))
    bare = kind == "SET_ALARM" and "알람" in sentence and clocks(sentence)
    if bare and _ONLY_ALARM.fullmatch(day_words(sentence)):
        return True
    if _KINDS[kind].search(sentence) is None:
        return False
    if kind in ("SEND_SMS", "CALL_CONTACT") and _TO_ME.search(sentence):
        return False
    if kind == "CALL_CONTACT":
        return _EMERGENCY.search(sentence) is None
    if kind == "FILL_DELIVERY_CART" and "배달" not in sentence:
        # "장바구니에 우유 담아 줘"는 장보기이고, 쿠팡에서 시키는 것은 쇼핑이다
        return not (names_list(sentence) or re.search(_SHOP, sentence))
    return True


def _apps_in(sentence: str) -> list[str]:
    return [app for app, words in _APPS.items() if words.search(sentence)]


def asked_app(app: str, message: str) -> str | None:
    """열 앱. 모델이 고른 app이 말과 맞지 않으면 말에서 찾는다."""
    said = [a for s in _sentences(message) for a in _apps_in(s)]
    return app if app in said else next(iter(said), None)


def only_app_name(text: str, app: str | None) -> bool:
    """찾을 말 자리에 앱의 이름만 있는지."""
    names = _APP_NAMES.get(app or "")
    return bool(names) and bool(
        re.fullmatch(
            rf"(?:\s*(?:{names}|앱|어플|apps?|アプリ))+(?:을|를|에서|を|で)?\s*", plain(text)
        )
    )


def device_kind(message: str) -> DeviceKind | None:
    """message가 폰에 시킨 일. 여럿이면 앞의 종류다."""
    said = _sentences(message)
    return next((kind for kind in _KINDS if any(_is_said(kind, s) for s in said)), None)


def asks_device(kind: str, message: str, pending: str | None = None) -> bool:
    """폰이 할 kind를 이번 말이 분명히 시켰는지. pending은 물어본 일의 글이다."""
    sentences = _sentences(message)
    asked = _ASKED.get(kind)  # type: ignore[call-overload]
    if pending and asked and asked.search(pending) and any(map(_AGAIN.search, sentences)):
        return True
    return any(_is_said(kind, s) for s in sentences)  # type: ignore[arg-type]


def says_sms(message: str, pending: str | None) -> bool:
    """문자라고 말했는지. 부모님께 보내는 질문과 가른다."""
    return _SMS.search(plain(f"{message}\n{(pending or '').partition('내용: ')[0]}")) is not None


def only_asks_sms(message: str) -> bool:
    """누구에게 무엇을 보낼지 말하지 않고 문자를 보내 달라고만 했는지. 빠진 것은 server가 묻는다."""
    return _ONLY_SMS.fullmatch(plain(message).strip()) is not None


def replaces(pending: str | None, *kinds: str) -> bool:
    """물어본 일을 고쳐 다시 시킨 것인지.

    server는 "응"에 기다리는 일을 모두 한다. 앞의 것을 취소하지 않으면 고치기 전의 문자도 나간다.
    """
    return bool(pending) and any(
        kind in kinds and asked.search(pending or "") for kind, asked in _ASKED.items()
    )


# 알아듣지 못해 명령이 없는데 하겠다고 한 답 (#292). 앞에서 앱을 연 대화가 있으면 모델이 "열게요"를
# 따라 하고, 규칙으로 말려도 가끔 남는다
_WANTS_PHONE = re.compile(
    rf"(?:열어|켜|틀어|띄워|실행해|맞춰|보내|걸어|깨워){_KO}"
    rf"|{_EN}(?:open|launch|start|play|turn on|set|send|text|call|wake)\b"
    rf"|(?:開い|開け|起動し|つけ|かけ|流し|送っ|セットし|起こし){_JA}"
)
_PROMISES = re.compile(
    r"(?:열|켤|틀|띄울|실행할|맞출|보낼|걸|깨울"
    r"|(?:열어|켜|틀어|띄워|실행해|맞춰|보내|걸어|깨워)\s?(?:줄|드릴))게(?:요)?(?![가-힣])"
    r"|\b(?:i['’]?ll|i will|let me) (?:open|launch|start|play|turn on|set|send|text|call|wake)\b"
    r"|\bopening\b"
    r"|(?:開く|開ける|起動する|つける|かける|流す|送る|セットする|起こす)(?:ね|よ)"
    r"|(?:開き|起動し|つけ|かけ|流し|送り|セットし|起こし)ます",
    re.IGNORECASE,
)
_NOT_DONE = {
    "ko": "아직 못 했어. 다시 말해 주거나 폰에서 직접 해 줘.",
    "en": "I haven't done that yet. Please say it again, or do it on your phone.",
    "ja": "まだできてないよ。もう一度言うか、スマホで直接やってみてね。",
}
# 하겠다고만 하는 답은 짧다. 이보다 길면 다른 이야기도 있는 답이라 그대로 내보낸다
_PROMISE_LENGTH = 60


def without_promise(chunks: Iterator[str], message: str, language: str) -> Iterator[str]:
    """폰이 할 일을 시켰는데 명령이 없을 때, 하겠다고만 한 짧은 답을 못 했다는 말로 바꾼다."""
    if not any(map(_WANTS_PHONE.search, _sentences(message))):
        yield from chunks
        return
    held = ""
    for chunk in chunks:
        held += chunk
        if len(held) > _PROMISE_LENGTH:
            yield held
            yield from chunks
            return
    if held:
        yield _NOT_DONE[language] if _PROMISES.search(held) else held


# AI가 대신 전화해 전할 말 (server #291). 남의 폰이 울리는 일이라 모델에 맡기지 않고, 누구에게
# 무엇을 전할지 한 문장으로 분명히 말한 것만 알아듣는다
# ponytail: 돌려 말한 것은 놓치고 전처럼 전화 화면을 연다. 실제로 쓴 말을 모아 넓힌다
_TELL = r"(?:전해|전달해|말해|얘기해|이야기해|알려|물어봐|여쭤봐)"
_LEAD = r"\s*(?:(?:아니(?:야|요)?|음+|어+|저기|그럼)[\s,.]+)?"
_NAME_KO = r"(?P<name>[가-힣a-z]{1,10}(?: [가-힣a-z]{1,10})?)"
_AI_CALLS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"{_LEAD}{_NAME_KO}(?:한테|에게|께|에)\s?(?:네가\s|대신\s)?전화(?:를)?\s?"
        rf"(?:해서|걸어서|해\s?가지고|로)[\s,]+(?P<body>.+?)(?:(?<=[다냐라자까])고|(?<=지))\s?"
        rf"(?:좀\s)?{_TELL}{_PLEASE}[\s.!~]*",
        rf"{_LEAD}{_NAME_KO}(?:한테|에게|께)\s(?P<body>.+?[다냐라자까])고\s?(?:대신\s)?"
        rf"전화(?:를)?\s?(?:좀\s)?(?:해|걸어){_PLEASE}[\s.!~]*",
        r"(?:please )?call (?P<name>[a-z]+(?: [a-z]+)?) and (?:tell (?:him|her|them)|say)"
        r"(?: that)? (?P<body>.+?)[\s.!]*",
        r"(?P<name>[^\s、。に]{1,10})に電話して、?(?P<body>.+?)(?:って|と)"
        r"(?:伝えて|言って|聞いて)(?:ください|ね|くれる)?[\s。!]*",
    )
)
# "내일 아침에 전화해서"의 때는 받는 사람이 아니다. 때를 정해 거는 전화는 하지 못한다
_WHEN_NAME = re.compile(
    r"(?:^|\s)(?:오늘|내일|모레|이따\S*|나중\S*|지금|방금|아까|어제|매일|아침|점심|저녁|밤|새벽|오전|오후"
    r"|주말|\S+(?:요일|시간?|분))(?:\s|$)"
)


def ai_call(message: str) -> tuple[str, str] | None:
    """AI가 대신 전화할 사람과 전할 말. 분명히 시킨 말이 아니면 None이다."""
    if len(message) > 300:
        return None
    text = " ".join(message.split())
    said = next((m for p in _AI_CALLS if (m := p.fullmatch(text))), None)
    if said is None:
        return None
    name, body = said["name"].removeprefix("우리 "), said["body"].strip()
    if _EMERGENCY.search(name) or _WHEN_NAME.search(name) or re.search(rf"\S{_TO}\s", body):
        return None
    return name, body
