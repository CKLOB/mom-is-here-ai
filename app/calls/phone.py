"""통화가 말하는 전화번호 검사 (#131).

운영 모델이 위급한 사람에게 "열공공번", "공일공번", "一二九" 같은 틀린 번호를 말했다. 소리 내기 전에
문장마다 전화번호처럼 쓰인 수를 찾아, 허용한 번호나 근거 자료에 있는 번호가 아니면 말하지 않는다.
숫자, 전각 숫자, 한글·한자·가나·영어로 읽은 수를 같은 숫자로 바꿔 본다.

ponytail: 규칙 기반이다. 단위가 붙은 수와 횟수는 빼고, 세 자리부터는 전화 이야기나 위험한 통화일
때만 번호로 본다. 새 모양이 보이면 tests/calls/test_phone.py의 표와 함께 더한다.
"""

import re
from collections.abc import Iterable, Iterator, Set
from dataclasses import dataclass

# 1366은 여성긴급전화다. 성폭력·가정폭력 답에서 모델이 바르게 안내하는 번호라 함께 둔다
ALLOWED = frozenset({"119", "112", "109", "1366"})

_WIDE = str.maketrans("０１２３４５６７８９", "0123456789")
_DASH = r"[-‐‑‒–—−ー－]"
_KO = {c: str(i) for i, cs in enumerate(("공영령", *"일이삼사오", "육륙", *"칠팔구")) for c in cs}
_KANJI = {c: str(i) for i, cs in enumerate(("〇零", *"一二三四五六七八九")) for c in cs}
_KANA = {
    "ぜろ": "0", "ゼロ": "0", "いち": "1", "に": "2", "さん": "3", "よん": "4", "ご": "5",
    "ろく": "6", "なな": "7", "しち": "7", "はち": "8", "きゅう": "9", "きゅー": "9", "く": "9",
}  # fmt: skip
_KANA_WHOLE = {
    "ひゃくじゅうきゅう": "119", "ひゃくじゅうに": "112", "ひゃくきゅう": "109",
    "ひゃくとお": "110",
}  # fmt: skip
_EN = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19",
}  # fmt: skip
_EN_TENS = {
    "twenty": "2", "thirty": "3", "forty": "4", "fifty": "5", "sixty": "6", "seventy": "7",
    "eighty": "8", "ninety": "9",
}  # fmt: skip
_EN_WORD = "|".join(sorted([*_EN, *_EN_TENS, "hundred", "double", "triple"], key=len, reverse=True))
_KANA_WORD = "|".join(sorted(_KANA, key=len, reverse=True))

_ARABIC = re.compile(
    rf"(?P<dash>\d+(?:\s?{_DASH}\s?\d+)+)"
    r"|(?P<spaced>(?:0\d{1,3}[\s.)]+\d{3,4}|1[5-9]\d\d)[\s.]+\d{4}(?!\d))"
    r"|(?P<singles>(?<!\d)\d(?:[\s,、.·・]+\d){2,}(?!\d))"
    r"|(?P<plain>\d+)"
)
_KO_RUN = re.compile(r"(?:하나|둘|[공영령일이삼사오육륙칠팔구십백천열한])+")
_KO_SPACED = re.compile(
    r"(?<![가-힣])[공영령일이삼사오육륙칠팔구](?:[\s,·-]+[공영령일이삼사오육륙칠팔구]){2,}"
)
# 읽은 수 뒤에 올 수 있는 말. 그 밖의 글자가 붙으면 낱말의 일부다(공공일자리)
_KO_AFTER = re.compile(
    r"번|[^가-힣]|$|에|으로|로|[를을은는이가나랑와과야도만]|하고|부터|한테|다|예|입|라|며"
)
# 이삼일, 오륙십: 어림수. 사이사이는 낱말이다
_KO_APPROX = re.compile(r"(?:일이|이삼|삼사|사오|오륙|육칠|칠팔|팔구)[일십백천]|(?:사이){2,}")
_UNITS = "십백천"
_KANJI_RUN = re.compile(r"[〇零一二三四五六七八九十百千]+")
_KANJI_SPACED = re.compile(r"[〇零一二三四五六七八九](?:[\s、・-]+[〇零一二三四五六七八九]){2,}")
_KANA_RUN = re.compile(rf"{'|'.join(_KANA_WHOLE)}|(?:{_KANA_WORD}){{3,}}")
_EN_RUN = re.compile(
    rf"\b(?!oh\b)(?:{_EN_WORD})(?:(?:[\s,-]+|(?<=hundred)\s+and\s+)(?:{_EN_WORD}))*\b", re.I
)

# 한 글자 단위 뒤에 올 수 있는 말. 다른 글자가 이어지면 단위가 아니다(911 호출해, 129 도움 전화)
_UNIT_END = (
    r"(?=[^가-힣]|$|에|으로|로|[이가은는을를도만의간쯤씩면후뒤전안내야반]"
    r"(?:[^가-힣]|$)|까지|부터|정도|동안|마다|이나|이상|이하|이면|이야|짜리|보다|만에|예요|입니|넘)"
)
# 번호가 아니라 양·시간·차례라는 표시
_UNIT = re.compile(
    rf"\s*(?:(?:[분시초개층호원명살세월년주회배장권쪽컵]|일(?!\s*(?:때|거|걸|수)))"
    rf"{_UNIT_END}"
    rf"|도(?!\s*(?:있|전화|신고|연락|가능|돼|좋)){_UNIT_END}"
    r"|시간|개월|주일|[만천억]\s*(?:원|명|개)|킬로|그램|그람|밀리|미리|리터"
    r"|센티|미터|와트|볼트|칼로리|큰술|숟|스푼|페이지|단계|퍼센트|프로(?![가-힣])"
    r"|번\s*(?:째|씩|정도|쯤|버스|출구|코스)"
    r"|[~〜～∼]|에서\s*\d|[%％℃°]|(?:kg|g|ml|cc|l|cm|mm|km|m|w|v)(?![a-z])"
    r"|分|時|秒|度|個|階|号|円|人(?!権)|名|歳|才|月|日(?!本)|年|週|回|杯|本|枚|番目|番線|グラム"
    r"|ミリ|リットル|キロ|センチ|メートル|ワット|パーセント|倍|段|歩|ページ|か月|ヶ月|切"
    r"|[\s-]*(?:minutes?|mins?|hours?|seconds?|secs?|times|reps|o'clock|[ap]\.?m\b|degrees?|percent"
    r"|dollars?|bucks|won|grams?|pounds?|ounces?|cups?|people|friends|steps?|floor|days?|weeks?"
    r"|months?|years?|compressions?|watts?|volts?|st\b|nd\b|rd\b|th\b))",
    re.I,
)
_MONEY = re.compile(rf"\s*(?:원{_UNIT_END}|円|won\b)")
_UNIT_BEFORE = re.compile(r"(?:[$₩¥]|\b(?:room|bus|apartment|apt|route|page)\s+|[A-Za-z])$", re.I)
_YEAR = re.compile(r"(?:19|20)\d\d")
# 심폐소생술의 분당 100~120번
_CPR = re.compile(r"압박|분당|1분에|일\s*분에|compress|per minute|a minute|圧迫|1分", re.I)
# 전화 이야기를 하고 있다
_TALK = re.compile(
    r"전화|신고|호출|번호|상담|연락|센터|구급|응급|경찰|소방|불러"
    r"|\b(?:call|dial|phone|number|hotline|helpline|emergency|police|ambulance)"
    r"|電話|通報|番号|相談|救急|警察|消防|ダイヤル|連絡",
    re.I,
)
# 바로 그 수로 전화하라는 말
_CALL_AFTER = re.compile(
    r"\s*[번番]?(?:으로|로|에다가?|에|한테|を|に|へ)?[^.!?。、,]{0,8}?"
    r"(?:전화|신고|연락|문의|電話|通報|連絡|かけ)"
    r"|\s*번?(?:으로|로|에|을|를)\s*(?:\S{1,4}\s+)?(?:걸|눌|누르|불러|부르)"
    r"|番(?:して|する)"
)
_TO = re.compile(r"\s*[번番]?(?:으로|로|에|に|へ|を)")
_CALL_BEFORE = re.compile(
    r"(?:\b(?:call|dial|phone|number is)\s+|번호(?:는|가|:)?\s*"
    r"|(?:救急|警察|消防|電話|番号|ダイヤル|相談|通報)[^。、]{0,6}?(?:なら|は|が)、?\s*)$",
    re.I,
)


@dataclass(frozen=True)
class _Number:
    start: int
    end: int
    # 읽을 수 없는 엉킨 수(열공공, 백구공)면 빈 문자열
    digits: str
    # 한 자리씩 읽었다(일일구). 양이나 횟수는 이렇게 읽지 않는다
    spelled: bool = False


def _value(run: str, digits: dict[str, str], units: str) -> str | None:
    """백십구, 百十九처럼 자릿수로 읽은 수. 그렇게 읽을 수 없으면 None."""
    total, size, digit = 0, 10_000, 0
    for c in run:
        if c in units:
            unit = 10 ** (units.index(c) + 1)
            if unit >= size:
                return None
            total, size, digit = total + (digit or 1) * unit, unit, 0
        elif digit or digits[c] == "0" or size == 1:
            return None
        else:
            digit = int(digits[c])
    return str(total + digit)


def _korean(text: str) -> Iterator[_Number]:
    for m in _KO_SPACED.finditer(text):
        if _KO_AFTER.match(text, m.end()):
            digits = "".join(_KO[c] for c in m.group() if c in _KO)
            yield _Number(m.start(), m.end(), digits, spelled=True)
    for m in _KO_RUN.finditer(text):
        run, end = m.group(), m.end()
        # "일일구이야"의 '이'는 조사다
        subject = run.endswith("이") and _digits(run[:-1]) in ALLOWED
        if (run[-1] in "이일" and re.match(r"[야나고라며지]", text[end:])) or (
            subject and re.match(r"\s|$", text[end:])
        ):
            run, end = run[:-1], end - 1
        if len(run) < 2 or _KO_APPROX.match(run) or not _KO_AFTER.match(text, end):
            continue
        follows = text[end:]
        # 앞말에 붙었으면 '번'이 뒤에 있을 때만 수로 본다
        if re.search(r"[가-힣]$", text[: m.start()]) and not follows.startswith("번"):
            continue
        # "일일이 전화해"의 일일이는 하나씩이라는 말이다
        if run == "일일이" and not re.match(r"번|에|로|를|나|[,.!?]|$", follows):
            continue
        digits = _digits(run)
        if digits:
            yield _Number(m.start(), end, digits, spelled=not set(run) & set(_UNITS))
        elif len(run) >= 3 and (
            follows.startswith("번") or (_TO.match(follows) and _CALL_AFTER.match(follows))
        ):
            yield _Number(m.start(), end, "")


def _digits(run: str) -> str:
    run = run.replace("하나", "일").replace("둘", "이")
    if all(c in _KO for c in run):
        return "".join(_KO[c] for c in run)
    if "열" in run or "한" in run:
        return ""
    return _value(run, _KO, _UNITS) or ""


def _japanese(text: str) -> Iterator[_Number]:
    for m in _KANJI_SPACED.finditer(text):
        digits = "".join(_KANJI[c] for c in m.group() if c in _KANJI)
        yield _Number(m.start(), m.end(), digits, spelled=True)
    for m in _KANJI_RUN.finditer(text):
        run = m.group()
        if all(c in _KANJI for c in run):
            digits = "".join(_KANJI[c] for c in run)
            yield _Number(m.start(), m.end(), digits, spelled=True)
        else:
            yield _Number(m.start(), m.end(), _value(run, _KANJI, "十百千") or "")
    for m in _KANA_RUN.finditer(text):
        words = re.findall(_KANA_WORD, m.group())
        end = m.end()
        if len(words) > 3 and words[-1] == "に":  # "いちいちきゅうに"의 に는 조사다
            words, end = words[:-1], end - 1
        if whole := _KANA_WHOLE.get(m.group()):
            yield _Number(m.start(), m.end(), whole)
        elif sum(len(w) > 1 for w in words) >= 2:  # "にしに" 같은 조사 묶음은 수가 아니다
            yield _Number(m.start(), end, "".join(_KANA[w] for w in words), spelled=True)


def _english(text: str) -> Iterator[_Number]:
    for m in _EN_RUN.finditer(text):
        words = [w for w in re.findall(r"[a-z]+", m.group().lower()) if w != "and"]
        digits, repeat, spelled = "", 1, True
        for i, word in enumerate(words):
            before = words[i - 1] if i else ""
            if word in ("double", "triple"):
                repeat = 2 if word == "double" else 3
            elif word == "hundred":
                digits, spelled = (digits or "1") + "00", False
            else:
                part = _EN.get(word) or _EN_TENS[word] + "0"
                if before in _EN_TENS and len(part) == 1:  # twenty one
                    digits = digits[:-1] + part
                elif before == "hundred" or (
                    before in _EN_TENS and i > 1 and words[i - 2] == "hundred"
                ):
                    digits = digits[: -len(part)] + part
                else:
                    digits += part * repeat
                repeat = 1
        yield _Number(m.start(), m.end(), digits, spelled=spelled)


def _arabic(text: str) -> Iterator[_Number]:
    for m in _ARABIC.finditer(text):
        around = text[max(m.start() - 2, 0) : m.start()], text[m.end() : m.end() + 2]
        if re.search(r"\d[.,:]$", around[0]) or re.match(r"[.,:]\d", around[1]):
            continue  # 3.5, 1,000, 9:30
        if re.fullmatch(r"(?:19|20)\d\d-\d\d?-\d\d?", m.group()):
            continue  # 날짜
        parts = re.findall(r"\d+", m.group())
        digits = "".join(parts)
        phone = (
            len(digits) >= 7
            or (len(parts) >= 3 and all(len(p) == 1 for p in parts))
            or (digits.startswith("0") and len(digits) >= 5)
        )
        if m.lastgroup == "dash" and not phone:
            continue  # 3-4, 100-120: 범위
        yield _Number(m.start(), m.end(), digits, spelled=m.lastgroup == "singles")


def _numbers(text: str) -> list[_Number]:
    """겹치지 않는 수. 먼저 나온 것, 같은 자리면 긴 것을 고른다."""
    found = [*_arabic(text), *_korean(text), *_japanese(text), *_english(text)]
    picked: list[_Number] = []
    for n in sorted(found, key=lambda n: (n.start, -n.end)):
        if not picked or n.start >= picked[-1].end:
            picked.append(n)
    return picked


def _is_phone(text: str, n: _Number, talking: bool) -> bool:
    before, after = text[: n.start], text[n.end :]
    called_before = _CALL_BEFORE.search(before) is not None
    # 0으로 시작하거나 긴 수, "번호는" 바로 뒤의 수는 단위처럼 보이는 말이 와도 번호다
    long = n.digits.startswith("0") or len(n.digits) >= 7
    surely = long or (called_before and len(n.digits) >= 3)
    amount = _MONEY.match(after) if surely else _UNIT.match(after)
    if amount or _UNIT_BEFORE.search(before):
        return False
    if not n.digits:
        return True
    called = called_before or _CALL_AFTER.match(after) is not None
    aimed = called_before or (called and _TO.match(after) is not None)
    if len(n.digits) < 3:
        # "10번 전화했어"는 횟수다. 한글 두 글자(사이에, 이사로)는 낱말과 구별할 수 없다
        korean = re.match(r"[가-힣]", text[n.start]) is not None
        return len(n.digits) == 2 and aimed and not (n.spelled and korean)
    if n.spelled and n.digits in ("123", "321", "1234") and not called:
        return False  # 숨을 고르거나 박자를 세는 말
    if long:
        return True
    if n.spelled and after[:1] in ("번", "番"):
        return True
    if _CPR.search(text) and 100 <= int(n.digits) <= 120 and not called:
        return False
    if re.fullmatch(r"10+", n.digits) or _YEAR.fullmatch(n.digits):
        return aimed  # "백 번 말해도", 연도
    return called or talking


def _split_allowed(digits: str) -> list[str]:
    """허용 번호. 붙여 읽은 것("one one nine, one one two")은 나눈다. 아니면 빈 목록."""
    if digits in ALLOWED:
        return [digits]
    parts = [digits[i : i + 3] for i in range(0, len(digits), 3)]
    return parts if parts and all(p in ALLOWED for p in parts) else []


def to_digits(text: str, *, talking: bool = False) -> str:
    """전화번호로 쓴 허용 번호의 다른 표기(일일구, 一一九, one one nine)를 숫자로 바꾼다."""
    plain = text.translate(_WIDE)
    talking = talking or _TALK.search(plain) is not None
    for n in reversed(_numbers(plain)):
        if (parts := _split_allowed(n.digits)) and _is_phone(plain, n, talking):
            plain = plain[: n.start] + ", ".join(parts) + plain[n.end :]
            text = text[: n.start] + ", ".join(parts) + text[n.end :]
    return text


def known_numbers(texts: Iterable[str]) -> frozenset[str]:
    """근거 자료에 적힌 번호. 양과 시간은 뺀다."""
    return frozenset(
        n.digits
        for text in (t.translate(_WIDE) for t in texts)
        for n in _numbers(text)
        if len(n.digits) >= 3 and _is_phone(text, n, talking=True)
    )


def vet_numbers(sentence: str, *, talking: bool = False, known: Set[str] = ALLOWED) -> str | None:
    """말해도 되는 문장이면 119·112·109를 숫자로 고쳐서, 틀린 번호가 있으면 None을 돌려준다.

    talking은 앞뒤 말이 전화 이야기이거나 위험한 통화라는 뜻이다. known은 허용 번호에 더해 말해도
    되는, 근거 자료의 번호다.
    """
    sentence = to_digits(sentence, talking=talking)
    plain = sentence.translate(_WIDE)
    talking = talking or _TALK.search(plain) is not None
    for n in _numbers(plain):
        if not _is_phone(plain, n, talking) or n.digits in known or _split_allowed(n.digits):
            continue
        # 지역번호를 빼고 말한 번호
        if len(n.digits) >= 7 and any(k.endswith(n.digits) for k in known):
            continue
        return None
    return sentence


def about_phone(text: str) -> bool:
    return _TALK.search(text) is not None
