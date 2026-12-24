"""사용자가 말한 날짜와 시각을 코드로 계산한다 (#225). 모델의 날짜 계산을 그대로 믿지 않는다.

짐작하는 규칙은 docs/adr/0012에 있다. 바꾸면 그 문서의 후속 ADR도 쓴다.

ponytail: 흔한 말만 안다. 명절이나 "월말"은 None이라 모델이 고른 날짜를 쓰고, "세 시 십 분 전" 같은
시각은 비운다. 자주 놓치는 말이 보이면 tests/actions/test_when.py의 표와 함께 더한다.
"""

import datetime as dt
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Literal

# 무엇에 쓸 날짜인지. 추가할 날과 옮길 날은 앞으로 올 날이고, 찾을 날은 오늘이나 지난 날일 수 있다
type Use = Literal["add", "find", "move"]


class Unclear(ValueError):
    """날짜를 말했지만 하루로 정할 수 없다. 모델이 고른 날짜도 쓰지 않는다."""


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


_NATIVE = {
    "한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
    "열": 10, "열한": 11, "열두": 12,
}  # fmt: skip
_EN_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30,
}  # fmt: skip
_DIGITS = {c: n for cs in ("일이삼사오육칠팔구", "一二三四五六七八九") for n, c in enumerate(cs, 1)}
_KO_NATIVE = r"열\s?한|열\s?두|열|한|두|세|네|다섯|여섯|일곱|여덟|아홉"
_SINO = r"[일이삼사오육칠팔구십]+"
_KANJI = r"[一二三四五六七八九十]+"
_EN_NUMBER = "|".join(sorted(_EN_WORDS, key=len, reverse=True))


def _number(text: str) -> int:
    text = "".join(text.split())
    if text.isdecimal():
        return int(text)
    if known := _NATIVE.get(text) or _EN_WORDS.get(text):
        return known
    # 이십오, 二十五
    tens, ten, ones = text.replace("十", "십").rpartition("십")
    if any(len(part) > 1 for part in (tens, ones)):
        raise Unclear
    return (_DIGITS.get(tens, 1) * 10 if ten else 0) + _DIGITS.get(ones, 0)


_ONES = {"하나": 1, "둘": 2, "셋": 3, "넷": 4}
_COUNT = re.compile(
    rf"(?P<one>{'|'.join(_ONES)})|(?:{_KO_NATIVE})(?!트)|\b(?:{_EN_NUMBER})\b|{_KANJI}|{_SINO}"
)


def count(text: str) -> int | None:
    """ "두 마리", "2개", "하나"의 수. 없으면 None이다."""
    text = _plain(text)
    if digits := re.search(r"\d+", text):
        return int(digits[0])
    m = _COUNT.search(text)
    try:
        return (_ONES[m["one"]] if m["one"] else _number(m[0])) if m else None
    except Unclear:
        return None


# 오늘부터 센 날. 긴 말부터 찾고, 찾은 말은 지워 "내일모레"의 "모레"를 다시 세지 않는다
_RELATIVE: tuple[tuple[int, str], ...] = (
    (3, r"글피|明々後日|しあさって"),
    (2, r"(?:내일\s*)?모레|(?:the )?day after tomorrow|明後日|あさって"),
    (-2, r"그저께|그제|엊그제|(?:the )?day before yesterday|一昨日|おととい"),
    (-1, r"어제|yesterday|昨日|きのう"),
    (1, r"내일|(?<![가-힣])낼|tomorrow|明日|あした|あす"),
    (0, r"오늘|이따가?|today|tonight|this (?:morning|afternoon|evening)|今日|きょう|今夜|今晩"),
)
_KO_DAYS = {
    "하루": 1, "이틀": 2, "사흘": 3, "나흘": 4, "닷새": 5, "엿새": 6, "열흘": 10, "보름": 15,
    "일주일": 7,
}  # fmt: skip
_AFTER = r"\s*(?:뒤|후|있다|만|더)"
_LATER = (
    re.compile(rf"(?P<named>{'|'.join(_KO_DAYS)})(?!\s*종일)(?:{_AFTER})?"),
    re.compile(rf"(?P<days>\d{{1,3}}|{_SINO})\s*일{_AFTER}"),
    re.compile(rf"(?P<weeks>\d{{1,2}}|{_KO_NATIVE}|{_SINO})\s*주일?{_AFTER}"),
    re.compile(rf"\b(?:in|by)\s+(?P<days>\d{{1,3}}|{_EN_NUMBER})\s+days?\b"),
    re.compile(rf"\b(?:in|by)\s+(?P<weeks>\d{{1,2}}|{_EN_NUMBER})\s+weeks?\b"),
    re.compile(rf"\b(?P<days>\d{{1,3}}|{_EN_NUMBER})\s+days?\s+(?:later|from now)\b"),
    re.compile(rf"\b(?P<weeks>\d{{1,2}}|{_EN_NUMBER})\s+weeks?\s+(?:later|from now)\b"),
    re.compile(rf"(?P<days>\d{{1,3}}|{_KANJI})日後"),
    re.compile(rf"(?P<weeks>\d{{1,2}}|{_KANJI})週間後"),
)

_WEEKS = {
    "다다음": 2, "week after next": 2, "再来週": 2,
    "다음": 1, "담": 1, "next": 1, "next week": 1, "来週": 1,
    "이번": 0, "this": 0, "this week": 0, "今週": 0,
    "지난": -1, "저번": -1, "last": -1, "last week": -1, "先週": -1,
}  # fmt: skip
_KO_WEEK = "다다음|다음|담|이번|지난|저번"
_JA_WEEK = "再来週|来週|今週|先週"
_EN_WEEK = "week after next|next week|this week|last week"
_EN_DAY = r"(?P<day>mon|tue|wed|thu|fri|sat|sun)(?:s|nes|rs?|ur)?(?:day)?\b"
_WEEKDAY = (
    re.compile(rf"(?:(?P<week>{_KO_WEEK})\s*주\s*)?(?P<day>[월화수목금토일])\s*요일"),
    re.compile(rf"(?:(?P<week>{_JA_WEEK})の?)?(?P<day>[月火水木金土日])曜日?"),
    re.compile(rf"\b{_EN_DAY}\s+(?P<week>{_EN_WEEK})\b"),
    re.compile(rf"\b(?:(?:the\s+)?(?P<week>{_EN_WEEK}|next|this|last)\s+(?:on\s+)?)?{_EN_DAY}"),
)
_WEEKEND = re.compile(
    rf"(?:(?P<ko>{_KO_WEEK})\s*(?:주\s*)?)?주말|(?:(?P<en>next|this|last)\s+)?weekend"
    rf"|(?:(?P<ja>{_JA_WEEK})の)?週末"
)
_WEEK_ONLY = re.compile(rf"(?P<ko>{_KO_WEEK})\s*주|(?P<en>{_EN_WEEK})|(?P<ja>{_JA_WEEK})")
_DAY_NAMES = ("월화수목금토일", "月火水木金土日")
_EN_DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

_EN_MONTHS = (
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
)  # fmt: skip
_EN_MONTH = rf"(?P<name>{'|'.join(_EN_MONTHS)})[a-z]*\.?"
_NTH = r"(?:st|nd|rd|th)?"
_DATE = (
    re.compile(r"(?P<y>\d{4})[-./](?P<m>\d{1,2})[-./](?P<d>\d{1,2})"),
    re.compile(r"(?:(?P<y>\d{4})\s*년\s*)?(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일"),
    re.compile(r"(?:(?P<y>\d{4})年)?(?P<m>\d{1,2})月(?P<d>\d{1,2})日"),
    re.compile(rf"\b{_EN_MONTH}\s+(?P<d>\d{{1,2}}){_NTH}\b(?:,?\s+(?P<y>\d{{4}}))?"),
    re.compile(rf"\b(?P<d>\d{{1,2}}){_NTH}\s+(?:of\s+)?{_EN_MONTH}(?:,?\s+(?P<y>\d{{4}}))?"),
    re.compile(r"(?<![\d/])(?P<m>\d{1,2})/(?P<d>\d{1,2})(?![\d/])"),
)
_DAY_OF_MONTH = re.compile(
    r"(?:(?P<ko>이번|다음|지난)\s*달\s*)?(?<!\d)(?P<d>\d{1,2})\s*일(?!\s*(?:간|동안|치))"
    r"|(?:(?P<ja>今月|来月|先月)の?)?(?<!\d)(?P<d2>\d{1,2})日(?!間)"
    r"|\bthe\s+(?P<d3>\d{1,2})(?:st|nd|rd|th)\b(?:\s+(?:of\s+)?(?P<en>next|this|last)\s+month)?"
)
_MONTHS = {"이번": 0, "다음": 1, "지난": -1, "今月": 0, "来月": 1, "先月": -1}
_MONTH_ONLY = re.compile(r"(?:이번|다음|지난)\s*달|(?:this|next|last) month|[今来先]月")


def _month_later(today: dt.date, months: int, day: int) -> dt.date:
    year, month = divmod(today.year * 12 + today.month - 1 + months, 12)
    return dt.date(year, month + 1, day)


def _named_date(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    got = m.groupdict()
    month = _EN_MONTHS.index(got["name"]) + 1 if got.get("name") else int(got["m"])
    if got["d"] and got.get("y"):
        return dt.date(int(got["y"]), month, int(got["d"]))
    # 해를 말하지 않으면 추가할 날은 앞으로 올 날, 찾을 날은 가장 가까운 날이다
    days = [dt.date(today.year + n, month, int(got["d"])) for n in (-1, 0, 1)]
    if use == "find":
        return min(days, key=lambda d: abs(d - today))
    return next(d for d in days if d >= today)


def _day_of_month(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    number = int(m["d"] or m["d2"] or m["d3"])
    word = m["ko"] or m["ja"]
    if word or m["en"]:
        return _month_later(today, _MONTHS[word] if word else _WEEKS[m["en"]], number)
    this = _month_later(today, 0, number)
    return this if use == "find" or this >= today else _month_later(today, 1, number)


def _later_day(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    got = m.groupdict()
    if name := got.get("named"):
        days = _KO_DAYS[name]
    elif got.get("days"):
        days = _number(got["days"])
    else:
        days = _number(got["weeks"]) * 7
    return today + dt.timedelta(days)


def _in_week(today: dt.date, weeks: int, weekday: int) -> dt.date:
    """한 주는 월요일에 시작한다."""
    return today + dt.timedelta(weekday - today.weekday() + 7 * weeks)


def _weekday(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    name = m["day"]
    if name in _EN_DAY_NAMES:
        number = _EN_DAY_NAMES.index(name)
    else:
        number = next(names.index(name) for names in _DAY_NAMES if name in names)
    if m["week"]:
        return _in_week(today, _WEEKS[m["week"]], number)
    ahead = (number - today.weekday()) % 7
    # 오늘 할 일을 말할 때는 요일 대신 오늘이라고 한다
    return today + dt.timedelta(ahead or (0 if use == "find" else 7))


def _weekend(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    weeks = _WEEKS[m["ko"] or m["en"] or m["ja"] or "이번"]
    # 일요일에 말한 이번 주말은 오늘이다
    return today if weeks == 0 and today.weekday() == 6 else _in_week(today, weeks, 5)


def _week_only(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    weeks = _WEEKS[m["ko"] or m["en"] or m["ja"]]
    if use != "move" or weeks < 1:
        raise Unclear
    return today + dt.timedelta(7 * weeks)


def _month_only(m: re.Match[str], today: dt.date, use: Use) -> dt.date:
    raise Unclear


type _Find = Callable[[re.Match[str], dt.date, Use], dt.date]
_FINDERS: tuple[tuple[re.Pattern[str], _Find], ...] = (
    *((p, _named_date) for p in _DATE),
    *((p, _later_day) for p in _LATER),
    *((p, _weekday) for p in _WEEKDAY),
    (_WEEKEND, _weekend),
    (_DAY_OF_MONTH, _day_of_month),
    (_WEEK_ONLY, _week_only),
    (_MONTH_ONLY, _month_only),
)
_SAID_PAST = re.compile(r"지난|저번|last|先[週月]|\d{4}")


def day(text: str, today: dt.date, use: Use) -> dt.date | None:
    """말한 날짜. 아는 말이 없으면 None이고, 하루로 정할 수 없으면 Unclear를 던진다."""
    rest = _plain(text)
    repeats = 0
    for pattern in _COUNTED:
        # "3일마다"의 3일은 날짜가 아니다
        rest, count = pattern.subn(" ", rest)
        repeats += count
    found: set[dt.date] = set()
    past_ok = use == "find" or _SAID_PAST.search(rest) is not None
    for delta, words in _RELATIVE:
        rest, count = re.subn(words, " ", rest)
        if count:
            found.add(today + dt.timedelta(delta))
            past_ok = past_ok or delta < 0
    try:
        for pattern, find in _FINDERS:
            found |= {find(m, today, use) for m in pattern.finditer(rest)}
            rest = pattern.sub(" ", rest)
    except (ValueError, OverflowError) as e:  # 2월 30일
        raise Unclear from e
    if not found and not repeats:
        return None
    if len(found) != 1 or not past_ok and min(found) < today:
        raise Unclear
    return found.pop()


_AM = re.compile(r"오전|새벽|아침|(?<![a-z])a\.?m(?![a-z])|morning|午前|朝")
_PM = re.compile(r"오후|저녁|(?<![a-z])p\.?m(?![a-z])|afternoon|evening|dinner|午後|夕方|夕食")
_NIGHT = re.compile(r"(?<![가-힣])밤|오늘밤|\bnight|tonight|夜|晩")
_NOON = re.compile(r"낮|점심|\blunch|昼")
_CLOCK = tuple(
    re.compile(p)
    for p in (
        r"(?<![\d:])(?P<h>\d{1,2}):(?P<m>\d{2})(?!\d)",
        rf"(?<!\d)(?P<h>\d{{1,2}}|{_KO_NATIVE})\s*시(?![간작험장])\s*"
        rf"(?:(?P<half>반)|(?P<m>\d{{1,2}}|{_SINO})\s*분)?",
        rf"(?<!\d)(?P<h>\d{{1,2}}|{_KANJI})時(?!間)(?:(?P<half>半)|(?P<m>\d{{1,2}}|{_KANJI})分)?",
        rf"\b(?P<half>half past)\s+(?P<h>\d{{1,2}}|{_EN_NUMBER})\b",
        rf"\b(?P<h>\d{{1,2}}|{_EN_NUMBER})\s*(?:o'?clock\b|(?=[ap]\.?m(?![a-z])))",
        rf"^\s*(?:(?:at|by|around|to|until|till|from)\s+)*(?P<h>\d{{1,2}}|{_EN_NUMBER})"
        r"(?:\s+(?:in the|at|this)\s+[a-z]+)?\s*$",
    )
)
# 문장 안의 "from 2 to 4", "at 7". 뒤에 다른 낱말이 오면 "to 4 people"일 수 있어 보지 않는다
_EN_BARE = re.compile(
    rf"\b(?:from|to|at|till|until)\s+(?P<h>\d{{1,2}}|{_EN_NUMBER})\b"
    r"(?=\s*(?:$|[,.!?]|(?:to|on|at|not|instead|please|today|tomorrow|now)\b))(?![:.]\d)"
)
_IN_SENTENCE = tuple(re.compile(rf"(?:{p.pattern})(?:\s*[ap]\.?m\b\.?)?") for p in _CLOCK[:-1])


def clocks(text: str) -> list[str]:
    """문장에서 시각을 말한 글자들."""
    rest = _plain(text)
    found = []
    for pattern in _IN_SENTENCE:
        found += [m.group().strip() for m in pattern.finditer(rest)]
        rest = pattern.sub(" ", rest)
    return [*found, *(m["h"] for m in _EN_BARE.finditer(rest))]


def without_when(text: str) -> str:
    """날짜와 시각, "저녁" 같은 때를 뺀 나머지 글. 뺀 것이 없으면 다듬은 글 그대로다."""
    rest = _plain(text)
    for pattern in (_SOON, *_IN_SENTENCE, _EN_BARE, *_COUNTED):
        rest = pattern.sub(" ", rest)
    for _, words in _RELATIVE:
        rest = re.sub(words, " ", rest)
    for pattern in (*(p for p, _ in _FINDERS), _AM, _PM, _NIGHT, _NOON):
        rest = pattern.sub(" ", rest)
    return rest


# 때에 붙어 뜻이 없는 말
_WHEN_ENDS = re.compile(r"(?:^|\s)(?:에|으로|로|쯤|정도|반)(?=\s|$)")


def day_words(text: str) -> str:
    """때와 거기 붙은 조사를 뺀 나머지 글."""
    return _WHEN_ENDS.sub(" ", without_when(text))


# 시각 바로 앞의 "아침", "매일 저녁에"와 바로 뒤의 "in the morning"
HALF_DAY_BEFORE = re.compile(
    rf"(?:{'|'.join(p.pattern for p in (_AM, _PM, _NIGHT, _NOON))})"
    r"(?:\s?(?:에|마다|の|に|、|,|at\b|around\b|by\b))?\s?$"
)
HALF_DAY_AFTER = re.compile(
    r"\s?(?:(?:in the|at|this|tomorrow|every)\s)?(?:morning|afternoon|evening|night)\b"
)


def half_day(text: str) -> str:
    """말에 있는 "오전", "저녁" 같은 때. am, pm, night, noon 가운데 하나이고 없으면 빈 글자다."""
    return _half_day(_plain(text))


def _hinted(hint: str, hour: int) -> str:
    """시각에 붙지 않은 "아침", "저녁"이 이 시각에도 맞는 말이면 그 때.

    "아침 회의 2시로"의 2시는 오후이고, "점심 약속 9시로"의 9시는 알 수 없다.
    """
    half = half_day(hint)
    fits = {
        "am": 5 <= hour <= 11 or "새벽" in hint,
        "pm": True,
        "night": 6 <= hour <= 11,
        "noon": not 7 <= hour <= 9,
    }
    return half if fits.get(half) else ""


def _half_day(text: str) -> str:
    for name, words in (("am", _AM), ("pm", _PM), ("night", _NIGHT), ("noon", _NOON)):
        if words.search(text):
            return name
    return ""


def clock(text: str, *, part: str = "", hint: str = "", guess: str | None = None) -> dt.time | None:
    """말한 시각. 모르거나 어느 날의 시각인지 갈리면(자정, 밤 12시) None이다.

    오전·오후를 말하지 않았으면 part(시각 바로 앞뒤의 말)와 hint(일의 이름이나 날짜)의 "저녁"이나
    "아침"을 보고, 없으면 1~6시는 오후, 12시는 낮으로 본다. 7~11시는 모델이 문맥으로 고른 guess가
    같은 시각의 오후일 때만 오후로 본다.
    """
    text = _plain(text)
    if re.search(r"정오|(?<![a-z])noon|正午", text):
        return dt.time(12)
    m = next((m for p in _CLOCK if (m := p.search(text))), None)
    if m is None:
        return None
    got = m.groupdict()
    try:
        minute = 30 if got.get("half") else _number(got["m"]) if got.get("m") else 0
        hour = _number(m["h"])
        half_day = _half_day(text) or _half_day(_plain(part)) or _hinted(hint, hour)
        if 12 < hour < 24 or hour == 0 or m["h"].startswith("0"):
            return dt.time(hour, minute)
        spoken = dt.time(hour % 12, minute)
    except ValueError:
        return None
    if hour > 12:
        return None
    if half_day == "am":
        return spoken
    evening = spoken.replace(hour=spoken.hour + 12)
    if half_day == "pm":
        return evening
    if half_day == "noon":
        return spoken if hour in (10, 11) else evening
    if half_day == "night":
        return evening if 6 <= hour <= 11 else None
    if 7 <= hour <= 11 and guess != f"{evening:%H:%M}":
        return spoken
    return evening


def alarm_clock(text: str, *, part: str = "", hint: str = "") -> tuple[dt.time | None, bool]:
    """알람 시각과, 오전인지 오후인지 말하지 않아 모르는지. 모르면 오전 시각을 준다 (#238).

    일정과 달리 짐작하지 않는다. 틀리면 엉뚱한 때 울리거나 울리지 않는다.
    """
    morning, evening = (clock(text, part=part or half) for half in ("오전", "오후"))
    if morning == evening or morning is None:
        return morning, False
    if _hinted(hint, morning.hour or 12):
        return clock(text, hint=hint), False
    return morning, True


_SPAN = (
    (60, re.compile(rf"(?P<n>\d{{1,2}}|{_KO_NATIVE})\s*시간(?:\s*(?P<half>반))?")),
    (60, re.compile(rf"(?P<n>\d{{1,2}}|{_KANJI})時間(?P<half>半)?")),
    (
        60,
        re.compile(rf"\b(?P<n>\d{{1,2}}|{_EN_NUMBER})\s*(?:hours?|hrs?)\b(?P<half>\s+and a half)?"),
    ),
    (1, re.compile(rf"(?P<n>\d{{1,3}}|{_SINO})\s*분")),
    (1, re.compile(rf"(?P<n>\d{{1,3}}|{_KANJI})分")),
    (1, re.compile(rf"\b(?P<n>\d{{1,3}}|{_EN_NUMBER})\s*(?:minutes?|mins?)\b")),
)
_FROM_NOW = re.compile(r"뒤|후|있다|이따|後|\bin\b|later|from now")


def span(text: str) -> int | None:
    """말한 길이(분). 없으면 None."""
    text = _plain(text)
    if "half an hour" in text:
        return 30
    try:
        minutes = sum(
            _number(m["n"]) * unit + (30 if m.groupdict().get("half") else 0)
            for unit, p in _SPAN
            for m in p.finditer(text)
        )
    except ValueError:
        return None
    return minutes or None


def later(text: str, now: dt.datetime) -> dt.datetime | None:
    """ "30분 뒤"처럼 지금부터 센 때. 분 아래는 버린다."""
    if not _FROM_NOW.search(_plain(text)) or clock(text) is not None:
        return None
    minutes = span(text)
    if minutes is None:
        return None
    return (now + dt.timedelta(minutes=minutes)).replace(second=0, microsecond=0)


_HOURS_KO = rf"(?:\d{{1,2}}|{_KO_NATIVE})\s*시간(?:\s*반)?"
_MINUTES_KO = rf"(?:\d{{1,3}}|{_SINO})\s*분"
_SPAN_EN = (
    rf"(?:half an hour|(?:\d{{1,3}}|{_EN_NUMBER})\s*(?:hours?|hrs?|minutes?|mins?)"
    r"(?:\s+and a half)?)"
)
_SOON = re.compile(
    # "30분 뒤로 미뤄"는 원래 시각에서 세는 말이고, "밥 먹고 30분 뒤"는 지금부터가 아니다
    rf"(?<![고면]\s)(?<![후음]\s)(?:{_HOURS_KO}(?:\s*{_MINUTES_KO})?|{_MINUTES_KO})\s*"
    r"(?:뒤|후|있다|이따)(?!\s*로)"
    rf"|(?:(?:\d{{1,2}}|{_KANJI})時間半?|(?:\d{{1,3}}|{_KANJI})分)後"
    rf"|\bin\s+{_SPAN_EN}|\b{_SPAN_EN}\s+(?:later|from now)\b"
)


def soon(message: str, now: dt.datetime) -> dt.datetime | None:
    """말 전체에서 찾은 "30분 뒤". 하나로 정할 수 없으면 None이다."""
    found = _SOON.findall(_plain(message))
    return later(found[0], now) if len(found) == 1 else None


_NAMED_DAY = r"(?:월|화|수|목|금|토|일)요일|(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_EVERY = (
    (1, re.compile(rf"(?P<n>\d{{1,3}}|{_SINO})\s*일\s*(?:마다|에\s*한\s*번)")),
    (7, re.compile(rf"(?P<n>\d{{1,2}}|{_KO_NATIVE}|{_SINO})\s*주일?\s*(?:마다|에\s*한\s*번)")),
    (1, re.compile(rf"\bevery\s+(?P<n>\d{{1,3}}|{_EN_NUMBER})\s+days\b")),
    (7, re.compile(rf"\bevery\s+(?P<n>\d{{1,2}}|{_EN_NUMBER})\s+weeks\b")),
    (1, re.compile(rf"(?P<n>\d{{1,3}}|{_KANJI})日(?:ごと|おき|に(?:一|1)回)")),
    (7, re.compile(rf"(?P<n>\d{{1,2}}|{_KANJI})週間?(?:ごと|おき|に(?:一|1)回)")),
)
_KO_EVERY = re.compile(rf"({'|'.join(_KO_DAYS)})\s*(?:마다|에\s*한\s*번)|하루\s*걸러")
_COUNTED = (_KO_EVERY, *(p for _, p in _EVERY))
_EVERY_NAMED = (
    (2, re.compile(r"격일|\bevery other day\b|隔日")),
    (14, re.compile(r"격주|\bevery other week\b|隔週")),
    (
        1,
        re.compile(
            r"매일|날마다|(?:아침|저녁|밤)마다|\bevery ?day\b|\bdaily\b|毎[日朝晩]"
            r"|\bevery (?:morning|afternoon|evening|night)\b"
        ),
    ),
    (
        7,
        re.compile(
            rf"매\s*주(?!말)|(?:{_NAMED_DAY})\s*마다|\bweekly\b|毎週"
            rf"|\bevery (?:week\b|{_NAMED_DAY})"
        ),
    ),
)


def every(text: str) -> int | None:
    """ "매주", "3일마다"처럼 말한 반복이 며칠마다인지. 날 수로 셀 수 없으면 None."""
    text = _plain(text)
    if m := _KO_EVERY.search(text):
        return _KO_DAYS[m[1]] if m[1] else 2
    try:
        for unit, p in _EVERY:
            if m := p.search(text):
                days = _number(m["n"]) * unit
                return days if 0 < days <= 365 else None
    except Unclear:
        return None
    return next((days for days, p in _EVERY_NAMED if p.search(text)), None)


_WEEKLY_ON = re.compile(
    rf"매\s*주\s*(?P<ko>[월화수목금토일]\s*요일)|(?P<ko2>[월화수목금토일]\s*요일)\s*마다"
    rf"|\bevery\s+(?P<en>{_NAMED_DAY})|毎週の?(?P<ja>[月火水木金土日]曜)"
)


def first_weekly_day(message: str, today: dt.date) -> dt.date | None:
    """ "매주 월요일"의 첫 날. 요일이 없거나 여럿이면 None이다."""
    found = [next(g for g in m.groups() if g) for m in _WEEKLY_ON.finditer(_plain(message))]
    return day(found[0], today, "add") if len(found) == 1 else None


# 매주 돌아오는 요일 (#258): "매주 화요일 목요일", "화목마다", "평일마다", "every Tuesday"
# 빈칸 하나를 두 가지로 맞추지 않게 쓴다. 되풀이한 말에서 끝나지 않게 된다
_KO_SEP = r",|·|/|&|이랑|랑|하고|이나|과|와|및|에|엔|부터|에서|~|-"
_KO_AND = rf"(?:\s?(?:{_KO_SEP}))?\s?(?:그리고\s?)?(?:매\s?주\s?)?"
_KO_DAYS_SAID = (
    rf"(?:(?<![가-힣])[월화수목금토일]\s?요일(?:{_KO_AND}[월화수목금토일]\s?요일){{0,6}}"
    # "월수금", "화, 목요일", "월~금". 한 글자만으로는 요일인지 모른다. "금일"은 오늘이다
    r"|(?<![가-힣])(?!금일|수일|월일|일일)[월화수목금토일]"
    r"(?:(?:\s?(?:[,·/~-]|부터))?\s?[월화수목금토일]){1,6}"
    r"(?:\s?요일)?(?=마다|매|에|은|까지|만|으?로(?![가-힣])|[^가-힣]|$)"
    r"|평일|주말)"
)
_EN_DAY_SAID = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:days?)?\b"
_EN_DAYS_SAID = (
    rf"{_EN_DAY_SAID}(?:(?:\s?,\s?(?:and\s)?|\s?&\s?|\s(?:and|to|through)\s)(?:every\s)?"
    rf"{_EN_DAY_SAID}){{0,6}}"
)
_JA_DAYS_SAID = (
    r"(?:[月火水木金土日]曜日?(?:(?:と|、|・|,|から|~)?[月火水木金土日]曜日?){0,6}"
    r"|[月火水木金土日](?:(?:と|、|・|,|から|~)?[月火水木金土日]){1,6}(?:曜日?)?|平日|週末)"
)
# 요일과 "마다", "매일" 사이의 시각
_KO_AT = (
    r"(?:(?:오전|오후|아침|저녁|밤|새벽)\s?)?"
    rf"(?:(?:\d{{1,2}}|{_KO_NATIVE})\s?시(?:\s?반|\s?\d{{1,2}}\s?분)?\s?)?(?:에\s?)?"
)
_KO_BUT = rf"(?P<d>{_KO_DAYS_SAID})에?(?:만|은|을)?\s?(?:빼고|빼놓고|뺀|제외하고|제외한|제외)"
# "이번 주 일요일 빼고"는 한 번만 빼는 말이다
_THIS_WEEK = r"(?<!주)(?<!주\s)(?<!주[는에]\s)(?<!오는\s)"
# 빼고 말한 매일 (#267): "일요일 빼고 매일". "일요일 말고 매일"은 고쳐 말한 것일 수 있어 넣지 않는다
_DAILY_BUT = tuple(
    re.compile(p)
    for p in (
        rf"{_THIS_WEEK}{_KO_BUT}\s?{_KO_AT}(?:매일|날마다)",
        rf"(?:매일|날마다)\s?{_KO_AT}{_KO_BUT}",
        r"\b(?:every ?day|daily)(?: at [\w:.]+(?: [ap]\.?m\.?)?)? (?:except|but|excluding) "
        rf"(?:for |on )?(?P<d>{_EN_DAYS_SAID}|(?:weekday|weekend)s?\b)",
        rf"(?P<d>{_JA_DAYS_SAID})[はを]?(?:以外|除いて|除く|除き)[のは]?毎日",
    )
)
_DAILY = re.compile(r"매일|날마다|\bevery ?day\b|\bdaily\b|毎日")
_BUT = re.compile(r"빼|뺀|제외|\b(?:except|but|excluding)\b|以外|除")
_WEEKLY_RUNS = tuple(
    re.compile(p)
    for p in (
        rf"매\s*주\s*(?P<d>{_KO_DAYS_SAID})",
        # "월수금 저녁 7시마다", "평일 아침마다"
        rf"(?P<d>{_KO_DAYS_SAID})\s?(?:에\s?)?(?:까지\s?)?{_KO_AT}(?:마다|매\s?주|반복)",
        r"(?:매\s*(?P<d>평일)|(?P<e>평일)\s*(?:에\s*)?매일)"
        # "평일만 빼고"는 반대다
        rf"|{_THIS_WEEK}(?P<f>평일)에?만(?=으로|[^가-힣]|$)(?!\s?(?:빼|뺀|제외|말고|아니))"
        r"|(?P<g>平日)(?:だけ|のみ)",
        rf"\b(?:every|(?:weekly|every week)\s+on)\s+(?P<d>{_EN_DAYS_SAID}|weekday|weekend)s?\b",
        rf"\b(?P<d>(?:mon|tues|wednes|thurs|fri|satur|sun)days\b(?:(?:\s?,)?\s(?:and\s)?{_EN_DAY_SAID}){{0,6}}"
        r"|weekdays|weekends)\b",
        rf"毎週の?(?P<d>{_JA_DAYS_SAID})|(?P<e>{_JA_DAYS_SAID})(?:ごと|は?毎週)|(?P<f>平日)は?毎日"
        r"|毎(?P<g>週末)",
    )
)
_DAYS_SAID = re.compile(rf"{_KO_DAYS_SAID}|\b{_EN_DAYS_SAID}|{_JA_DAYS_SAID}")
_ONE_DAY = re.compile(rf"[{''.join(_DAY_NAMES)}]|(?<![a-z])(?:{'|'.join(_EN_DAY_NAMES)})")
_THROUGH = re.compile(r"부터|에서|~|-|から|\b(?:to|through)\b")
# 매주가 아닌 요일. 요일을 보내면 조용히 매주로 바뀐다
_NOT_WEEKLY = re.compile(
    r"격\s?[주일]|매\s?[달월](?!\s?요일)|달마다|한\s?달|(?:첫|둘|셋|넷|다섯)째|마지막\s?주|隔[週日]|毎月|第[一二三四五\d]"
    r"|\b(?:other|first|second|third|fourth|last|\d(?:st|nd|rd|th))\s+"
    r"(?:week|mon|tue|wed|thu|fri|sat|sun)|\bmonth"
)
# "화요일 말고 목요일"의 화요일
_NOT_THESE = re.compile(rf"(?:{_KO_DAYS_SAID})\s*(?:은\s*)?(?:말고|아니고|빼고|제외하고)")


def _one_line(text: str) -> str:
    # 빈칸을 하나로 모아 긴 빈칸에서 정규식이 느려지지 않게 한다
    return " ".join(_plain(text).split())


def _days_in(run: str) -> frozenset[int]:
    if re.search(r"평일|weekday|平日", run):
        return frozenset(range(5))
    if re.search(r"주말|weekend|週末", run):
        return frozenset((5, 6))
    text = re.sub(r"요일|曜日?", "", run)
    days: list[int] = []
    end = 0
    for m in _ONE_DAY.finditer(text):
        names = _EN_DAY_NAMES if m[0] in _EN_DAY_NAMES else _DAY_NAMES[m[0] in _DAY_NAMES[1]]
        number = names.index(m[0])
        if days and _THROUGH.search(text[end : m.start()]):
            days += [(days[-1] + n) % 7 for n in range(1, (number - days[-1]) % 7)]
        days.append(number)
        end = m.end()
    return frozenset(days)


def _daily_but(line: str) -> tuple[str, list[frozenset[int]]]:
    """ "일요일 빼고 매일"을 뺀 나머지 글과, 그 말이 뜻하는 요일들."""
    found = []
    for pattern in _DAILY_BUT:
        found += [frozenset(range(7)) - _days_in(m["d"]) for m in pattern.finditer(line)]
        line = pattern.sub(" ", line)
    return line, found


def weekly_runs(text: str) -> list[frozenset[int]]:
    """글에서 "매주 화요일 목요일"처럼 매주라고 말한 요일들. 월요일이 0이다."""
    rest, found = _daily_but(_one_line(text))
    rest = _NOT_THESE.sub(" ", rest)
    for pattern in _WEEKLY_RUNS:
        for m in pattern.finditer(rest):
            found.append(_days_in(next(g for g in m.groups() if g)))
        rest = pattern.sub(" ", rest)
    return found


def named_days(text: str) -> frozenset[int]:
    """매주라고 하지 않았어도 글에 있는 요일들."""
    rest, found = _daily_but(_one_line(text))
    rest = _NOT_THESE.sub(" ", rest)
    return frozenset().union(*found, *(_days_in(m[0]) for m in _DAYS_SAID.finditer(rest)))


def without_weekly(text: str) -> str:
    """ "매주 화요일 목요일"과 "3일마다"를 뺀 나머지 글. 3일마다의 3일은 날짜가 아니다."""
    rest = _one_line(text)
    for pattern in (*_DAILY_BUT, *_WEEKLY_RUNS, *_COUNTED):
        rest = pattern.sub(" ", rest)
    return rest


def _but_of(repeat: str, message: str) -> frozenset[int]:
    """모델이 "일요일 빼고 매일"을 "매일"이나 "일요일"로 줄였을 때 이번 말에서 찾은 요일들. 다른
    일의 매일일 수 있으면 비운다."""
    rest, found = _daily_but(_one_line(message))
    if len(found) != 1 or _DAILY.search(rest):
        return frozenset()
    left_out = named_days(repeat) and not named_days(repeat) & found[0]
    return found[0] if left_out or _BUT.search(repeat) or every(repeat) == 1 else frozenset()


def weekdays(repeat: str, message: str) -> list[int]:
    """반복을 말한 글자(repeat)의 요일. 월요일이 0이다. 요일을 말하지 않았거나 격주처럼 매주가
    아니면 빈 목록이다.

    모델이 요일 하나를 빠뜨리기도 해서 이번 말에서 이어 말한 요일을 함께 본다.
    """
    if _NOT_WEEKLY.search(_one_line(f"{repeat}\n{message}")) or every(repeat) not in (None, 1, 7):
        return []
    runs = weekly_runs(message)
    days = frozenset().union(*weekly_runs(repeat)) or _but_of(repeat, message)
    if not days and (runs or every(message) == 7 or "반복" in message):
        # "금요일부터 매주"의 금요일은 첫날이다
        start = rf"{_KO_DAYS_SAID}\s*부터(?!\s*[월화수목금토일])"
        days = named_days(re.sub(start, " ", _one_line(repeat)))
    if not days and every(repeat) == 7 and len(runs) == 1:
        days = runs[0]
    if days and days not in runs:
        near = [run for run in runs if run & days]
        days = days | near[0] if len(near) == 1 else days
    return sorted(days)


def weekdays_beside(title: str, titles: Sequence[str], message: str) -> frozenset[int]:
    """여러 일을 시킨 말에서 이 일의 이름 옆에 말한 요일 (#267). 모르면 비어 있다.

    "화요일엔 분리수거, 금요일엔 빨래"처럼 요일을 먼저 말했으면 이름 앞에서, "분리수거는 화요일,
    빨래는 금요일"처럼 이름을 먼저 말했으면 이름 뒤에서 가장 가까운 요일을 본다.
    """
    line = _one_line(message)
    spans = []
    for name in (title, *titles):
        letters = r"\s?".join(re.escape(c) for c in _one_line(name) if not c.isspace())
        m = re.search(letters, line) if letters else None
        spans.append(m.span() if m else None)
    day_said = _DAYS_SAID.search(line)
    if (own := spans[0]) is None or day_said is None:
        return frozenset()
    names = sorted({s for s in spans if s})
    before = line[: names[0][0]]
    if day_said.start() < names[0][0]:
        ends = [0, *(e for _, e in names if e <= own[0])]
        parts = [line[i:j] for i, j in zip(ends, [*ends[1:], own[0]], strict=True)][::-1]
    elif every(before) is not None:
        return frozenset()  # "매주 청소, 금요일에 빨래"의 금요일은 청소의 요일이 아니다
    else:
        starts = [*(i for i, _ in names if i >= own[1]), len(line)]
        parts = [line[i:j] for i, j in zip([own[1], *starts], starts, strict=False)]
    return next((days for part in parts if (days := named_days(part))), frozenset())


# 바꿀 요일에 붙는 말: "수요일 토요일로", "평일만 하게", "수요일 토요일 저녁 9시로"
_NEW_KO = re.compile(
    rf"(?P<every>마다)?에?만?\s?(?P<at>{_KO_AT})(?:(?:하는\s?)?(?:걸|거|것)?\s?으?로만?|하게|하도록)"
    r"(?![가-힣])"
)
_NEW_EN = re.compile(r"\bto (?:be )?(?:only |just )?(?:on )?(?P<every>every )?$")
_NEW_JA = re.compile(
    r"(?:だけ|のみ)?の?(?P<at>(?:朝|夜|夕方|午前|午後)?(?:\d{1,2}時半?)?)[にへ](?!\s?追加)"
)
_WEEKLY_BEFORE = re.compile(r"(?:매\s?주|毎週の?)\s?$")
_ONE_WEEK_BEFORE = re.compile(
    rf"(?:(?:{_KO_WEEK})\s?주|오는|(?:{_JA_WEEK})の?|\b(?:next|this))\s?$"
)
# 물은 말에 요일만 답한 것: "수요일 토요일이요"
_ONLY_DAYS = re.compile(r"(?:매\s?주 )?(?:마다|에)?만?(?:이?요|이야)?[\s.!~]*")
# 요일 일부만 더하거나 빼는 말. 말한 요일만 보내면 server가 나머지 요일을 지운다
_SOME_DAYS = re.compile(
    r"도(?![가-힣])|추가|더\s|더해|덧붙|빼|뺀|제외"
    r"|\b(?:add|also|too|as well|remove|except)\b|も|追加|外"
)
# 앞에서 더하거나 빼거나 하루만 바꾼다고 한 말: "수요일 빼고", "월요일 말고"
_SOME_BEFORE = re.compile(
    r"추가|더\s|늘려|빼|뺀|제외|(?<![가-힣])[월화수목금토일]\s?요일\s?(?:은\s)?(?:말고|아니고|대신)"
)
_CLAUSE_END = re.compile(r"(?<![빼말니])(?<!제외하)고\s|[,.!?。、]")


def _new_runs(line: str, *, answer: bool) -> list[tuple[frozenset[int], bool]]:
    """한 줄에서 바꿀 요일들과, 그것이 바꾼 뒤의 요일 전체라고 볼 수 있는지."""
    rest, _ = _daily_but(line)
    named = frozenset().union(*(_days_in(m[0]) for m in _DAYS_SAID.finditer(rest)))
    spans = [
        (m, frozenset(range(7)) - _days_in(m["d"])) for p in _DAILY_BUT for m in p.finditer(line)
    ]
    covered = [m.span() for m, _ in spans]
    spans += [
        (m, _days_in(m[0]))
        for m in _DAYS_SAID.finditer(line)
        if not any(a <= m.start() < b for a, b in covered)
    ]
    out = []
    for m, days in spans:
        before, after = line[: m.start()], line[m.end() :]
        if _SOME_DAYS.search(_CLAUSE_END.split(after, maxsplit=1)[0]):
            continue
        new = _NEW_KO.match(after) or _NEW_JA.match(after)
        to = _NEW_EN.search(before)
        alone = answer and _ONLY_DAYS.fullmatch(before + after)
        # "수요일이나 토요일로"는 둘 가운데 하나다
        if not (new or to or alone) or _ONE_WEEK_BEFORE.search(before) or "이나" in m[0]:
            continue
        if _SOME_BEFORE.search(_CLAUSE_END.split(before)[-1]) and not _WEEKLY_BEFORE.search(before):
            continue
        weekly = _WEEKLY_BEFORE.search(before) or any(
            x and x.groupdict().get("every") for x in (new, to)
        )
        timed = new and new["at"] or to and clocks(after)
        # "수요일 9시로"는 수요일에 하는 것의 시각만 바꾸라는 말일 수 있다
        clear = len(days) > 1 or not timed and (weekly or not named - days)
        out.append((days, bool(clear)))
    return out


def new_weekdays(message: str, repeat: str, *, alone: bool = True) -> list[int]:
    """매주 하는 일을 바꾸라는 말에서 바꾼 뒤의 요일 전체 (#267). 월요일이 0이다. repeat은 모델이
    반복으로 본 글자이고, alone은 이번 말에 다른 명령이 없는지다.

    지금 요일을 모르므로 "토요일도 추가해줘"나 "화요일 말고 목요일로"처럼 일부만 바꾸는 말일 수
    있으면 빈 목록이다. 요일 하나는 날짜일 수도 있어 모델도 반복으로 보았을 때만 쓴다.
    """
    if _NOT_WEEKLY.search(_one_line(message)) or every(repeat) not in (None, 1, 7):
        return []
    lines = [line for line in map(_one_line, message.splitlines()) if line]
    found: list[tuple[frozenset[int], bool]] = []
    if len(lines) > 1:
        # 무엇을 바꿀지 물은 답이면 마지막 줄이 바꿀 요일이다
        found = _new_runs(lines[-1], answer=True)
        if any(len(days) == 1 for days, _ in found) and _SOME_DAYS.search(" ".join(lines[:-1])):
            return []  # 더하거나 빼려던 요일만 다시 말한 것일 수 있다
    found = found or [run for line in lines for run in _new_runs(line, answer=False)]
    said = named_days(repeat)
    if not alone or len(found) > 1:
        found = [run for run in found if run[0] & said]
    if len(found) != 1:
        return []
    [(days, clear)] = found
    return sorted(days) if clear and (len(days) > 1 or days <= said) else []


def first_of(text: str, days: list[int], today: dt.date) -> dt.date | None:
    """ "다음 주부터 매주 화요일"처럼 언제부터인지 따로 말했으면 그 뒤 첫 요일. 말하지 않았거나
    오늘부터면 None이다. 첫날은 시각까지 보고 server가 정한다."""
    rest = without_weekly(text)
    try:
        if m := next((m for p in _WEEKDAY if (m := p.search(rest))), None):
            start = _weekday(m, today, "add") if m["week"] else None
        elif m := _WEEK_ONLY.search(rest):
            start = _in_week(today, _WEEKS[m["ko"] or m["en"] or m["ja"]], 0)
        else:
            start = day(rest, today, "add")
    except Unclear:
        return None
    if start is None or start <= today:
        return None
    return next(d for n in range(7) if (d := start + dt.timedelta(n)).weekday() in days)


_REPEAT_WORDS = (*_DAILY_BUT, *_WEEKLY_RUNS, *_COUNTED, *(p for _, p in _EVERY_NAMED))


def without_repeat(title: str) -> str:
    """이름에서 "매주 화요일" 같은 반복을 뺀 것. "매일유업"처럼 낱말의 일부면 그대로 둔다."""
    title = " ".join(title.split())
    for pattern in _REPEAT_WORDS:
        title = re.sub(rf"(?<!\S)(?:{pattern.pattern})(?:에)?(?!\S)", " ", title)
    return " ".join(title.split())
