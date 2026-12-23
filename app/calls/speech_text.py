"""통화 TTS 직전 숫자를 자연스러운 한국어로 읽는다 (#152 후속).

LLM 답변은 "2분", "500ml"처럼 숫자를 그대로 쓴다. TTS가 자리값으로 읽으면("2"→"둘") 사람이
읽는 소리와 달라진다. 단위마다 고유어(하나·둘·셋)로 읽을지 한자어(일·이·삼)로 읽을지가 다르고,
"분"처럼 사람(두 분)과 시간(이 분)에 양쪽 다 쓰는 단위는 글 앞뒤를 보고 가른다. 애매하면 바꾸지
않는다 - 틀리게 바꾸는 것보다 숫자 그대로 읽는 쪽이 덜 어색하다.

history·self.said에는 원문을 남긴다. 이 변환은 말하기 바로 직전(_speak_safely)에만 쓴다.
"""

import re

# 한자어(사이노) 한 자리 읽기. 전화번호식 읽기(_phone_digits)는 0을 "공"으로 읽어 따로 둔다
_SINO_DIGIT = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_PHONE_DIGIT = ["공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
# 소수점 뒤는 자리값이 아니라 한 자리씩 읽는다("3.14" → "삼 점 일사"). 0은 "영"이다
_DECIMAL_DIGIT = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_SINO_PLACE = ["", "십", "백", "천"]

# 고유어(순우리말) 10의 자리
_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
# 뒤에 단위가 바로 붙는 줄어든 모양(하나 아닌 "한 개")
_NATIVE_ONES_BOUND = {0: "", 1: "한", 2: "두", 3: "세", 4: "네"}
_NATIVE_ONES = ["", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉"]

# 긴급 번호(#130, #152): 자리값이 아니라 한 자리씩 읽는다. 109는 "백구"가 아니라 "일공구"다.
# 119,000원·112.5도·02-112-1234처럼 더 긴 수의 일부면 건드리지 않는다
_EMERGENCY = re.compile(r"(?<!\d)(?<!\d[.,-])(119|112|109)(?!\d|[.,-]\d)")

# 한자어로 읽는 단위. 숫자 하나당 쓰므로 겹치는 말(분)은 뺀다
_SINO_COUNTER = (
    # "킬로"·"센티"만 쓰면 킬로그램·센티미터로 읽으므로, 뒤에 단위가 붙은 말을 먼저 잡는다
    r"킬로미터|킬로칼로리|킬로그람|킬로리터|킬로와트|킬로바이트|킬로비트|킬로헤르츠|킬로볼트"
    r"|킬로파스칼|센티리터|센티그램"
    r"|층|원|%|퍼센트|프로|밀리리터|밀리|리터|L|㎖|ml|킬로그램|그램|킬로|그람|kg|g|미터|센티미터"
    r"|센티|cm|mg|km|mm|m|초|년|월|일|도|℃|퍼센트포인트|인분"
)
# 고유어로 읽는 단위(99까지). "분"은 사람·시간 양쪽이라 따로 다룬다
_NATIVE_COUNTER = r"개|명|번(?!째)|살|시(?!간|각)|그릇|마리|켤레|채|사람|송이|권|장|병|대|달|주"

_COUNTER = re.compile(rf"({_SINO_COUNTER}|{_NATIVE_COUNTER})")

# 소수·범위·이어 쓴 번호는 일부만 바꾸지 않게 숫자 덩어리를 통째로 잡는다
_NUMBER_WITH_COUNTER = re.compile(
    r"(?<![\d.,~∼\-–—/:])(\d+(?:[\s.,~∼\-–—/:]+\d+)*)"
    rf"\s*({_SINO_COUNTER}|{_NATIVE_COUNTER}|분)"
    # 로마자 단위 뒤에 글자·숫자·"/"가 이어지면 모르는 단위다(mAh, mg/kg, m², 3LED)
    r"(?!(?<=[A-Za-z])(?:[A-Za-z\d²³]|\s*/))"
)
# 그대로 읽을 수 있는 수. 돈 액수 등은 천 단위 쉼표로 쓸 수 있다(5,000원). 010 같은 번호는 뺀다
_PLAIN_NUMBER = re.compile(r"0?\d|[1-9]\d*|[1-9]\d{0,2}(?:,\d{3})+")
# 소수("1.5", "0.5"). 범위·여러 토막으로 이어 쓴 수와 구분하려고 점이 하나뿐인 모양만 받는다
_DECIMAL = re.compile(r"\d+\.\d+")
# 범위("2~3분"): 이어지는 한 자리 숫자 둘은 붙여 읽는다("이삼")
_RANGE = re.compile(r"([1-9])\s*[~∼-]\s*([1-9])")
_MONTH = {6: "유월", 10: "시월"}

# 숫자 "분"은 사람을 세는 글이 아니면 시간으로 본다(애매하지 않은 기본값). 사람 신호가 바로 앞뒤에
# 있으면 바꾸지 않는다. 앞·뒤를 각각 그 경계에 붙여서만 봐야 한다 - 하나로 합쳐 두 글자 다
# search()로 보면 "이따가"의 "이", "계란"의 "계"처럼 먼 글자에도 잘못 걸린다
_MINUTE_PERSON_BEFORE = re.compile(
    r"(?:부모님|손님|환자|고객|어르신|선생님|사장님|식구|가족|분들)\s*$"
)
_MINUTE_PERSON_AFTER = re.compile(r"^\s*(?:이|가|께서|께|오|계|있)")
# 고유어로 이미 쓴 "분"("두 분")이 사람인지 시간인지는 더 또렷한 신호가 있을 때만 시간으로 본다
_MINUTE_TIME_VERB = re.compile(
    r"끓이|끓여|끓인|삶|데우|굽|재우|식히|두세요|두면|지나면|지나고|후에|뒤에|안에|동안|걸려|걸리"
    r"|남았|기다리"
)
_NATIVE_ONES_WORD_TO_SINO = {v: _SINO_DIGIT[k] for k, v in _NATIVE_ONES_BOUND.items() if k}
_NATIVE_MINUTE_WORD = re.compile(
    rf"({'|'.join(_NATIVE_ONES_WORD_TO_SINO)}|{'|'.join(w for w in _NATIVE_TENS if w)})\s*분"
)


def _sino(n: int) -> str:
    """0~99,999,999를 한자어로 읽는다. "일만"은 "만"으로 줄인다."""
    high, low = divmod(n, 10_000)
    if not high:
        return _sino_small(low)
    man = ("" if high == 1 else _sino_small(high)) + "만"
    return f"{man} {_sino_small(low)}" if low else man


def _sino_small(n: int) -> str:
    """0~9999를 한자어로 읽는다. "일십"은 "십"으로 줄이지만 "일 분"의 "일"은 남긴다."""
    if n == 0:
        return "영"
    digits = str(n)
    out = ""
    for i, ch in enumerate(digits):
        d = int(ch)
        place = len(digits) - i - 1
        if d == 0:
            continue
        out += ("" if d == 1 and place > 0 else _SINO_DIGIT[d]) + _SINO_PLACE[place]
    return out


def _native_small(n: int) -> str | None:
    """1~99 고유어. 그 밖은 셀 수 없으니 None."""
    if not 1 <= n <= 99:
        return None
    tens, ones = divmod(n, 10)
    if tens == 2 and ones == 0:
        return "스무"
    return _NATIVE_TENS[tens] + (_NATIVE_ONES_BOUND[ones] if ones <= 4 else _NATIVE_ONES[ones])


def _phone_digits(digits: str) -> str:
    return "".join(_PHONE_DIGIT[int(c)] for c in digits)


_UNIT_SPOKEN = {
    "%": "퍼센트",
    "L": "리터",
    "㎖": "밀리리터",
    "ml": "밀리리터",
    "킬로": "킬로그램",
    "그람": "그램",
    "kg": "킬로그램",
    "g": "그램",
    "cm": "센티미터",
    "센티": "센티미터",
    "mg": "밀리그램",
    "km": "킬로미터",
    "mm": "밀리미터",
    "m": "미터",
    "℃": "도",
}


def _spoken_counter(counter: str) -> str:
    return _UNIT_SPOKEN.get(counter, counter)


def _is_sino_counter(counter: str) -> bool:
    return re.fullmatch(_SINO_COUNTER, counter) is not None


def _read_number(n: int, counter: str) -> str:
    # 숫자로 쓴 분은 사람을 세는 글이 아니면 시간이 기본값이다
    if counter == "분" or _is_sino_counter(counter):
        return _sino(n)
    return _native_small(n) or _sino(n)


def _read_decimal(number: str) -> str:
    """소수는 자리값이 아니라 소수점 뒤를 한 자리씩 읽는다("1.5" → "일 점 오")."""
    whole, frac = number.split(".")
    return f"{_sino(int(whole))} 점 {''.join(_DECIMAL_DIGIT[int(d)] for d in frac)}"


def _replace_numbered(m: re.Match[str]) -> str:
    number, counter = m.groups()
    if pair := _RANGE.fullmatch(number):
        a, b = int(pair[1]), int(pair[2])
        if b != a + 1 or not (counter == "분" or _is_sino_counter(counter)):
            return m.group()
        return f"{_SINO_DIGIT[a]}{_SINO_DIGIT[b]} {_spoken_counter(counter)}"
    if _DECIMAL.fullmatch(number) and _is_sino_counter(counter) and len(number) <= 10:
        return f"{_read_decimal(number)} {_spoken_counter(counter)}"
    digits = number.replace(",", "")
    if not _PLAIN_NUMBER.fullmatch(number) or len(digits) > 8:
        return m.group()  # 소수·번호·1억 이상은 원문 그대로 둔다
    if counter == "분":
        before, after = m.string[: m.start()], m.string[m.end() :]
        if _MINUTE_PERSON_BEFORE.search(before) or _MINUTE_PERSON_AFTER.match(after):
            return m.group()  # "2분이 오셨어요"처럼 사람을 세는 말일 수 있다 - 바꾸지 않는다
    n = int(digits)
    if counter == "월" and n in _MONTH:
        return _MONTH[n]
    return f"{_read_number(n, counter)} {_spoken_counter(counter)}"


def _replace_native_minute(m: re.Match[str]) -> str:
    word = m.group(1)
    before = m.string[: m.start()]
    after = m.string[m.end() :]
    if _MINUTE_PERSON_BEFORE.search(before) or _MINUTE_PERSON_AFTER.match(after):
        return m.group()  # "부모님 두 분"
    if not _MINUTE_TIME_VERB.search(before + after):
        return m.group()  # 또렷한 시간 신호가 없으면 애매하니 바꾸지 않는다
    sino = _NATIVE_ONES_WORD_TO_SINO.get(word) or _SINO_DIGIT[_NATIVE_TENS.index(word)] + "십"
    return f"{sino} 분"


def to_speech(text: str) -> str:
    """말하기 직전에만 쓴다. history·self.said는 원문을 그대로 둔다."""
    text = _EMERGENCY.sub(lambda m: _phone_digits(m.group()), text)
    text = _NUMBER_WITH_COUNTER.sub(_replace_numbered, text)
    return _NATIVE_MINUTE_WORD.sub(_replace_native_minute, text)
