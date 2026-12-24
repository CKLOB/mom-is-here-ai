"""본문, 재료, 금액이 사용자가 한 말 그대로인지 본다 (#237).

노하우, 레시피, 소식, 부모님께 보내는 글은 다른 사람이 읽는다. 모델이 옮겨 적은 글을 사용자의
말과 낱말마다 차례로 견주어, 하지 않은 말이 하나라도 있으면 쓰지 않는다. 군더더기를 빼고 말끝을
다듬는 것만 받는다. 정규식 대신 앞에서부터 한 번 훑으므로 긴 말에서도 느려지지 않는다.

ponytail: 말한 차례를 바꾸거나 "풀고"를 "푼다"로 고친 글은 맞아도 버리고 다시 묻는다. 자주 버리면
_VERB_ENDS를 넓힌다.
"""

import re
import unicodedata
from typing import NamedTuple

from app.prompt import clean_user_text

# server가 받는 글보다 길다. 길이 제한은 server가 화면과 똑같이 본다
_MAX_BODY = 4000
_WORD = re.compile(r"\d+(?:[.,:/~\-]\d+)+\w*|\w+(?:'\w+)*|[.!?。！？\n]")
_STOPS = frozenset(".!?。！？\n")


def _set(words: str) -> frozenset[str]:
    return frozenset(words.split())


_FILLERS = _set(
    "음 으음 흠 어 어어 아 그 저 뭐 뭐지 뭐랄까 막 좀 이제 인제 그냥 그니까 그러니까 있잖아 있지"
    " 응 네 um uh uhm like so well えっと えーと あの その まあ なんか"
)
_PARTICLES = _set("을 를 이 가 은 는 에 의 도 로 으로 과 와 랑 이랑 요 を が は に の も")
# 빼면 뜻이 뒤집히는 말
_NOT = re.compile(
    r"(?:안|못|마|마라|마요|마세요|말고|말자|말[아라래]\w*|빼고|제외\w*|금지\w*|절대|절대로|아니\w*"
    r"|안(?!에|으로|쪽|방|녕|경|전|주|내|심|감|부)\w+|not?|never|without|cannot|\w+n't)$|.*(?:지마|지말|않|없|못|ない|なく|ません|ずに|禁止|だめ|ダメ)"
)
# 동사로 끝나는 말. 이때만 말끝이 달라도 같은 말로 본다. "소금은"과 "소다는"은 다른 말이다
_VERB_ENDS = frozenset(
    "어아여해서면지게야줘돼고니까네래자라요죠다져려켜쳐워둬봐와써꺼내세든냐음함됨기"
    "てでるすうくむぶぬつただい"
)
# 준 말. "돼"를 "된다"로 적는다
_SHORT_STEMS = frozenset("해돼둬써꺼줘봐")
# 이것만으로는 무엇을 쓸지 말한 것이 아니다
_POINTING = _set(
    "방금 아까 지금 위에 내가 네가 말한 얘기한 이야기한 적은 쓴 이 그 저 거 것 걸 이거 그거 저거"
    " 이것 그것 이걸 그걸 내용 말 얘기 글 노하우 레시피 팁 소식 질문 답 답장"
    " this that it what i you just said the tip recipe これ それ あれ さっきの さっき言ったこと"
)
_STARTS = 20


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


class _Word(NamedTuple):
    text: str
    start: int
    end: int
    sentence: int


def _words(text: str) -> list[_Word]:
    out: list[_Word] = []
    at = sentence = 0
    for word in _WORD.findall(_plain(text)):
        if word in _STOPS:
            sentence += 1
            continue
        out.append(_Word(word, at, at + len(word), sentence))
        at += len(word)
    return out


def _is_not(word: str) -> bool:
    return _NOT.match(word) is not None


def _initial(letter: str) -> int:
    """첫소리의 번호. 한글이 아니면 -1이다."""
    return (ord(letter) - 0xAC00) // 588 if "가" <= letter <= "힣" else -1


def _same_verb(word: str, said: str) -> bool:
    """말끝만 다른 같은 말인지. "빠져"와 "빠진다"."""
    if re.search(r"\d", word + said) or _is_not(word) != _is_not(said):
        return False
    if word[-1] not in _VERB_ENDS or said[-1] not in _VERB_ENDS:
        return False
    same = next(
        (n for n, (a, b) in enumerate(zip(word, said, strict=False)) if a != b),
        min(len(word), len(said)),
    )
    if same == 0:
        return said in _SHORT_STEMS and len(word) <= 3 and _initial(word[0]) == _initial(said)
    if _initial(word[0]) < 0 and same < 2:
        return False
    return len(word) - same <= 3 and len(said) - same <= 4


class _Spoken:
    """사용자가 한 말. 낱말을 이어 붙여 띄어쓰기가 달라도 찾는다."""

    def __init__(self, text: str) -> None:
        self.words = _words(text)
        self.joined = "".join(w.text for w in self.words)
        # 글자 자리마다 그 글자가 든 낱말의 번호
        self.owner = [n for n, w in enumerate(self.words) for _ in w.text]

    def _match(self, word: str, at: int) -> int | None:
        """at에서 word가 시작하면 그 끝."""
        if at >= len(self.joined):
            return None
        first = self.words[self.owner[at]]
        if self.joined.startswith(word, at):
            end = at + len(word)
            return end if self.words[self.owner[end - 1]].sentence == first.sentence else None
        if at != first.start:
            return None
        rest = word.removeprefix(first.text)
        if rest != word and rest in _PARTICLES or _same_verb(word, first.text):
            return first.end
        return None

    def _denied(self, n: int, sentence: int, count: int) -> bool:
        """n번째부터 count개 안에 같은 문장의 뒤집는 말이 있는지."""
        return any(w.sentence == sentence and _is_not(w.text) for w in self.words[n : n + count])

    def _begins(self, n: int) -> bool:
        """n번째 낱말에서 시작해도 바로 앞의 "안"을 빠뜨리지 않는지."""
        return n == 0 or not self._denied(n - 1, self.words[n].sentence, 1)

    def _left(self, at: int) -> int | None:
        """at까지 옮긴 뒤 다음에 볼 낱말의 번호. 낱말 가운데에서 끝났으면 조사만 남아야 한다."""
        if at == 0:
            return 0
        last = self.words[self.owner[at - 1]]
        n = self.owner[at - 1] + 1
        rest = self.joined[at : last.end]
        # "김장했다고 올려줘"의 "고"는 옮기는 말이다
        quoted = rest == "고" and self.joined[at - 1] in "다라자냐"
        return n if not rest or rest in _PARTICLES or quoted else None

    def _next(self, word: str, at: int) -> int | None:
        """at 뒤에서 처음 나오는 word의 끝. 같은 문장에서는 군더더기만, 문장은 통째로 건너뛴다."""
        if (end := self._match(word, at)) is not None:
            return end
        if (n := self._left(at)) is None:
            return None
        here = self.words[self.owner[at - 1]].sentence
        whole = not self._denied(n, here, 2)
        fluent = True
        for k in range(n, len(self.words)):
            w = self.words[k]
            if w.sentence == here:
                if fluent and (end := self._match(word, w.start)) is not None:
                    return end
                fluent = fluent and w.text in _FILLERS
            elif not whole:
                return None
            elif self._begins(k) and (end := self._match(word, w.start)) is not None:
                return end
        return None

    def says(self, body: list[_Word]) -> bool:
        first, *rest = (w.text for w in body)
        begins = [n for n, w in enumerate(self.words) if self._match(first, w.start) is not None]
        for n in reversed(begins[-_STARTS:]):
            at = self._match(first, self.words[n].start) if self._begins(n) else None
            for word in rest:
                if at is None:
                    break
                at = self._next(word, at)
            if at is None or (left := self._left(at)) is None:
                continue
            if not self._denied(left, self.words[self.owner[at - 1]].sentence, 2):
                return True
        return False


def own_text(text: str, spoken: str) -> str | None:
    """사용자가 한 말로만 된 글. 하지 않은 말이 있거나, 뜻이 있는 말을 뺐거나, "이거"뿐이면
    None이다."""
    body = _words(text)
    if not body or all(w.text in _POINTING for w in body) or not _Spoken(spoken).says(body):
        return None
    return clean_user_text(text, max_length=_MAX_BODY, multiline=True) or None


# 이름에 붙여도 뜻을 더하지 않는 말
_GENERIC = _set("법 방법 하는 만드는 만들기 레시피 how to tip recipe 作り方 方法")


def own_title(title: str, spoken: str) -> str | None:
    """사용자가 말한 낱말로만 지은 제목. 다른 사람이 보므로 낱말마다 본다."""
    said = _Spoken(spoken)
    for word in _words(title):
        if word.text not in _GENERIC and not any(
            said._match(word.text, w.start) is not None for w in said.words
        ):
            return None
    return clean_user_text(title, max_length=100) or None


def _flat(text: str) -> str:
    return "".join(w.text for w in _words(text))


def own_item(name: str, quantity: str, spoken: str) -> tuple[str, str | None] | None:
    """말한 재료와 바로 옆에 말한 분량. 이름을 말하지 않았으면 None이다."""
    said, what, much = _flat(spoken), _flat(name), _flat(quantity)
    if not what or what not in said:
        return None
    a, b = re.escape(what), re.escape(much)
    near = much and re.search(rf"{a}.{{0,4}}{b}|{b}.{{0,2}}{a}", said)
    return (
        clean_user_text(name, max_length=100),
        clean_user_text(quantity, max_length=50) if near else None,
    )


_KO_DIGITS = {c: n for n, c in enumerate("일이삼사오육칠팔구", 1)}
_KO_UNITS = {"십": 10, "백": 100, "천": 1000}
_NUMBER = r"[\d.일이삼사오육칠팔구십백천만억]+"


def _count(text: str) -> float | None:
    """ "50만5천", "오십만"처럼 숫자와 한글이 섞인 수."""
    total = section = 0.0
    digit: float | None = None
    for part in re.findall(r"\d+(?:\.\d+)?|[^\d.]", text):
        if part in _KO_UNITS:
            section += (1 if digit is None else digit) * _KO_UNITS[part]
            digit = None
        elif part in "만억":
            total += (section + (digit or 0) or 1) * (10_000 if part == "만" else 100_000_000)
            section, digit = 0.0, None
        elif digit is not None:
            return None  # "삼오"
        else:
            digit = float(_KO_DIGITS.get(part) or part)
    return total + section + (digit or 0)


def _short(text: str) -> str:
    """금액이나 날을 말한 칸. 이보다 길면 다른 말이 섞인 것이다."""
    return _plain(text)[:50].replace(",", "")


def won(text: str) -> int | None:
    """말한 금액(원). 하나로 정할 수 없으면 None이다."""
    flat = "".join(_short(text).split())
    found = re.findall(rf"({_NUMBER})(?:원|won|krw|ウォン)", flat) or re.findall(
        rf"(?<!\d)({_NUMBER})$", flat
    )
    amount = _count(found[0]) if len(found) == 1 else None
    return int(amount) if amount and amount == int(amount) else None


def month_day(text: str) -> int | None:
    """매달 며칠인지. 말일은 31이고 server가 그달의 마지막 날로 센다."""
    text = _short(text)
    if re.search(r"말일|마지막\s?날|\blast day\b|月末|末日", text):
        return 31
    found = re.findall(r"(?<!\d)(\d{1,2}|[일이삼사오육칠팔구십]{1,3})\s?[일日]", text)
    found += re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\b", text)
    on = _count(found[0]) if len(found) == 1 else None
    return int(on) if on and 1 <= on <= 31 else None
