"""통화 답변이 시스템 프롬프트(규칙·태그)를 그대로 읽어 버리는 유출을 거른다.

app.calls.prompts가 만든 한국어 통화 시스템 프롬프트와 함께 쓴다. 안전 문구(119 등)는 모델이
정상적으로 말해도 되는 내용과 겹치는 낱말이 많아 비교 대상에서 뺀다.
"""

import re
from difflib import SequenceMatcher
from functools import lru_cache

# 답변이 대사가 아니라 시스템 프롬프트 섹션 제목이나 태그를 그대로 읽으면 통째로 버린다
_META = re.compile(
    r"\[(?:AI\s*여부|말하는\s*법|역할[^\]]*|답하기|대답하는\s*범위)\]|"
    r"시스템\s*프롬프트|말투\s*참고용|</?[가-힣A-Za-z]+>"
)
# 문장 앞에 붙은 화자 표시. 대사 자체는 살리고 표시만 뗀다
_LABEL = re.compile(r"^\s*(?:너|엄마|아빠|AI)\s*[::]\s*", re.I)

_SECTION = re.compile(r"\[(?:말하는\s*법|역할[^\]]*|답하기)\]\n(.*?)(?=\n\n\[|\Z)", re.S)


def comparison_rules(system: str) -> str:
    """시스템 프롬프트에서 유출 비교용 규칙만 뽑는다: [말하는 법], [역할...], [답하기].

    안전 문구와 자료(<참고자료> 등 태그)는 뺀다 - 109·119 안내 같은 정상적인 안전 문장이
    안전 규칙과 겹친다는 이유로 걸러지면 안 되기 때문이다.
    """
    return "\n".join(m.group(1).strip() for m in _SECTION.finditer(system))


def _norm_leak(text: str) -> str:
    return re.sub(r"[^가-힣a-zA-Z0-9]", "", text)


@lru_cache(maxsize=8)
def _normalized_rules(rules: str) -> tuple[str, ...]:
    """규칙 문장을 미리 정규화해 캐싱한다. rules는 페르소나·말투 조합 몇 가지뿐이라 문장마다
    다시 쪼개고 정규화하지 않아도 된다."""
    return tuple(_norm_leak(line) for line in re.split(r"[\n.]", rules) if len(line.strip()) >= 8)


def clean_or_none(sentence: str, rules: str) -> str | None:
    """말해도 되는 문장이면 화자 표시를 떼고 정리해서, 프롬프트가 샌 문장이면 None을 돌려준다."""
    if _META.search(sentence):
        return None
    sentence = _LABEL.sub("", sentence).strip()
    said = _norm_leak(sentence)
    if len(said) >= 12:
        for normalized_rule in _normalized_rules(rules):  # 규칙 한 문장씩 비교
            matcher = SequenceMatcher(None, said, normalized_rule, autojunk=False)
            copied = sum(b.size for b in matcher.get_matching_blocks() if b.size >= 4)
            if copied / len(said) >= 0.7:
                return None
    return sentence or None
