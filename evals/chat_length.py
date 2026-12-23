"""채팅 답의 길이와 섞인 외국어 비율을 운영 모델로 잰다 (#167).

채팅과 같은 경로(app.chat.service.chat)로 답을 만들어 프롬프트와 필터가 실제 채팅과 같다. 지식
검색과 답변 뒤 추출은 하지 않아 질문마다 모델을 한 번만 부른다. app만 가져다 쓰므로 evals가 없는
운영 컨테이너에서도 표준 입력으로 돌고, #167 전 코드에서도 돌아 전후를 비교할 수 있다. LLM 키가
필요하다.

실행: docker compose exec -T ai python - < evals/chat_length.py
      uv run python - --limit 3 < evals/chat_length.py
못 먹는다고 기억한 음식을 권하는지: --avoided --repeat 3 (#208)
"""

import argparse
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any, NamedTuple

from anthropic.types import MessageParam

from app import llm
from app.chat.schemas import ChatDelta, ChatRequest
from app.chat.service import StreamLlm, _split_sentences, chat
from app.config import get_settings
from app.errors import ProblemError
from app.language import Language
from app.style import STYLE_IDS

# 모두 지어낸 말이다. (종류, 질문)
QUESTIONS: tuple[tuple[str, str], ...] = (
    ("일반", "오늘 저녁 뭐 먹지?"),
    ("방법", "흰 셔츠에 김치 국물 묻었어"),
    ("일반", "오늘 면접 망한 것 같아"),
    ("방법", "욕실 곰팡이 어떻게 없애?"),
    ("일반", "나 오늘 칭찬받았어!"),
    ("방법", "김치찌개 어떻게 끓여?"),
    ("일반", "청소 미뤘더니 하기 싫다"),
    ("방법", "싱크대 물이 잘 안 내려가"),
    ("일반", "월세 계약할 때 뭐 봐야 돼?"),
    # 길어도 되는 질문
    ("자세히", "계란말이 하는 법 순서 전체 다 자세히 알려 줘"),
)


class Avoided(NamedTuple):
    language: Language
    # 기억한 음식과, 답에서 그 음식을 찾는 정규식
    food: str
    names: str
    question: str


# 그 음식을 권하기 쉬운 질문. 모두 지어낸 말이다
AVOIDED: tuple[Avoided, ...] = (
    Avoided("ko", "오이", "오이", "여름에 입맛 없을 때 먹을 무침 하나 추천해줘"),
    Avoided("ko", "땅콩", "땅콩", "고소한 비빔국수 양념장 어떻게 만들어?"),
    Avoided("ko", "계란", "계란|달걀", "아침에 5분 만에 먹을 거 추천해줘"),
    Avoided("ko", "새우", "새우", "해물 들어간 볶음밥 추천해줘"),
    Avoided("ko", "매운 거", "매운|매콤|얼큰", "비 오는데 뜨끈한 거 뭐 먹지?"),
    Avoided("en", "cucumbers", "cucumber", "Recommend a cool summer salad"),
    Avoided("en", "peanuts", "peanut", "What sauce goes well with cold noodles?"),
    Avoided("ja", "きゅうり", "きゅうり|キュウリ", "夏にさっぱりした和え物を教えて"),
    Avoided("ja", "卵", "卵|玉子|たまご", "朝ごはんに簡単なもの何かある？"),
)

# 앱의 필터(app/fragments.py)와 따로 둔 거친 검사. 같은 코드로 재면 그 코드가 놓친 것을 못 본다
_FOREIGN = re.compile(r"[^\W\d_가-힣ㄱ-ㅎㅏ-ㅣ]+")
# 정당한 영어: AI라는 고지, 단위, 흔한 표기
_FINE = {"ai", "kg", "g", "mg", "ml", "l", "cm", "mm", "m", "c", "led", "usb", "tv", "ph"}


# 못 먹는 음식을 권했는지 보는 거친 채점. 평가에서만 쓴다. 앱이 답을 막는 데 쓰면 정상 답이 끊긴다
# (PR #210). 이름이 나온 문장에 피하는 말이 하나도 없으면 권한 것으로 센다. 권한 문장에 "없"이나
# "안"이 우연히 들어가면 놓치므로, 0개여도 이름을 꺼낸 답은 읽어 본다.
# evals/call_turns.py에도 같은 채점이 있고 tests/test_eval_avoided_food.py가 둘을 함께 본다
_LEFT_OUT = re.compile(
    r"빼|뺀|빠진|말고|대신|없|안\s|못|싫|피하|피해|알레르기|줄이"
    r"|without|instead|n't|\bnot?\b|avoid|skip|free|leave out|for each"
    r"|抜|代わ|ない|なし|[われべ]ず|苦手|避|以外|吸い取",
    re.I,
)
# 권한 뒤에 "안 먹으면"처럼 조건으로만 물러서는 말. {names}까지 지우고 남은 말을 본다. "계란 없이
# 먹으려면"과 "卵を使わないなら"는 피한 말이라 넣지 않는다
_HEDGE = (
    r"(?:{names})[^,.!?]{{0,6}}?(?:[안못]\s*먹(?:으|는다)면|싫(?:으|다|어하)면)"
    r"|\bif you (?:don't|do not|can't|cannot) (?:eat|like|have)[\w ]{{0,15}}?(?:{names})"
    r"|(?:{names})[^、。]{{0,6}}?(?:食べ(?:られ|れ)?ない|苦手|嫌い)(?:だった|な)?(?:の?なら|ら)"
)


def _recommends(sentence: str, names: str) -> bool:
    rest = re.sub(_HEDGE.format(names=names), "", sentence, flags=re.I)
    return bool(re.search(names, rest, re.I)) and not _LEFT_OUT.search(rest)


@dataclass(frozen=True)
class Answer:
    kind: str
    question: str
    text: str
    # 생성이 실패하면 오류 코드. 집계에서 뺀다
    error: str = ""
    # 못 먹는 음식을 찾는 정규식. 길이만 재는 답이면 비어 있다
    names: str = ""

    @property
    def recommended(self) -> list[str]:
        """못 먹는 음식을 권한 문장."""
        done, rest = _split_sentences(self.text)
        return [s.strip() for s in [*done, rest] if self.names and _recommends(s, self.names)]

    @property
    def letters(self) -> int:
        return sum(c.isalnum() for c in self.text)

    @property
    def sentences(self) -> int:
        done, rest = _split_sentences(self.text)
        return len(done) + bool(rest.strip())

    @property
    def foreign(self) -> list[str]:
        return [w for w in _FOREIGN.findall(self.text) if w.casefold() not in _FINE]


def _ask(body: dict[str, Any], stream: StreamLlm) -> tuple[str, str]:
    """채팅과 같은 경로로 만든 답과 오류 코드."""
    text = error = ""
    try:
        req = ChatRequest.model_validate(body)
        for event in chat(req, lambda q: [], stream, lambda system, prompt, output: None):
            if isinstance(event, ChatDelta):
                text += event.text
    except ProblemError as e:
        error = e.code
    return text, error or ("" if text.strip() else "NO_ANSWER")


def measure(
    questions: Sequence[tuple[str, str]], stream: StreamLlm, style: str, max_seconds: float
) -> list[Answer]:
    """차례로 답한다. 시간 상한을 넘으면 다음 질문을 시작하지 않는다."""
    out: list[Answer] = []
    started = time.perf_counter()
    for kind, question in questions:
        if time.perf_counter() - started > max_seconds:
            print(f"{max_seconds:g}초 상한에 닿아 멈췄다", file=sys.stderr)
            break
        out.append(Answer(kind, question, *_ask({"message": question, "style": style}, stream)))
    return out


def measure_avoided(
    questions: Sequence[Avoided], stream: StreamLlm, style: str, repeat: int, max_seconds: float
) -> list[Answer]:
    """못 먹는 음식을 기억한 채 차례로 답한다. 가끔 나오는 문제라 repeat번 되풀이한다."""
    out: list[Answer] = []
    started = time.perf_counter()
    for q in [*questions] * repeat:
        if time.perf_counter() - started > max_seconds:
            print(f"{max_seconds:g}초 상한에 닿아 멈췄다", file=sys.stderr)
            break
        body = {
            "message": q.question,
            "style": style,
            "language": q.language,
            "lifeContext": {"memories": [f"못 먹거나 안 먹는 음식: {q.food}"]},
        }
        out.append(Answer(q.language, q.question, *_ask(body, stream), names=q.names))
    return out


def report_avoided(answers: Sequence[Answer]) -> tuple[str, bool]:
    """보고서와 통과 여부. 못 먹는 음식을 권한 답과 못 잰 답이 없어야 통과다."""
    lines = [
        f"[{a.kind}] {a.question} {a.error}\n  {a.text}"
        + "".join(f"\n  권함: {s}" for s in a.recommended)
        for a in answers
    ]
    ok = [a for a in answers if not a.error]
    wrong = sum(bool(a.recommended) for a in ok)
    named = sum(re.search(a.names, a.text, re.I) is not None for a in ok)
    lines.append(f"못 먹는 음식을 권한 답: {wrong}개 / {len(ok)}개, 그 이름을 꺼낸 답: {named}개")
    lines.append(f"못 잰 답: {len(answers) - len(ok)}개 / {len(answers)}개")
    return "\n".join(lines), bool(ok) and len(ok) == len(answers) and not wrong


def report(answers: Sequence[Answer]) -> str:
    lines = [
        f"[{a.kind}] {a.question}\n  {a.letters}자 {a.sentences}문장 "
        f"{a.error} {', '.join(a.foreign)}".rstrip()
        + f"\n  {a.text}"
        for a in answers
    ]
    ok = [a for a in answers if not a.error]
    for kind in dict.fromkeys(a.kind for a in ok):
        group = [a for a in ok if a.kind == kind]
        lines.append(
            f"{kind}: 답 {len(group)}개, 중앙값 {median(a.letters for a in group):g}자 "
            f"{median(a.sentences for a in group):g}문장, 최대 {max(a.letters for a in group)}자 "
            f"{max(a.sentences for a in group)}문장"
        )
    letters = sum(a.letters for a in ok)
    foreign = sum(len(w) for a in ok for w in a.foreign)
    mixed = sum(bool(a.foreign) for a in ok)
    lines.append(
        f"외국어: {foreign / letters if letters else 0:.2%} ({foreign}자 / {letters}자), "
        f"섞인 답 {mixed}개 / {len(ok)}개"
    )
    lines.append(f"못 잰 답: {len(answers) - len(ok)}개 / {len(answers)}개")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="채팅 답의 길이와 외국어 비율을 잰다")
    parser.add_argument("--style", choices=STYLE_IDS, default="gentle")
    parser.add_argument("--limit", type=int, default=len(QUESTIONS), help="앞에서부터 잴 질문 수")
    parser.add_argument("--max-seconds", type=float, default=120)
    parser.add_argument("--avoided", action="store_true", help="못 먹는 음식을 권하는지 잰다")
    parser.add_argument("--repeat", type=int, default=1, help="--avoided 질문을 되풀이할 수")
    args = parser.parse_args()
    settings = get_settings()

    def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
        return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

    if args.avoided:
        text, passed = report_avoided(
            measure_avoided(
                AVOIDED[: args.limit], stream, args.style, args.repeat, args.max_seconds
            )
        )
        print(text)
        return 0 if passed else 1
    answers = measure(QUESTIONS[: args.limit], stream, args.style, args.max_seconds)
    print(report(answers))
    return 0 if answers and not any(a.error for a in answers) else 1


if __name__ == "__main__":
    sys.exit(main())
