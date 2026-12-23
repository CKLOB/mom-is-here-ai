"""채팅 답의 길이와 섞인 외국어 비율을 운영 모델로 잰다 (#167).

채팅과 같은 경로(app.chat.service.chat)로 답을 만들어 프롬프트와 필터가 실제 채팅과 같다. 지식
검색과 답변 뒤 추출은 하지 않아 질문마다 모델을 한 번만 부른다. app만 가져다 쓰므로 evals가 없는
운영 컨테이너에서도 표준 입력으로 돌고, #167 전 코드에서도 돌아 전후를 비교할 수 있다. LLM 키가
필요하다.

실행: docker compose exec -T ai python - < evals/chat_length.py
      uv run python - --limit 3 < evals/chat_length.py
"""

import argparse
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from statistics import median

from anthropic.types import MessageParam

from app import llm
from app.chat.schemas import ChatDelta, ChatRequest
from app.chat.service import StreamLlm, _split_sentences, chat
from app.config import get_settings
from app.errors import ProblemError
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

# 앱의 필터(app/fragments.py)와 따로 둔 거친 검사. 같은 코드로 재면 그 코드가 놓친 것을 못 본다
_FOREIGN = re.compile(r"[^\W\d_가-힣ㄱ-ㅎㅏ-ㅣ]+")
# 정당한 영어: AI라는 고지, 단위, 흔한 표기
_FINE = {"ai", "kg", "g", "mg", "ml", "l", "cm", "mm", "m", "c", "led", "usb", "tv", "ph"}


@dataclass(frozen=True)
class Answer:
    kind: str
    question: str
    text: str
    # 생성이 실패하면 오류 코드. 집계에서 뺀다
    error: str = ""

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
        req = ChatRequest.model_validate({"message": question, "style": style})
        text = error = ""
        try:
            for event in chat(req, lambda q: [], stream, lambda system, prompt, output: None):
                if isinstance(event, ChatDelta):
                    text += event.text
        except ProblemError as e:
            error = e.code
        out.append(Answer(kind, question, text, error or ("" if text.strip() else "NO_ANSWER")))
    return out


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
    args = parser.parse_args()
    settings = get_settings()

    def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
        return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

    answers = measure(QUESTIONS[: args.limit], stream, args.style, args.max_seconds)
    print(report(answers))
    return 0 if answers and not any(a.error for a in answers) else 1


if __name__ == "__main__":
    sys.exit(main())
