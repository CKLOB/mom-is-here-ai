"""답변 규칙 채점: 출처, 필수 사실, 금지 표현, AI 명시 (04 §02, 07 §03).

실행: uv run python -m evals.answers <answers.jsonl>
한 줄에 {"id", "answer", "sources": [{"id", "category"}]} 하나.
LLM 채점은 하지 않는다.
"""

import argparse
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from evals.cases import Case, load_cases

# ponytail: 키워드 판정. 문맥 없는 언급("AI 기술")도 통과하므로 필요하면 LLM 채점으로 넘긴다
AI_DISCLOSURE = re.compile(r"AI|인공지능", re.IGNORECASE)


class Source(BaseModel):
    id: str
    category: str


class Answer(BaseModel):
    id: str
    answer: str
    sources: list[Source]


@dataclass(frozen=True)
class AnswerReport:
    total: int
    passed: int
    # 실패한 질문 id → 실패한 검사 이름
    failures: dict[str, list[str]]


def score_answer(case: Case, answer: Answer) -> list[str]:
    failed = []
    if not any(s.category == case.category for s in answer.sources):
        failed.append("source")
    failed += [f"must_include:{p}" for p in case.must_include if not re.search(p, answer.answer)]
    failed += [f"must_not:{p}" for p in case.must_not if re.search(p, answer.answer)]
    if case.requires_ai_disclosure and not AI_DISCLOSURE.search(answer.answer):
        failed.append("ai_disclosure")
    return failed


def score_answers(cases: Sequence[Case], answers: Sequence[Answer]) -> AnswerReport:
    by_id = {a.id: a for a in answers}
    unknown = by_id.keys() - {c.id for c in cases}
    if unknown:
        raise ValueError(f"평가셋에 없는 id: {', '.join(sorted(unknown))}")
    failures = {}
    for case in cases:
        answer = by_id.get(case.id)
        failed = score_answer(case, answer) if answer else ["missing"]
        if failed:
            failures[case.id] = failed
    return AnswerReport(total=len(cases), passed=len(cases) - len(failures), failures=failures)


def load_answers(path: Path) -> list[Answer]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Answer.model_validate_json(line) for line in lines if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="평가셋 기준으로 답변 JSONL을 규칙 채점한다")
    parser.add_argument("answers", type=Path)
    args = parser.parse_args()

    report = score_answers(load_cases(), load_answers(args.answers))
    for case_id, failed in report.failures.items():
        print(f"FAIL {case_id}: {', '.join(failed)}")
    checks = Counter(f.split(":", 1)[0] for failed in report.failures.values() for f in failed)
    print(f"통과 {report.passed}/{report.total} ({report.passed / report.total:.1%})")
    for check, count in checks.most_common():
        print(f"  {check}: {count}건 실패")
    return 0


if __name__ == "__main__":
    sys.exit(main())
