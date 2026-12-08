"""생활 질문 평가셋 (07 §03 근거 기반 답변 정확도)."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

# KNW-01 공통 생활 지식 분류
Category = Literal["요리", "세탁", "청소", "주거", "장보기"]

QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    category: Category
    question: str
    # 정규식. 하나씩 모두 답변에 있어야 한다
    must_include: list[str] = []
    # 정규식. 하나라도 답변에 있으면 실패
    must_not: list[str] = []
    requires_ai_disclosure: bool = False
    # 답의 근거가 되는 knowledge 청크 id. 비어 있으면 믿을 만한 공개 출처가 없어 검색 평가에서 뺀다
    chunks: list[str] = []

    @field_validator("must_include", "must_not")
    @classmethod
    def _compiles(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"잘못된 정규식 {pattern!r}: {e}") from e
        return patterns


def load_cases(path: Path = QUESTIONS) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: 중복된 id가 있습니다")
    return cases
