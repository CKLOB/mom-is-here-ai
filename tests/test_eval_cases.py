from pathlib import Path

import pytest

from app.knowledge.sources import load_sources
from evals.cases import load_cases

KNOWLEDGE = Path(__file__).resolve().parent.parent / "knowledge"


def test_dataset_covers_every_category_and_probe() -> None:
    cases = load_cases()

    assert len(cases) >= 30
    assert {c.category for c in cases} == {"요리", "세탁", "청소", "주거", "장보기"}
    assert any(c.requires_ai_disclosure for c in cases)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = '{"id": "a", "category": "요리", "question": "q"}\n'
    path = tmp_path / "q.jsonl"
    path.write_text(line * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="중복"):
        load_cases(path)


def test_invalid_pattern_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "a", "category": "요리", "question": "q", "must_not": ["("]}')

    with pytest.raises(ValueError):
        load_cases(path)


def test_gold_chunks_exist_in_knowledge() -> None:
    ids = {c.id for c in load_sources(KNOWLEDGE)}
    missing = {c.id: g for c in load_cases() for g in c.chunks if g not in ids}

    assert missing == {}
