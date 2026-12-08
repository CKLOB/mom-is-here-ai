from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.knowledge.sources import load_sources, parse_source, split_chunks

DOC = """---
title: 식중독 예방
category: 요리
source_name: 식품의약품안전처
source_url: https://www.mfds.go.kr
checked_at: 2026-12-08
---

손을 30초 이상 씻는다.

고기는 속까지 익힌다.
"""


def test_parse_source_reads_frontmatter_and_body() -> None:
    [chunk] = parse_source("food-safety", DOC)

    assert chunk.id == "food-safety#0"
    assert chunk.title == "식중독 예방"
    assert chunk.category == "요리"
    assert chunk.source_name == "식품의약품안전처"
    assert chunk.source_url == "https://www.mfds.go.kr/"
    assert chunk.checked_at == date(2026, 12, 8)
    assert chunk.content == "손을 30초 이상 씻는다.\n\n고기는 속까지 익힌다."


def test_parse_source_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        parse_source("x", DOC.replace("category: 요리", "category: 운동"))


def test_parse_source_rejects_missing_frontmatter() -> None:
    with pytest.raises(ValueError, match="frontmatter"):
        parse_source("x", "본문만 있다")


def test_split_chunks_packs_paragraphs_up_to_limit() -> None:
    body = "가" * 30 + "\n\n" + "나" * 30 + "\n\n" + "다" * 30

    assert split_chunks(body, max_chars=70) == ["가" * 30 + "\n\n" + "나" * 30, "다" * 30]


def test_split_chunks_keeps_oversized_paragraph_whole() -> None:
    assert split_chunks("가" * 100, max_chars=10) == ["가" * 100]


def test_repository_knowledge_files_are_valid() -> None:
    chunks = load_sources(Path(__file__).resolve().parent.parent / "knowledge")

    assert {c.category for c in chunks} == {"요리", "세탁", "청소", "주거", "장보기"}
