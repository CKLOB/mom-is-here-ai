"""knowledge/*.md 원본을 읽어 색인할 청크로 나눈다."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, HttpUrl

Category = Literal["요리", "세탁", "청소", "주거", "장보기"]


class SourceMeta(BaseModel):
    title: str
    category: Category
    source_name: str
    source_url: HttpUrl
    checked_at: date


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    category: Category
    content: str
    source_name: str
    source_url: str
    checked_at: date


def chunk_text(chunk: Chunk) -> str:
    """임베딩에 넣는 청크 텍스트. 색인과 모델 비교 평가가 같은 형식을 쓴다."""
    return f"{chunk.title}\n{chunk.content}"


def split_chunks(body: str, max_chars: int = 800) -> list[str]:
    """빈 줄로 나눈 문단을 max_chars 안에서 이어 붙인다. 긴 문단 하나는 자르지 않는다."""
    chunks: list[str] = []
    for paragraph in (p.strip() for p in body.split("\n\n")):
        if not paragraph:
            continue
        if chunks and len(chunks[-1]) + 2 + len(paragraph) <= max_chars:
            chunks[-1] += "\n\n" + paragraph
        else:
            chunks.append(paragraph)
    return chunks


def parse_source(name: str, text: str) -> list[Chunk]:
    # ponytail: `key: value` 한 줄 frontmatter만 읽는다. 여러 줄 값이 필요하면 YAML 파서를 쓴다
    head, sep, body = text.removeprefix("---\n").partition("\n---\n")
    if not text.startswith("---\n") or not sep:
        raise ValueError(f"{name}: frontmatter(---)가 없습니다.")
    fields = dict(line.split(":", 1) for line in head.splitlines() if line.strip())
    meta = SourceMeta.model_validate({k.strip(): v.strip() for k, v in fields.items()})
    return [
        Chunk(
            id=f"{name}#{i}",
            title=meta.title,
            category=meta.category,
            content=content,
            source_name=meta.source_name,
            source_url=str(meta.source_url),
            checked_at=meta.checked_at,
        )
        for i, content in enumerate(split_chunks(body))
    ]


def load_sources(directory: Path) -> list[Chunk]:
    paths = sorted(p for p in directory.glob("*.md") if p.name != "README.md")
    return [c for p in paths for c in parse_source(p.stem, p.read_text(encoding="utf-8"))]
