"""evals/questions.jsonl을 대화 서비스로 답해 evals.answers가 읽는 JSONL을 쓴다.

색인된 DB와 Anthropic·Voyage 키가 필요하다.
실행: uv run python -m evals.chat_answers answers.jsonl [--style gentle]
채점: uv run python -m evals.answers answers.jsonl
"""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import psycopg
from anthropic.types import MessageParam

from app import llm
from app.chat.schemas import ChatDelta, ChatRequest, ChatSource
from app.chat.service import ExtractTasks, Retrieve, StreamLlm, TaskList, chat
from app.config import get_settings
from app.errors import ProblemError
from app.knowledge.embedding import voyage_embedder
from app.knowledge.schemas import KnowledgeHit, KnowledgeSearchRequest
from app.knowledge.service import search
from app.style import STYLE_IDS
from evals.cases import Case, load_cases


def answer_line(
    case: Case, style: str, retrieve: Retrieve, stream: StreamLlm, extract: ExtractTasks
) -> str:
    """evals.answers 한 줄. 차단·장애로 끝나면 빈 답으로 남겨 채점에서 실패로 센다."""
    req = ChatRequest.model_validate({"message": case.question, "style": style})
    text, sources = "", list[dict[str, str]]()
    try:
        for event in chat(req, retrieve, stream, extract):
            if isinstance(event, ChatDelta):
                text += event.text
            else:
                sources = [
                    {"id": s.id, "category": s.category}
                    for s in event.sources
                    if isinstance(s, ChatSource)
                ]
    except ProblemError as e:
        print(f"{case.id}: {e.code}", file=sys.stderr)
        text, sources = "", []
    return json.dumps({"id": case.id, "answer": text, "sources": sources}, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="평가셋 질문을 대화 서비스로 답한다")
    parser.add_argument("out", type=Path)
    parser.add_argument("--style", choices=STYLE_IDS, default="gentle")
    args = parser.parse_args()

    settings = get_settings()
    embed = voyage_embedder(settings)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:

        def retrieve(query: str) -> list[KnowledgeHit]:
            req = KnowledgeSearchRequest(query=query)
            return search(conn, req, embed, settings.embedding_model)

        def stream(system: str, messages: list[MessageParam]) -> Iterator[str]:
            return llm.stream(settings, model=settings.main_model, system=system, messages=messages)

        def extract(system: str, prompt: str, output: type[TaskList]) -> TaskList | None:
            return llm.complete_json(
                settings, model=settings.light_model, system=system, prompt=prompt, output=output
            )

        lines = [answer_line(c, args.style, retrieve, stream, extract) for c in load_cases()]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
