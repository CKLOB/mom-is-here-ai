from typing import Annotated

from fastapi import APIRouter, Depends, Path

from app import llm
from app.auth import require_service_token
from app.config import SettingsDep
from app.db import ConnDep
from app.knowledge import answers, service
from app.knowledge.embedding import EmbedderDep, NextEmbedderDep
from app.knowledge.schemas import (
    AnswerStructureRequest,
    FamilyItem,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)

router = APIRouter(
    prefix="/knowledge", tags=["knowledge"], dependencies=[Depends(require_service_token)]
)


FamilyId = Annotated[str, Path(min_length=1, max_length=100)]
ItemId = Annotated[str, Path(min_length=1, max_length=100)]


@router.post("/search", summary="생활 지식 검색 (공통, familyId를 주면 가족 지식 포함)")
def search_knowledge(
    req: KnowledgeSearchRequest, conn: ConnDep, embed: EmbedderDep, settings: SettingsDep
) -> KnowledgeSearchResponse:
    return KnowledgeSearchResponse(
        results=service.search_with_family(conn, req, embed, settings.embedding_model)
    )


@router.put(
    "/family/{family_id}/items/{item_id}", status_code=204, summary="가족 승인 팁·레시피 색인"
)
def upsert_family_item(
    family_id: FamilyId,
    item_id: ItemId,
    item: FamilyItem,
    conn: ConnDep,
    embed: EmbedderDep,
    next_embed: NextEmbedderDep,
    settings: SettingsDep,
) -> None:
    model = settings.embedding_model
    service.upsert_family_item(conn, family_id, item_id, item, embed, model)
    if next_embed:
        service.add_next_vector(
            conn, family_id, item_id, next_embed, model, settings.embedding_next_model
        )


@router.delete(
    "/family/{family_id}/items/{item_id}",
    status_code=204,
    summary="가족 지식 한 건 삭제. 2xx는 삭제가 반영된 뒤 돌려준다",
)
def delete_family_item(family_id: FamilyId, item_id: ItemId, conn: ConnDep) -> None:
    service.delete_family_item(conn, family_id, item_id)


@router.delete(
    "/family/{family_id}",
    status_code=204,
    summary="가족 지식 전체 삭제 (동의 철회). 2xx는 삭제가 반영된 뒤 돌려준다",
)
def delete_family(family_id: FamilyId, conn: ConnDep) -> None:
    service.delete_family(conn, family_id)


@router.post(
    "/family/answers/structure",
    summary="부모 답변을 가족 지식 등록 형식으로 정리 (CON-03)",
    description=(
        "응답 본문은 `PUT /v1/knowledge/family/{family_id}/items/{item_id}` 본문과 같다. "
        "저장하지 않는다. server는 답변 제공자가 동의한 뒤에만 그대로 등록한다. "
        "답변에서 쓸 수 있는 결과를 만들지 못하면 422 `CONTENT_BLOCKED`다."
    ),
)
def structure_answer(body: AnswerStructureRequest, settings: SettingsDep) -> FamilyItem:
    def call(system: str, prompt: str) -> answers.AnswerDraft | None:
        return llm.complete_json(
            settings,
            model=settings.main_model,
            system=system,
            prompt=prompt,
            output=answers.AnswerDraft,
        )

    return answers.structure_answer(body, call)
