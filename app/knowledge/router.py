from typing import Annotated

from fastapi import APIRouter, Depends, Path

from app.auth import require_service_token
from app.config import SettingsDep
from app.db import ConnDep
from app.knowledge import service
from app.knowledge.embedding import EmbedderDep
from app.knowledge.schemas import FamilyItem, KnowledgeSearchRequest, KnowledgeSearchResponse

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
    settings: SettingsDep,
) -> None:
    service.upsert_family_item(conn, family_id, item_id, item, embed, settings.embedding_model)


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
