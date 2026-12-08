from fastapi import APIRouter, Depends

from app.auth import require_service_token
from app.config import SettingsDep
from app.db import ConnDep
from app.knowledge import service
from app.knowledge.embedding import EmbedderDep
from app.knowledge.schemas import KnowledgeSearchRequest, KnowledgeSearchResponse

router = APIRouter(
    prefix="/knowledge", tags=["knowledge"], dependencies=[Depends(require_service_token)]
)


@router.post("/search", summary="공통 생활 지식 검색")
def search_knowledge(
    req: KnowledgeSearchRequest, conn: ConnDep, embed: EmbedderDep, settings: SettingsDep
) -> KnowledgeSearchResponse:
    return KnowledgeSearchResponse(
        results=service.search(conn, req, embed, settings.embedding_model)
    )
