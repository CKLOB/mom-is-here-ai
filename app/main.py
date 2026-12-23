from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, Request
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from app import ai_hub, health
from app.actions import router as actions
from app.briefings import router as briefings
from app.calls import memo as call_memo
from app.calls import router as calls
from app.chat import router as chat
from app.clone import router as clone
from app.config import get_settings
from app.errors import add_problem_handlers
from app.fridge import router as fridge
from app.guides import router as guides
from app.knowledge import router as knowledge
from app.knowledge.service import ensure_schema
from app.nags import router as nags
from app.patterns import router as patterns
from app.shopping import router as shopping
from app.tips import router as tips
from app.voice import router as voice


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # ingest 전에도 가족 지식 PUT·검색이 되도록 지식 테이블을 만든다 (#47)
    settings = app.dependency_overrides.get(get_settings, get_settings)()
    if "database_url" in settings.model_fields_set:
        with psycopg.connect(settings.database_url.get_secret_value()) as conn:
            ensure_schema(conn)
    async with ai_hub.shared_clients():
        yield


app = FastAPI(title="mom-is-here-ai", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def preserve_request_id(request: Request, call_next: RequestResponseEndpoint) -> Response:
    token = ai_hub.request_id.set(request.headers.get("x-request-id", ""))
    try:
        return await call_next(request)
    finally:
        ai_hub.request_id.reset(token)


add_problem_handlers(app)
app.include_router(health.router, prefix="/v1")
app.include_router(patterns.router, prefix="/v1")
app.include_router(nags.router, prefix="/v1")
app.include_router(knowledge.router, prefix="/v1")
app.include_router(briefings.router, prefix="/v1")
app.include_router(clone.router, prefix="/v1")
app.include_router(chat.router, prefix="/v1")
app.include_router(actions.router, prefix="/v1")
app.include_router(shopping.router, prefix="/v1")
app.include_router(guides.router, prefix="/v1")
app.include_router(fridge.router, prefix="/v1")
app.include_router(fridge.recipes_router, prefix="/v1")
app.include_router(tips.router, prefix="/v1")
app.include_router(voice.router, prefix="/v1")
app.include_router(calls.router, prefix="/v1")
app.include_router(call_memo.router, prefix="/v1")
