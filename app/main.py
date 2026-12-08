from fastapi import FastAPI

from app import health
from app.briefings import router as briefings
from app.chat import router as chat
from app.clone import router as clone
from app.errors import add_problem_handlers
from app.fridge import router as fridge
from app.guides import router as guides
from app.knowledge import router as knowledge
from app.nags import router as nags
from app.patterns import router as patterns
from app.shopping import router as shopping
from app.tips import router as tips

app = FastAPI(title="mom-is-here-ai", version="0.1.0")
add_problem_handlers(app)
app.include_router(health.router, prefix="/v1")
app.include_router(patterns.router, prefix="/v1")
app.include_router(nags.router, prefix="/v1")
app.include_router(knowledge.router, prefix="/v1")
app.include_router(briefings.router, prefix="/v1")
app.include_router(clone.router, prefix="/v1")
app.include_router(chat.router, prefix="/v1")
app.include_router(shopping.router, prefix="/v1")
app.include_router(guides.router, prefix="/v1")
app.include_router(fridge.router, prefix="/v1")
app.include_router(fridge.recipes_router, prefix="/v1")
app.include_router(tips.router, prefix="/v1")
