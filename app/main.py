from fastapi import FastAPI

from app import health
from app.errors import add_problem_handlers

app = FastAPI(title="mom-is-here-ai", version="0.1.0")
add_problem_handlers(app)
app.include_router(health.router, prefix="/v1")
