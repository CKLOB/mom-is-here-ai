from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app


def test_search_requires_service_token() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    try:
        res = TestClient(app).post("/v1/knowledge/search", json={"query": "락스"})
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 401
