import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/knowledge/search"),
        ("PUT", "/v1/knowledge/family/fam-a/items/tip-1"),
        ("DELETE", "/v1/knowledge/family/fam-a/items/tip-1"),
        ("DELETE", "/v1/knowledge/family/fam-a"),
    ],
)
def test_knowledge_requires_service_token(method: str, path: str) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(service_token=SecretStr("token"))
    try:
        res = TestClient(app).request(method, path, json={"query": "락스"})
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 401
