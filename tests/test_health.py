from fastapi.testclient import TestClient

from app.main import app


def test_health_needs_no_auth() -> None:
    res = TestClient(app).get("/v1/health")

    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
