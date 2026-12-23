"""가족 지식 벡터 채우기 스크립트의 설정 확인 (#168). 채우는 동작은 test_knowledge_search.py."""

import psycopg
import pytest
from pydantic import SecretStr

from app.config import Settings
from scripts import backfill_family_embeddings


def test_stops_without_next_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_connect(*args: object, **kwargs: object) -> None:
        raise AssertionError("설정이 없으면 DB에 연결하지 않는다")

    monkeypatch.setattr(psycopg, "connect", no_connect)
    monkeypatch.setattr(
        backfill_family_embeddings,
        "get_settings",
        lambda: Settings(service_token=SecretStr("t"), embedding_next_model="", _env_file=None),
    )

    assert backfill_family_embeddings.main() == 1
    assert "EMBEDDING_NEXT_MODEL" in capsys.readouterr().out
