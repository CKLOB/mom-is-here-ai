"""임베딩 이전 비교 평가 (#168). 실제 API는 부르지 않는다."""

import time
from pathlib import Path

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import ProblemError
from app.knowledge.embedding import Embed, EmbedInput
from evals import embedding_migration
from evals.embedding_migration import main

KEYS = {"ai_hub_api_key": SecretStr("hub"), "opengateway_api_key": SecretStr("gate")}


def use(monkeypatch: pytest.MonkeyPatch, embed: Embed | None, **keys: SecretStr) -> list[str]:
    """설정과 임베딩 함수를 바꾸고, 만든 모델 이름을 모은다. embed가 None이면 부르지 않아야 한다."""
    made: list[str] = []

    def make(settings: Settings) -> Embed:
        assert embed is not None, "API를 부르면 안 된다"
        made.append(f"{settings.embedding_model}@{settings.embedding_dimensions}")
        return embed

    settings = Settings(service_token=SecretStr("t"), _env_file=None).model_copy(
        update={"ai_hub_api_key": None, "opengateway_api_key": None, **keys}
    )
    monkeypatch.setattr(embedding_migration, "_settings", lambda: settings)
    monkeypatch.setattr(embedding_migration, "get_embedder", make)
    return made


def test_compares_models_and_embeds_queries_one_by_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[EmbedInput, int]] = []

    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        calls.append((input_type, len(texts)))
        return [[1.0, 0.0] for _ in texts]

    made = use(monkeypatch, embed, **KEYS)

    assert main([]) == 0

    out = capsys.readouterr().out
    assert made == [
        "embeddinggemma-2@768",
        "sionic-ai/comsat-embed-ko-8b-preview@2048",
        "sionic-ai/comsat-embed-ko-8b-preview@4096",
    ]
    # 앱은 검색어를 하나씩 보낸다. 묶어 보내면 지연이 다르게 나온다
    assert {n for kind, n in calls if kind == "query"} == {1}
    assert out.count("| `") == 3 and "hit@5" in out and "MRR@5" in out


def test_dry_run_calls_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, None)

    assert main(["--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "최대 비용 $0.0" in out and "embeddinggemma-2" in out


def test_missing_keys_are_skipped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, None)

    assert main([]) == 0

    out = capsys.readouterr().out
    assert "SKIP: OPENGATEWAY_API_KEY" in out and "SKIP: AI_HUB_API_KEY" in out


def test_cost_cap_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, None, **KEYS)

    assert main(["--max-cost", "0.000001"]) == 1
    assert "상한" in capsys.readouterr().out


def test_time_cap_interrupts_a_hanging_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def hang(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        time.sleep(30)
        return []

    use(monkeypatch, hang, **KEYS)
    started = time.monotonic()

    assert main(["--max-seconds", "0.3"]) == 1

    assert time.monotonic() - started < 5
    assert "0.3초" in capsys.readouterr().out


def test_failed_model_is_reported_and_others_continue(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def embed(texts: list[str], input_type: EmbedInput) -> list[list[float]]:
        raise ProblemError(503, "UPSTREAM_QUOTA_EXHAUSTED", "no balance")

    use(monkeypatch, embed, **KEYS)

    assert main([]) == 1
    assert capsys.readouterr().out.count("UPSTREAM_QUOTA_EXHAUSTED") == 3
