import pytest
from pydantic import ValidationError

from app.config import Settings


def _silence(monkeypatch: pytest.MonkeyPatch, value: str) -> float | None:
    monkeypatch.setenv("SERVICE_TOKEN", "t")
    monkeypatch.setenv("CALL_STT_SILENCE_SECS", value)
    return Settings(_env_file=None).call_stt_silence_secs


@pytest.mark.parametrize(
    ("value", "expected"), [("", None), ("0.192", 0.192), ("0.8", 0.8), ("3.0", 3.0)]
)
def test_call_stt_silence_accepts_provider_range(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: float | None
) -> None:
    assert _silence(monkeypatch, value) == expected


@pytest.mark.parametrize("value", ["0.19", "3.01", "0", "-1", "nan", "800"])
def test_call_stt_silence_rejects_out_of_range(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(ValidationError):
        _silence(monkeypatch, value)


def test_blank_embedding_migration_settings_mean_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "t")
    for name in ("MODEL", "PROVIDER", "DIMENSIONS"):
        monkeypatch.setenv(f"EMBEDDING_NEXT_{name}", "")
    monkeypatch.setenv("FAMILY_MIN_SCORE", "")

    settings = Settings(_env_file=None)

    assert settings.embedding_next_model == ""
    assert settings.family_min_score == 0.5


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"EMBEDDING_PROVIDER": "opengateway"}, "OPENGATEWAY_API_KEY"),
        ({"EMBEDDING_NEXT_MODEL": "x/new"}, "OPENGATEWAY_API_KEY"),
        ({"EMBEDDING_NEXT_MODEL": "old", "EMBEDDING_NEXT_PROVIDER": "ai_hub"}, "AI_HUB_API_KEY"),
        (
            {"EMBEDDING_MODEL": "x", "EMBEDDING_NEXT_MODEL": "x", "OPENGATEWAY_API_KEY": "k"},
            "EMBEDDING_NEXT_MODEL",
        ),
    ],
)
def test_incomplete_embedding_migration_settings_stop_startup(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], message: str
) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "t")
    for name in ("OPENGATEWAY_API_KEY", "AI_HUB_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)
