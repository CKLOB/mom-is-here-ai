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
