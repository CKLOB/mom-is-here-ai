import base64
import hashlib
import hmac
import json
from typing import Any

import pytest

from app.calls import ticket
from app.errors import ProblemError

SECRET = b"call-secret"
NOW = 1_000_000.0
CTX_HASH = hashlib.sha256(b"{}").hexdigest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_token(
    claims: dict[str, Any] | None = None,
    *,
    secret: bytes = SECRET,
    header: dict[str, Any] | None = None,
) -> str:
    body = {
        "sub": "user-1",
        "sid": "call-1",
        "jti": "jti-1",
        "exp": NOW + 60,
        "ctxHash": CTX_HASH,
        "voiceId": None,
        **(claims or {}),
    }
    head = _b64(json.dumps(header or {"alg": "HS256", "typ": "JWT"}).encode())
    payload = _b64(json.dumps(body).encode())
    sig = hmac.new(secret, f"{head}.{payload}".encode(), hashlib.sha256).digest()
    return f"{head}.{payload}.{_b64(sig)}"


def test_verify_returns_claims_of_valid_ticket() -> None:
    t = ticket.verify(make_token({"voiceId": "abc123"}), SECRET, NOW)

    assert (t.sub, t.sid, t.jti, t.ctx_hash, t.voice_id) == (
        "user-1",
        "call-1",
        "jti-1",
        CTX_HASH,
        "abc123",
    )


@pytest.mark.parametrize(
    ("claims", "cloned"),
    [
        ({"voiceId": "abc123", "voiceSource": "cloned"}, True),
        ({"voiceId": "abc123", "voiceSource": "default"}, False),
        # 구분값이 없는 옛 티켓의 voiceId는 전부 복제 음색이다
        ({"voiceId": "abc123"}, True),
        ({"voiceId": "abc123", "voiceSource": None}, True),
        ({}, False),
    ],
)
def test_voice_is_cloned_unless_ticket_says_default(claims: dict[str, Any], cloned: bool) -> None:
    assert ticket.verify(make_token(claims), SECRET, NOW).cloned_voice is cloned


def test_persona_is_optional_and_read_from_ticket() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).persona is None
    assert ticket.verify(make_token({"persona": "dad"}), SECRET, NOW).persona == "dad"


WAKE_UP = {
    "title": "면접",
    "eventAt": "2026-12-25T09:00:00+09:00",
    "wakeAt": "2026-12-25T07:00:00+09:00",
}


def test_wake_up_proposal_is_optional_and_read_from_ticket() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).wake_up_proposal is None
    got = ticket.verify(make_token({"wakeUpProposal": WAKE_UP}), SECRET, NOW).wake_up_proposal
    assert got and got.model_dump(mode="json", by_alias=True) == WAKE_UP


@pytest.mark.parametrize(
    "broken",
    [
        "면접",
        {"title": "면접"},
        WAKE_UP | {"wakeAt": "곧"},
        WAKE_UP | {"wakeAt": "2026-12-25T07:00:00"},
    ],
    ids=["not-object", "missing", "not-time", "no-time-zone"],
)
def test_broken_wake_up_proposal_does_not_stop_the_call(
    broken: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """제안은 덤이다. 못 읽으면 제안 없이 통화하고, 로그에 일정 제목을 남기지 않는다."""
    claims = ticket.verify(make_token({"wakeUpProposal": broken}), SECRET, NOW)
    assert claims.wake_up_proposal is None and claims.sid == "call-1"
    assert "wakeUpProposal" in caplog.text and "면접" not in caplog.text


@pytest.mark.parametrize(
    "token",
    [
        make_token({"exp": NOW}),
        make_token(secret=b"other-secret"),
        make_token(header={"alg": "none"}),
        make_token(header={"alg": "HS512"}),
        make_token({"ctxHash": "not-a-hash"}),
        make_token({"jti": ""}),
        make_token({"voiceId": "../x"}),
        make_token({"persona": "uncle"}),
        make_token({"voiceId": "abc123", "voiceSource": "Default"}),
        "not.a.jwt.at-all",
        "garbage",
        "",
    ],
    ids=[
        "expired",
        "bad-signature",
        "alg-none",
        "other-alg",
        "bad-ctx-hash",
        "empty-jti",
        "bad-voice-id",
        "unknown-persona",
        "unknown-voice-source",
        "four-parts",
        "one-part",
        "empty",
    ],
)
def test_verify_rejects_invalid_ticket(token: str) -> None:
    with pytest.raises(ProblemError) as e:
        ticket.verify(token, SECRET, NOW)

    assert (e.value.status, e.value.code) == (401, "UNAUTHORIZED")


def test_tampered_payload_fails_signature() -> None:
    head, _, sig = make_token().split(".")
    forged = _b64(json.dumps({"sub": "x", "sid": "y", "jti": "z", "exp": NOW + 60}).encode())

    with pytest.raises(ProblemError):
        ticket.verify(f"{head}.{forged}.{sig}", SECRET, NOW)


def test_used_tickets_reject_reuse_until_expiry() -> None:
    used = ticket.UsedTickets()

    assert used.claim("a", exp=NOW + 60, now=NOW)
    assert not used.claim("a", exp=NOW + 60, now=NOW + 1)
    # 만료된 jti는 지운다. 만료 티켓은 verify에서 먼저 걸리므로 다시 받아도 안전하다
    assert used.claim("a", exp=NOW + 200, now=NOW + 61)


def test_language_claim_defaults_to_korean_and_rejects_unknown() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).language == "ko"
    assert ticket.verify(make_token({"language": "ja"}), SECRET, NOW).language == "ja"
    with pytest.raises(ProblemError):
        ticket.verify(make_token({"language": "fr"}), SECRET, NOW)


def test_check_in_claim_defaults_to_false() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).check_in is False
    assert ticket.verify(make_token({"checkIn": False}), SECRET, NOW).check_in is False
    assert ticket.verify(make_token({"checkIn": True}), SECRET, NOW).check_in is True


def test_can_act_claim_defaults_to_false() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).can_act is False
    assert ticket.verify(make_token({"canAct": True}), SECRET, NOW).can_act is True


def test_device_claim_tells_a_missing_list_from_an_empty_one() -> None:
    """옛 앱은 없고, 모두 꺼 둔 앱은 비어 있다. 모르는 값이 있어도 통화는 된다 (#238)."""
    assert ticket.verify(make_token(), SECRET, NOW).device_capabilities is None
    for said in ([], ["ALARM", "NEW"]):
        claims = ticket.verify(make_token({"deviceCapabilities": said}), SECRET, NOW)
        assert claims.device_capabilities == said


def test_can_lookup_claim_defaults_to_false() -> None:
    assert ticket.verify(make_token(), SECRET, NOW).can_lookup is False
    assert ticket.verify(make_token({"canLookup": True}), SECRET, NOW).can_lookup is True
