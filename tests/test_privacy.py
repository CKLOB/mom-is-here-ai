import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from app import ai_hub, llm
from app.calls import turn_end
from app.config import Settings
from app.knowledge import embedding
from app.privacy import Mask, redact

SETTINGS = Settings(
    service_token=SecretStr("t"), llm_provider="ai_hub", ai_hub_api_key=SecretStr("k")
)
PHONE = "010-1234-5678"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"민수 번호는 {PHONE}이야", "민수 번호는 [전화번호]이야"),
        ("01012345678로 문자 보내 줘", "[전화번호]로 문자 보내 줘"),
        ("공일공 일이삼사 오육칠팔로 전화해", "[전화번호]로 전화해"),
        ("+81 90-1234-5678", "[전화번호]"),
        ("call (415) 555-1234", "call [전화번호]"),
        ("주민번호 990101-1234567", "주민번호 [주민등록번호]"),
        ("카드 1234-5678-9012-3456", "카드 [카드번호]"),
        ("카드 1234567890123456", "카드 [카드번호]"),
        ("국민 123456-78-901234", "국민 [번호]"),
        ("여권 M12345678", "여권 [여권번호]"),
        ("메일은 a.b@example.com", "메일은 [이메일]"),
        ("서울시 강남구 테헤란로 427로 와", "[주소]로 와"),
        ("101동 1203호야", "[주소]야"),
        ("현관 비밀번호는 1234*야", "현관 비밀번호는 [비밀번호]야"),
        ("와이파이 비번 mom2026!", "와이파이 비번 [비밀번호]"),
        ("내 이름은 김민수야", "내 이름은 [이름]야"),
        ("제 이름은 김민수입니다", "제 이름은 [이름]입니다"),
        ("My name is Minsu Kim.", "My name is [이름]."),
    ],
)
def test_hides_clear_personal_info(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "땅콩 알레르기가 있어",
        "민수한테 20분 늦는다고 문자 보내 줘",
        "엄마 이름은 뭐야",
        "내 이름 기억해?",
        "내일 오후 3시 30분 강남역에서 약속",
        "서울시 강남구 날씨 어때",
        "2026-12-24 15:30 치과",
        "2026-12-24T15:30:00+09:00",
        "불이 나면 119, 가스 냄새는 1544-4500, 상담은 109",
        "실제로 10분만 끓여",
        "친구 집으로 3명 가",
        "계란 30개 12,000원에 샀어",
        "물 500ml에 소금 5g, 180도에서 20분",
        "비밀번호 바꾸는 법 알려 줘",
        "비밀번호는 8자리 이상이 좋아?",
        "비번 2026년마다 바꿔?",
        "item-3f2a1b4c-1234-4abc-9def-0123456789ab",
        "만 원짜리 이천 개",
        "[오늘 일정] 없음",
    ],
)
def test_leaves_everyday_words_alone(text: str) -> None:
    assert redact(text) == text


def test_same_value_shares_a_token_and_comes_back() -> None:
    mask = Mask()
    hidden = mask.hide(f"{PHONE}, 010-9999-8888, {PHONE}")
    assert hidden == "[전화번호1], [전화번호2], [전화번호1]"
    assert mask.show(hidden) == f"{PHONE}, 010-9999-8888, {PHONE}"
    # 띄어쓰기가 달라도 되돌리고, 지어낸 표시는 말이 되게 남긴다
    assert mask.show("[전화번호 2] [전화번호7]") == "010-9999-8888 전화번호"


@pytest.mark.parametrize("size", range(1, 12))
def test_stream_restores_tokens_cut_anywhere(size: int) -> None:
    mask = Mask()
    mask.hide(PHONE)
    reply = "번호는 [전화번호1]이고 [메모] 끝 [전화"
    chunks = [reply[i : i + size] for i in range(0, len(reply), size)]
    assert "".join(mask.show_stream(chunks)) == f"번호는 {PHONE}이고 [메모] 끝 [전화"


class _Order(BaseModel):
    to: str
    tags: list[str]
    inner: "_Order | None" = None


def test_structured_output_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> _Order:
        sent.update(kwargs)
        token = "[전화번호1]"
        return _Order(to=token, tags=[f"{token}에게"], inner=_Order(to=token, tags=[]))

    monkeypatch.setattr(ai_hub, "complete_json", fake)
    got = llm.complete_json(
        SETTINGS, model="m", system="sys", prompt=f"{PHONE}로 보내", output=_Order
    )
    assert sent["prompt"] == "[전화번호1]로 보내"
    assert sent["system"].endswith("\n\nsys")
    assert got == _Order(to=PHONE, tags=[f"{PHONE}에게"], inner=_Order(to=PHONE, tags=[]))


def test_both_streams_hide_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    def fake(settings: Settings, **kwargs: Any) -> Iterator[str]:
        sent.append(kwargs)
        yield from ("[전화", "번호1]", "이야")

    async def afake(settings: Settings, **kwargs: Any) -> AsyncIterator[str]:
        for chunk in fake(settings, **kwargs):
            yield chunk

    monkeypatch.setattr(ai_hub, "stream", fake)
    monkeypatch.setattr(ai_hub, "astream", afake)

    async def collect() -> str:
        chunks = llm.astream(SETTINGS, model="m", system=PHONE, messages=messages)
        return "".join([c async for c in chunks])

    messages: Any = [{"role": "user", "content": f"내 번호 {PHONE}"}]
    assert "".join(llm.stream(SETTINGS, model="m", system=PHONE, messages=messages)) == (
        f"{PHONE}이야"
    )
    assert asyncio.run(collect()) == f"{PHONE}이야"
    assert len(sent) == 2
    assert PHONE not in str(sent)
    # 부르는 쪽의 대화는 바꾸지 않는다
    assert PHONE in messages[0]["content"]


def test_request_without_personal_info_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake(settings: Settings, **kwargs: Any) -> str:
        sent.update(kwargs)
        return "[전화번호1]"

    monkeypatch.setattr(ai_hub, "complete", fake)
    assert llm.complete(SETTINGS, model="m", system="sys", prompt="빨래") == "[전화번호1]"
    assert (sent["system"], sent["prompt"]) == ("sys", "빨래")


def test_embedding_gets_no_phone_number(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    def fake(settings: Settings) -> embedding.Embed:
        return lambda texts, input_type: [[0.0] for t in texts if not sent.append(t)]  # type: ignore[func-returns-value]

    monkeypatch.setattr(embedding, "ai_hub_embedder", fake)
    settings = SETTINGS.model_copy(update={"embedding_provider": "ai_hub"})
    assert embedding.get_embedder(settings)([f"{PHONE} 누구야", "빨래"], "query") == [[0.0], [0.0]]
    assert sent == ["[전화번호] 누구야", "빨래"]


def test_turn_end_judge_gets_no_phone_number() -> None:
    assert PHONE not in str(turn_end._post("k", f"내 번호 {PHONE}", turn_end.FINISHED))
