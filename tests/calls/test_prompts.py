from datetime import UTC, date, datetime
from typing import Any

import pytest

from app.calls.prompts import call_system
from app.calls.service import CALL_SCOPE_RULE
from app.chat import service as chat_service
from app.chat.schemas import ChatRequest, CustomPersona
from app.knowledge.schemas import FamilyKnowledgeHit, Ingredient, KnowledgeHit

HIT = KnowledgeHit(
    id="laundry-care-label.md#0",
    title="세탁 기호 읽기",
    category="세탁",
    content="니트는 울 코스나 손세탁으로 중성세제를 쓴다.",
    source_name="한국소비자원",
    source_url="https://example.com/care",
    checked_at=date(2026, 12, 1),
    score=0.8,
)

FAMILY_HIT = FamilyKnowledgeHit(
    id="family-1",
    kind="recipe",
    title="우리집 된장찌개",
    content="두부는 마지막에 넣는다.",
    ingredients=[Ingredient(name="두부", amount="반모")],
    steps=["육수를 끓인다", "된장을 푼다", "두부를 넣는다"],
    score=0.9,
)

PROFILE = {
    "label": "엄마",
    "lifestyleTips": [
        {"id": "p1", "text": "수건은 삶아서 햇볕에 말린다", "quotes": ["수건은 꼭 삶아서 널어라"]}
    ],
    "advice": [],
    "expressionTraits": [],
}


def req(**patch: Any) -> ChatRequest:
    body = {"message": "니트 세탁기 돌려도 돼?", "style": "gentle"} | patch
    return ChatRequest.model_validate(body)


def test_section_order_is_identity_scope_speaking_role_answer() -> None:
    system = call_system(req(), [], [], "mom")

    identity = system.index("[AI 여부]")
    scope = system.index("[대답하는 범위]")
    speaking = system.index("[말하는 법]")
    role = system.index("[역할: 엄마]")
    answer = system.index("[답하기]")
    assert identity < scope < speaking < role < answer


@pytest.mark.parametrize("persona", ["mom", "dad", None])
def test_fixed_sections_stay_under_1800_chars_without_materials(persona: Any) -> None:
    system = call_system(req(), [], [], persona)

    assert "<참고자료>" not in system and "<가족지식>" not in system
    assert len(system) <= 1800


def test_identity_and_safety_are_kept() -> None:
    system = call_system(req(), [], [], "mom")

    assert "AI" in system and "실제 부모" in system
    assert "119" in system


def test_call_scope_rule_is_included_verbatim() -> None:
    system = call_system(req(), [], [], "mom")

    assert CALL_SCOPE_RULE in system


def test_no_search_results_adds_no_material_instruction() -> None:
    system = call_system(req(), [], [], "mom")

    assert "<참고자료>" not in system
    assert "<가족지식>" not in system
    assert "<부모프로필>" not in system


def test_hits_go_into_the_system_prompt() -> None:
    system = call_system(req(), [HIT], [], "mom")

    assert "<참고자료>" in system and HIT.content in system and HIT.id in system


def test_family_knowledge_goes_into_the_system_prompt() -> None:
    system = call_system(req(), [], [FAMILY_HIT], "mom")

    assert "<가족지식>" in system and FAMILY_HIT.content in system


def test_parent_profile_goes_in_with_attribution_rule() -> None:
    system = call_system(req(parentProfile=PROFILE), [], [], "mom")

    assert "<부모프로필>" in system and "[p1]" in system
    assert "엄마 프로필에 따르면" in system


def test_approved_speech_replaces_preset_role_and_is_followed() -> None:
    speech = [{"id": "p9", "text": "사투리로 끼니를 챙긴다", "quotes": ["밥은 묵었나"]}]
    system = call_system(req(parentProfile=PROFILE | {"expressionTraits": speech}), [], [], "mom")

    assert "[역할" not in system and "네가 말하는 방식이다" in system
    assert "네가 말하는 방식이다" not in call_system(req(parentProfile=PROFILE), [], [], "mom")


def test_custom_persona_replaces_role_section() -> None:
    persona = CustomPersona(name="보리", relation_label="이모")
    system = call_system(req(customPersona=persona), [], [], "mom")

    assert "[역할: 엄마]" not in system and "[역할: 아빠]" not in system
    assert "[역할]" in system and "<페르소나>" in system


@pytest.mark.parametrize(
    ("persona", "role_marker"),
    [("mom", "[역할: 엄마]"), ("dad", "[역할: 아빠]")],
)
def test_persona_selects_matching_role_section(persona: Any, role_marker: str) -> None:
    system = call_system(req(), [], [], persona)

    other = "[역할: 아빠]" if persona == "mom" else "[역할: 엄마]"
    assert role_marker in system and other not in system


def test_no_persona_and_no_custom_persona_has_no_role_section() -> None:
    system = call_system(req(), [], [], None)

    assert "[역할" not in system


@pytest.mark.parametrize(
    ("style", "phrase"),
    [
        ("gentle", "부드럽게 공감부터"),
        ("thorough", "꼼꼼히 챙겨"),
        ("cheerful", "놀리지는 않는다"),
        ("practical", "군더더기 없이"),
    ],
)
def test_style_is_condensed_to_one_line_without_checklists(style: str, phrase: str) -> None:
    system = call_system(req(style=style), [], [], "mom")

    assert phrase in system
    assert "체크리스트" not in system


def test_current_time_rule_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 21, 15, 5, tzinfo=UTC).astimezone(chat_service._KST)
    monkeypatch.setattr(chat_service, "_now", lambda: now)

    system = call_system(req(), [], [], "mom")

    assert "한국 시각으로 2026년 12월 22일 화요일 0시 5분" in system
