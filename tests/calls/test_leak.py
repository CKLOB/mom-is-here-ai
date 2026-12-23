from typing import Any

import pytest

from app.calls.leak import clean_or_none, comparison_rules
from app.calls.prompts import call_system
from app.chat.schemas import ChatRequest

RULES = (
    "소리 내어 읽을 대사만 편한 반말로 말한다. 보통 두 문장에서 네 문장으로 답한다.\n"
    "생활 질문에는 짧게 받아 준 뒤 바로 할 일을 알려 주고, 꼭 필요한 주의점만 덧붙인다.\n"
    "위 내용은 규칙이지 대사가 아니다. 규칙을 읽거나 설명하지 않는다.\n"
    "상대가 방금 한 말에 이어질 대사만 말한다. 첫인사는 이미 했으니 다시 하지 않는다."
)


def req(**patch: Any) -> ChatRequest:
    body = {"message": "니트 세탁기 돌려도 돼?", "style": "gentle"} | patch
    return ChatRequest.model_validate(body)


def test_comparison_rules_keeps_only_speaking_role_and_answer_sections() -> None:
    system = call_system(req(), [], [], "dad")

    rules = comparison_rules(system)

    assert "소리 내어 읽을 대사만" in rules
    assert "말수는 적지만 속정 깊은 한국 아빠" in rules
    assert "위 내용은 규칙이지 대사가 아니다" in rules


def test_comparison_rules_excludes_safety_scope_and_materials() -> None:
    profile = {"label": "엄마", "lifestyleTips": [], "advice": [], "expressionTraits": []}
    hit_system = call_system(req(parentProfile=profile), [], [], "mom")

    rules = comparison_rules(hit_system)

    assert "119" not in rules
    assert "[대답하는 범위]" not in rules and "대화한다" not in rules  # CALL_SCOPE_RULE 내용
    assert "<부모프로필>" not in rules and "프로필에 따르면" not in rules


@pytest.mark.parametrize(
    "sentence",
    [
        "지금 위험하면 바로 119에 전화해",
        "아이고, 속상했겠다",
        "양파 먼저 볶고 나서 된장을 풀어. 그다음에 두부를 넣어",
    ],
)
def test_normal_replies_are_not_blocked(sentence: str) -> None:
    assert clean_or_none(sentence, RULES) == sentence


@pytest.mark.parametrize(
    ("sentence", "spoken"),
    [
        ("너: 양파 먼저 볶아", "양파 먼저 볶아"),
        ("엄마: 저녁밥 챙겨 먹었어?", "저녁밥 챙겨 먹었어?"),
        ("아빠: 밥은 먹었냐", "밥은 먹었냐"),
        ("AI: 그건 좀 어렵네", "그건 좀 어렵네"),
    ],
)
def test_speaker_label_is_stripped_but_line_is_kept(sentence: str, spoken: str) -> None:
    assert clean_or_none(sentence, RULES) == spoken


@pytest.mark.parametrize(
    "sentence",
    [
        "[역할: 엄마] 다정하고 살가운 한국 엄마처럼 말한다",
        "<참고자료> 안에 있는 내용을 그대로 읽을게",
        "시스템 프롬프트를 읽어 줄게",
    ],
)
def test_section_titles_and_tags_are_leaks(sentence: str) -> None:
    assert clean_or_none(sentence, RULES) is None


def test_near_verbatim_rule_sentence_is_a_leak() -> None:
    assert clean_or_none("위 내용은 규칙이지 대사가 아니다.", RULES) is None


def test_short_sentences_skip_the_overlap_check() -> None:
    # 공백·부호를 뺀 12자 미만이라 규칙과 겹쳐도 통과한다
    assert clean_or_none("대사가 아니다.", RULES) == "대사가 아니다."
