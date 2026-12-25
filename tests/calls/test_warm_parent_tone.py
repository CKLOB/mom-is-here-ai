"""기본 엄마·아빠(한국어, 커스텀 말투 아님)에만 적용하는 다정한 말투 규칙(#278, #281).

커스텀 페르소나·영어·일본어·페르소나 없음은 SHORT_TURN_RULE과 기존 상한을 그대로 쓴다 -
그 쪽은 tests/calls/test_short_turns.py, tests/calls/test_answer_length_cap.py가 본다.
"""

import asyncio
from typing import Literal

import pytest

from app.calls.service import (
    DAD_TURN_RULE,
    DANGER_RULE,
    MOM_TURN_RULE,
    SHORT_TURN_RULE,
    _avoid_reactions_rule,
    _recent_reactions,
    turn_rule,
)
from app.chat.schemas import ChatTurn
from tests.calls.test_service import make_call

# 공백·부호를 빼면 7자: 6자(일반 상한)는 넘지만 12자(엄마·아빠 상한)는 안 넘는다
REACTION = "진짜 속상했겠다."
COOK = (
    "첫번째로 쌀을 깨끗하게 씻어줘야해. "
    "두번째로 물의 양을 적당히 맞춰야돼. "
    "세번째로 밥솥에 넣고 취사버튼을 누르면돼."
)


def test_turn_rule_picks_the_right_rule_per_persona_and_not_danger() -> None:
    assert turn_rule([], [], warm_persona="mom") == MOM_TURN_RULE
    assert turn_rule([], [], warm_persona="dad") == DAD_TURN_RULE
    assert turn_rule([], [], warm_persona=None) == SHORT_TURN_RULE
    danger_turn = [ChatTurn(role="user", content="집에서 불이 났어")]
    assert turn_rule(danger_turn, [], warm_persona="mom") == DANGER_RULE
    assert turn_rule(danger_turn, [], warm_persona="dad") == DANGER_RULE
    assert turn_rule([], [], check_in=True, warm_persona="dad") == ""


def test_recent_reactions_picks_last_three_short_openers_most_recent_first() -> None:
    history = [
        ChatTurn(role="user", content="오늘 힘들었어"),
        ChatTurn(role="assistant", content="아이고 저런. 오늘 뭐 했어?"),
        ChatTurn(role="user", content="회사 갔다 왔지"),
        ChatTurn(role="assistant", content="고생했네 진짜로. 밥은 먹었어?"),
        ChatTurn(role="user", content="아직"),
        ChatTurn(role="assistant", content="얼른 챙겨 먹어. 저녁엔 뭐 먹을 거야?"),
        ChatTurn(role="user", content="글쎄"),
        ChatTurn(role="assistant", content="그렇구나. 생각나면 알려줘."),
    ]
    assert _recent_reactions(history) == ["그렇구나.", "얼른 챙겨 먹어.", "고생했네 진짜로."]


def test_recent_reactions_skips_long_first_sentences_and_empty_history() -> None:
    assert _recent_reactions([]) == []
    long_opener = ChatTurn(
        role="assistant",
        content="오늘 회사에서 있었던 일을 자세히 들어보니 진짜 속상했겠다. 밥은 먹었어?",
    )
    assert _recent_reactions([long_opener]) == []


def test_avoid_reactions_rule_formats_or_is_empty() -> None:
    assert _avoid_reactions_rule([]) == ""
    rule = _avoid_reactions_rule(["아이고.", "헐.", "아이고."])
    assert rule.startswith("[반응 바꾸기]")
    assert "아이고." in rule and "헐." in rule
    assert rule.count("아이고.") == 1  # 되풀이되는 반응은 한 번만 넣는다


def test_mom_first_short_reaction_is_exempt_and_total_capped_at_three() -> None:
    reply = f"{REACTION} {COOK}"
    call, _ = make_call([reply], persona="mom")
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert [t for t, _ in call.said] == [
        REACTION,
        "첫번째로 쌀을 깨끗하게 씻어줘야해.",
        "두번째로 물의 양을 적당히 맞춰야돼.",
    ]
    assert call._length_capped == 1


def test_dad_first_short_reaction_is_exempt_but_total_capped_at_two() -> None:
    """아빠는 엄마보다 한 문장 더 줄인다(반응 + 할 말 하나, #289)."""
    reply = f"{REACTION} {COOK}"
    call, _ = make_call([reply], persona="dad")
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert [t for t, _ in call.said] == [REACTION, "첫번째로 쌀을 깨끗하게 씻어줘야해."]
    assert call._length_capped == 1


def test_dad_first_sentence_over_forty_letters_stops_without_a_second_sentence() -> None:
    """첫 문장이 이미 40자가 넘으면 둘째 문장(할 말) 없이 거기서 멈춘다(#289)."""
    long_first = (
        "오늘 회사에서 있었던 일을 자세히 듣고 보니까 진짜 너무 속상했겠다 그래도 걱정은 "
        "하지 말고 마음 편히 먹어."
    )
    reply = f"{long_first} {COOK}"
    call, _ = make_call([reply], persona="dad")
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert [t for t, _ in call.said] == [long_first]
    assert call._length_capped == 1


def test_no_persona_counts_the_same_reaction_toward_the_two_sentence_cap() -> None:
    """같은 글(REACTION 포함)도 기본 엄마·아빠가 아니면 반응이 그대로 두 문장 상한에 들어간다."""
    reply = f"{REACTION} {COOK}"
    call, _ = make_call([reply], persona=None)
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert [t for t, _ in call.said] == [REACTION, "첫번째로 쌀을 깨끗하게 씻어줘야해."]
    assert call._length_capped == 1


@pytest.mark.parametrize("persona", ["mom", "dad"])
def test_warm_persona_detail_request_ignores_reaction_exemption_and_keeps_four_sentence_cap(
    persona: Literal["mom", "dad"],
) -> None:
    reply = f"{REACTION} {COOK}"
    call, _ = make_call([reply], persona=persona)
    asyncio.run(call._turn("밥하는 법 처음부터 끝까지 자세히 알려줘", 0.0))
    assert [t for t, _ in call.said] == [
        REACTION,
        "첫번째로 쌀을 깨끗하게 씻어줘야해.",
        "두번째로 물의 양을 적당히 맞춰야돼.",
        "세번째로 밥솥에 넣고 취사버튼을 누르면돼.",
    ]
    assert call._length_capped == 0


@pytest.mark.parametrize("persona", ["mom", "dad"])
def test_warm_persona_short_reaction_is_not_synthesized_alone(
    persona: Literal["mom", "dad"],
) -> None:
    """반응(REACTION, 7자)이 혼자 합성돼 뒷말과 끊기지 않고 다음 문장과 묶인다(#278, #281)."""
    reply = f"{REACTION} {COOK}"
    call, read = make_call([reply], persona=persona)
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert read[0] == f"{REACTION} 첫번째로 쌀을 깨끗하게 씻어줘야해."


def test_no_persona_synthesizes_the_short_reaction_alone() -> None:
    reply = f"{REACTION} {COOK}"
    call, read = make_call([reply], persona=None)
    asyncio.run(call._turn("나 오늘 힘들었어", 0.0))
    assert read[0] == REACTION


def test_dad_persona_text_does_not_overlap_with_mom_and_keeps_both_distinct() -> None:
    """엄마 동작·문구가 바뀌지 않았는지(#281) - 두 규칙이 서로 다른 문장이어야 뜻이 있다."""
    assert MOM_TURN_RULE != DAD_TURN_RULE
    assert "차분하게 한다" in DAD_TURN_RULE and "차분하게 한다" not in MOM_TURN_RULE
    assert "다독이고" in MOM_TURN_RULE and "다독이고" not in DAD_TURN_RULE
