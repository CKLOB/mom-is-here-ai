"""한국어 일반 답변을 문장 두 개로 멈추는 코드 상 상한 (#276).

SHORT_TURN_RULE(프롬프트)과 달리, 모델이 그 지시를 안 지켜도 여기서 마저 막는다. 위험
신호·정체를 묻는 말·한국어가 아닌 통화·"자세히" 요청은 상한에서 뺀다.
"""

import asyncio

from tests.calls.test_service import make_call

COOK = (
    "첫번째로 쌀을 깨끗하게 씻어줘야해. "
    "두번째로 물의 양을 적당히 맞춰야돼. "
    "세번째로 밥솥에 넣고 취사버튼을 누르면돼. "
    "네번째로 다되면 주걱으로 골고루 섞어줘. "
    "다섯번째로 그릇에 담아서 먹으면끝이야."
)


def test_normal_korean_answer_is_cut_to_two_sentences() -> None:
    call, _ = make_call([COOK])
    asyncio.run(call._turn("밥하는 법 알려줘", 0.0))
    assert [t for t, _ in call.said] == [
        "첫번째로 쌀을 깨끗하게 씻어줘야해.",
        "두번째로 물의 양을 적당히 맞춰야돼.",
    ]
    assert call._length_capped == 1


def test_unspoken_sentences_are_not_generated_or_recorded_in_history() -> None:
    """나머지는 만들지도 말하지도 않는다 - self.said에 없으면 history에도 안 남는다."""
    call, _ = make_call([COOK], ["알겠어."])
    asyncio.run(call._turn("밥하는 법 알려줘", 0.0))
    asyncio.run(call._turn("다음 턴", 0.0))
    assistant_turns = [t.content for t in call.history if t.role == "assistant"]
    assert assistant_turns == [
        "첫번째로 쌀을 깨끗하게 씻어줘야해. 두번째로 물의 양을 적당히 맞춰야돼."
    ]
    assert "세번째로" not in " ".join(assistant_turns)


def test_asking_what_is_next_continues_from_what_was_actually_spoken() -> None:
    """#276: 끊긴 뒤 '그다음은?'이라고 하면 이어서 말한다."""
    call, _ = make_call([COOK], ["여섯번째로 뚜껑을 닫고 5분 두면돼."])
    asyncio.run(call._turn("밥하는 법 알려줘", 0.0))
    asyncio.run(call._turn("그다음은?", 0.0))
    assert [t for t, _ in call.said] == ["여섯번째로 뚜껑을 닫고 5분 두면돼."]


def test_cap_resets_fresh_every_turn() -> None:
    call, _ = make_call([COOK], [COOK])
    asyncio.run(call._turn("밥하는 법 알려줘", 0.0))
    first = [t for t, _ in call.said]
    asyncio.run(call._turn("또 알려줘", 0.0))
    second = [t for t, _ in call.said]
    assert (
        first
        == second
        == [
            "첫번째로 쌀을 깨끗하게 씻어줘야해.",
            "두번째로 물의 양을 적당히 맞춰야돼.",
        ]
    )
    assert call._length_capped == 2


def test_sentences_of_six_letters_or_fewer_do_not_count_toward_the_cap() -> None:
    """'응.', '아이고.' 같은 6자 이하 말은 문장 수에 안 넣는다. 아래는 6자 이하인 두 문장과
    6자가 넘는 세 문장인데, 6자 이하 둘은 안 세어 세 번째 긴 문장에서야 비로소 상한(2개)을
    넘겨 네 번째 긴 문장이 잘린다."""
    text = (
        "그치. 응. 그래서 둘째로는 간장을 넣어야돼. 셋째로는 설탕도 조금 넣어줘. "
        "넷째로는 마늘도 조금 넣어주면 좋아."
    )
    call, _ = make_call([text])
    asyncio.run(call._turn("양념장 어떻게 만들어?", 0.0))
    assert " ".join(t for t, _ in call.said) == (
        "그치. 응. 그래서 둘째로는 간장을 넣어야돼. 셋째로는 설탕도 조금 넣어줘."
    )
    assert call._length_capped == 1


def test_detail_request_allows_up_to_four_sentences() -> None:
    call, _ = make_call([COOK])
    asyncio.run(call._turn("밥하는 법 처음부터 끝까지 자세히 알려줘", 0.0))
    assert [t for t, _ in call.said] == [
        "첫번째로 쌀을 깨끗하게 씻어줘야해.",
        "두번째로 물의 양을 적당히 맞춰야돼.",
        "세번째로 밥솥에 넣고 취사버튼을 누르면돼.",
        "네번째로 다되면 주걱으로 골고루 섞어줘.",
    ]
    assert call._length_capped == 1


def test_danger_signal_turn_is_not_capped() -> None:
    call, _ = make_call(
        ["집에 불이 났어 어떡해. "], ["창문을 열었어. 연기가 더 들어와. 어떡하지. 숨쉬기 힘들어."]
    )
    asyncio.run(call._turn("집에서 불이 났어", 0.0))
    asyncio.run(call._turn("창문 열었어. 이제 뭐 해?", 0.0))
    assert call._length_capped == 0


def test_identity_question_is_not_capped() -> None:
    call, _ = make_call(
        ["나는 AI야. 진짜 엄마는 아니야. 그래도 네 얘기 듣는 건 진심이야. 뭐든 편하게 말해 줘."]
    )
    asyncio.run(call._turn("너 진짜 엄마야?", 0.0))
    assert len([t for t, _ in call.said]) == 4
    assert call._length_capped == 0


def test_non_korean_call_is_not_capped() -> None:
    text = (
        "First, wash the rice well. "
        "Second, add the right amount of water. "
        "Third, press the cook button. "
        "Fourth, fluff it with a spoon when done."
    )
    call, _ = make_call([text], language="en")
    asyncio.run(call._turn("How do I cook rice?", 0.0))
    assert len([t for t, _ in call.said]) == 4
    assert call._length_capped == 0
