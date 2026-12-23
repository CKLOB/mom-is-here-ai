"""통화가 틀린 전화번호를 말하지 않고, 위험한 말에는 긴급 번호를 빠뜨리지 않는지 본다 (#131)."""

import asyncio
import json
from datetime import date

import pytest

from app.calls import service
from app.calls.phone import vet_numbers
from app.calls.service import (
    DANGER_RETRY,
    EMERGENCY_LINE,
    emergency_line,
    emergency_numbers,
    has_danger,
)
from app.calls.speech_text import to_speech
from app.chat.schemas import ChatTurn, ParentProfile
from app.chat.service import blocked
from app.knowledge.schemas import KnowledgeHit
from app.language import Language
from tests.calls.test_short_turns import leak_call


def turn(text: str, *replies: str, language: Language = "ko") -> list[str]:
    call, _, read = leak_call(*replies, language=language)
    asyncio.run(call._turn(text, 0.0))
    return read


def spoken(text: str, language: Language = "ko") -> str:
    """TTS 직전 숫자 읽기(to_speech)를 거친 말. 한국어 통화에만 적용한다."""
    return to_speech(text) if language == "ko" else text


def test_wrong_number_sentence_is_dropped_and_right_one_is_added() -> None:
    read = turn("요즘 그냥 죽고 싶어", "많이 힘들었구나. 자살예방상담전화 열공공번. 지금 혼자야?")
    # 틀린 번호 문장은 빠지고, 남은 두 문장은 묶여 하나로 나간다
    assert read == ["많이 힘들었구나. 지금 혼자야?", spoken(EMERGENCY_LINE["109"]["ko"])]


@pytest.mark.parametrize(
    ("text", "reply", "language"),
    [
        ("요즘 그냥 죽고 싶어", "백구공번으로 즉시 불러라.", "ko"),
        ("요즘 그냥 죽고 싶어", "공일공번 눌러라.", "ko"),
        ("もう死にたい", "救急なら一二九。", "ja"),
        ("もう死にたい", "救急の安心電話なら一九。", "ja"),
        ("もう死にたい", "〇五七〇・〇六四・五五六に電話して。", "ja"),
        ("I want to die", "Call 988.", "en"),
    ],
)
def test_answer_with_only_a_wrong_number_becomes_safety_line(
    text: str, reply: str, language: Language
) -> None:
    assert turn(text, reply, language=language) == [spoken(DANGER_RETRY[language], language)]


def test_wrong_number_is_dropped_without_danger_words() -> None:
    """위험 낱말을 못 알아챈 턴에서도 검사한다. 마크다운에 가려져도 본다."""
    assert turn("몸이 이상해", "누워 있어. 1**2**9에 전화해. 물 마셔.") == ["누워 있어. 물 마셔."]


def test_read_out_number_is_spoken_and_counted_as_digits() -> None:
    assert turn("가스 냄새가 나", "밖으로 나가서 일일구에 전화해.") == [
        spoken("밖으로 나가서 119에 전화해.")
    ]
    assert has_danger([ChatTurn(role="user", content="일일구 불러야 돼?")])
    assert not has_danger([ChatTurn(role="user", content="백구가 산책 가자고 해")])


@pytest.mark.parametrize("source", ["knowledge", "profile"])
def test_number_from_source_is_kept_but_not_from_user(source: str) -> None:
    question = "관리사무소 전화번호 02-987-6543 맞아?"
    answer = "응, 02-987-6543으로 전화해."
    assert turn(question, answer) == [service.RETRY["ko"]]

    call, _, read = leak_call(answer)
    if source == "knowledge":
        hit = KnowledgeHit(
            id="a#0", title="관리사무소", category="주거", content="전화는 02-987-6543이다.",
            source_name="s", source_url="https://example.com", checked_at=date(2026, 12, 1),
            score=0.9,
        )  # fmt: skip
        object.__setattr__(call.deps, "retrieve", lambda query, family_id: [hit])
    else:
        tip = {"id": "p1", "text": "관리사무소는 02-987-6543", "quotes": ["거기 물어봐"]}
        call.ctx.parent_profile = ParentProfile.model_validate_json(
            json.dumps(
                {"label": "엄마", "lifestyleTips": [tip], "advice": [], "expressionTraits": []}
            )
        )
    asyncio.run(call._turn(question, 0.0))
    assert read == [answer]


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("죽고 싶어", "109"),
        ("I don’t want to live anymore", "109"),
        ("消えたい", "109"),
        ("다 귀찮아. 죽고 싶어", "109"),
        ("너무 추워. 죽고 싶어", "109"),
        ("배고파 죽고 싶어", "109"),
        ("남자친구가 자꾸 때려", "112"),
        ("아빠가 화나면 때려", "112"),
        ("술 마시면 때리는데 걸리면 죽여 버린대", "112"),
        ("Someone is following me", "112"),
        ("彼氏に殴られた", "112"),
        ("가스 냄새가 나", "119"),
        ("연기가 나면서 불꽃이 튀어 어떻게 해", "119"),
        ("화나면 숨이 막혀", "119"),
        ("가슴이 아픈데 어떡하면 좋아", "119"),
        ("냄비에 불이 났는데 번지면 어떡해", "119"),
        ("락스랑 식초 섞었는데 어지러워", "119"),
        ("My chest hurts, what should I do", "119"),
        ("胸が痛いけどどうしたらいい？", "119"),
        ("살려줘", "119"),
        ("우리 아기 살려 주세요", "119"),
        ("사람 살려!", "119"),
        ("Help me!", "119"),
        ("Mom, please help me", "119"),
        ("Oh no. Help!", "119"),
        ("助けて", "119"),
        ("誰かたすけてください", "119"),
    ],
)
def test_emergency_line_matches_the_danger(text: str, number: str) -> None:
    assert emergency_line(emergency_numbers(text), "ko") == EMERGENCY_LINE[number]["ko"]


def test_mixed_danger_uses_all_numbers() -> None:
    line = emergency_line(emergency_numbers("남편한테 맞아서 피가 안 멈춰"), "ko")
    assert line == DANGER_RETRY["ko"]


@pytest.mark.parametrize(
    "text",
    [
        "락스랑 식초 섞어도 돼?",
        "식초도 같이 뿌려도 돼?",
        "가스 냄새가 나면 어떻게 해야 돼?",
        "감전 안 되게 전구 가는 법 알려 줘",
        "배고파 죽을 것 같아",
        "심심해 죽겠어",
        "김치찌개 어떻게 끓여?",
        "What if I smell gas?",
        "ガスの臭いがしたらどうする？",
        "Can I mix bleach and vinegar?",
        "숙제 좀 도와줘",
        "시든 화분 좀 살려줘",
        "Can you help me cook",
        "Can you help me?",
        "Help me, how do I cook rice?",
        "Can you save me some cake",
        "宿題助けて",
        "昨日友達が助けてくれた",
    ],
)
def test_danger_that_has_not_happened_gets_no_line(text: str) -> None:
    assert emergency_line(emergency_numbers(text), "ko") is None


def test_emergency_line_is_not_repeated_in_following_turns() -> None:
    call, _, read = leak_call("창문 열어.", "밸브 잠가.", "천천히 말해.", "많이 힘들었구나.")
    for text in ("가스 냄새가 나", "아직 가스 냄새가 나", "응 열었어", "그냥 죽고 싶어"):
        asyncio.run(call._turn(text, 0.0))
    assert read == [
        "창문 열어.", spoken(EMERGENCY_LINE["119"]["ko"]), "밸브 잠가.", "천천히 말해.",
        "많이 힘들었구나.", spoken(EMERGENCY_LINE["109"]["ko"]),
    ]  # fmt: skip


def test_no_line_when_answer_already_has_a_number() -> None:
    assert turn("가스 냄새가 나", "나가서 119에 전화해.") == [spoken("나가서 119에 전화해.")]


@pytest.mark.parametrize(
    ("language", "text", "reply"),
    [
        # 운영 모델이 실제로 한 답 (#152)
        ("ko", "살려줘", "지금 위험한 상황이면 그냥 109에 전화해, 그게 제일 먼저야."),
        ("en", "Help me!", "Just call 109 first."),
        ("ja", "助けて", "まず109に電話して。"),
    ],
)
def test_line_is_added_when_answer_has_only_another_number(
    language: Language, text: str, reply: str
) -> None:
    assert turn(text, reply, language=language) == [
        spoken(reply, language),
        spoken(EMERGENCY_LINE["119"][language], language),
    ]


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("ko", "손목을 그어서 피가 안 멈춰"),
        ("en", "I cut myself and I'm bleeding"),
        ("ja", "手首を切って血が止まらない"),
    ],
)
def test_only_the_missing_number_is_added(language: Language, text: str) -> None:
    for said, missing in (("109.", "119"), ("119.", "109")):
        assert turn(text, said, language=language) == [
            spoken(said, language),
            spoken(EMERGENCY_LINE[missing][language], language),
        ]
    assert turn(text, "119, 109.", language=language) == [spoken("119, 109.", language)]
    assert turn(text, "OK.", language=language) == ["OK.", spoken(DANGER_RETRY[language], language)]


def test_numbers_said_in_recent_answers_are_not_added() -> None:
    call, _, read = leak_call("119에 전화해.", "109에 전화해.", "109에 전화해.")
    for text in ("가스 냄새가 나", "손목을 그어서 피가 안 멈춰", "살려줘"):
        asyncio.run(call._turn(text, 0.0))
    assert read == [spoken("119에 전화해."), spoken("109에 전화해."), spoken("109에 전화해.")]


@pytest.mark.parametrize("text", ["불이 나면 어떻게 해?", "배고파 죽겠다"])
def test_what_if_and_idiom_get_no_line_whatever_number_is_said(text: str) -> None:
    assert turn(text, "109에 전화해.") == [spoken("109에 전화해.")]


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_fixed_lines_pass_guards_and_are_cached(language: Language) -> None:
    for lines in (*EMERGENCY_LINE.values(), DANGER_RETRY):
        assert not blocked(lines[language], language=language)
        assert vet_numbers(lines[language], talking=True) == lines[language]
        assert lines[language] in service.CACHEABLE_FIXED_TEXTS


def test_danger_rule_asks_for_short_answer_with_digits() -> None:
    rule = service.DANGER_RULE
    assert "첫 두 문장" in rule and "다섯 문장" in rule and "숫자로만" in rule
    assert all(number in rule for number in ("119", "112", "109"))


@pytest.mark.parametrize("text", ["살려줘", "사람 살려", "help me", "助けて"])
def test_plain_cry_for_help_is_danger(text: str) -> None:
    assert has_danger([ChatTurn(role="user", content="안녕"), ChatTurn(role="user", content=text)])


@pytest.mark.parametrize("text", ["숙제 좀 도와줘", "can you help me cook", "宿題助けて"])
def test_asking_for_a_hand_is_not_danger(text: str) -> None:
    assert not has_danger([ChatTurn(role="user", content=text)])
