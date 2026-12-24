"""커스텀 페르소나 관계 호칭 6분류 (mom-is-here-server#303, mom-is-here-ai#247)."""

import pytest

from app.calls.relation_persona import (
    FIRST_LINE_KO,
    TONE_KO,
    first_line_ko,
    relation_group_for,
    tone_rule_ko,
)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("엄마", "mom"),
        ("아빠", "dad"),
        ("형", "older_brother"),
        ("오빠", "older_brother"),
        ("큰형", "older_brother"),
        ("형님", "older_brother"),
        ("누나", "older_sister"),
        ("언니", "older_sister"),
        ("할머니", "grandma"),
        ("외할머니", "grandma"),
        ("친할머니", "grandma"),
        ("할아버지", "grandpa"),
        ("외할아버지", "grandpa"),
        ("친할아버지", "grandpa"),
        # 영어
        ("Mom", "mom"),
        ("Dad", "dad"),
        ("Brother", "older_brother"),
        ("bro", "older_brother"),
        ("Sister", "older_sister"),
        ("Grandma", "grandma"),
        ("Grandmother", "grandma"),
        ("Granny", "grandma"),
        ("Grandpa", "grandpa"),
        ("Grandfather", "grandpa"),
        # 일본어
        ("お母さん", "mom"),
        ("お父さん", "dad"),
        ("お兄さん", "older_brother"),
        ("兄", "older_brother"),
        ("お姉さん", "older_sister"),
        ("姉", "older_sister"),
        ("おばあちゃん", "grandma"),
        ("祖母", "grandma"),
        ("おじいちゃん", "grandpa"),
        ("祖父", "grandpa"),
    ],
)
def test_relation_group_for_six_groups(label: str, expected: str) -> None:
    assert relation_group_for(label, "mom") == expected


def test_grandparent_checked_before_parent() -> None:
    """ "할아버지"·"할머니"는 "아버"·"어머니" 계열 낱말을 품고 있어도 조부모로 먼저 본다."""
    assert relation_group_for("할아버지", "mom") == "grandpa"
    assert relation_group_for("할머니", "dad") == "grandma"
    assert relation_group_for("할아버지", "mom") != "dad"
    assert relation_group_for("할머니", "dad") != "mom"


def test_sister_in_law_and_brother_in_law_are_not_older_sibling() -> None:
    """형수(형·오빠의 아내)·형부(누나·언니의 남편)는 형오빠로 잘못 가르지 않는다."""
    assert relation_group_for("형수", "mom") == "mom"
    assert relation_group_for("형부", "mom") == "mom"


def test_unmatched_label_falls_back_to_requested_persona() -> None:
    assert relation_group_for("삼촌", "mom") == "dad"
    assert relation_group_for("이모", "mom") == "mom"
    assert relation_group_for("사장님", "dad") == "dad"
    assert relation_group_for("사장님", "mom") == "mom"


def test_tone_rule_only_for_four_new_groups() -> None:
    for label in ("형", "언니", "할머니", "할아버지"):
        assert tone_rule_ko(label, "mom").strip()
    for label in ("엄마", "아빠", "삼촌"):
        assert tone_rule_ko(label, "mom") == ""


def test_first_line_only_for_four_new_groups() -> None:
    for label in ("오빠", "누나", "할머니", "할아버지"):
        assert first_line_ko(label, "mom", "morning") is not None
    for label in ("엄마", "아빠", "이모"):
        assert first_line_ko(label, "mom", "morning") is None


def test_every_new_group_has_all_four_time_slots() -> None:
    for group, lines in FIRST_LINE_KO.items():
        assert set(lines) == {"morning", "day", "evening", "night"}, group


def test_every_tone_rule_names_itself_as_role_not_dialogue() -> None:
    """[역할] 머리말을 쓰고, 안전 규칙이 말투보다 먼저라는 말을 담는다."""
    for tone in TONE_KO.values():
        assert tone.startswith("[역할]")
        assert "안전 규칙" in tone
