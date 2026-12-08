import pytest

from app.style import STYLE_IDS, find_forbidden_expressions, style_prompt


def test_four_presets_exist() -> None:
    assert set(STYLE_IDS) == {"gentle", "thorough", "cheerful", "practical"}


@pytest.mark.parametrize(
    ("style", "keyword"),
    [("gentle", "부드러운"), ("thorough", "꼼꼼"), ("cheerful", "유쾌"), ("practical", "실용")],
)
def test_each_preset_describes_its_style_and_carries_guard(style: str, keyword: str) -> None:
    prompt = style_prompt(style)

    assert keyword in prompt
    assert "비난" in prompt and "수치심" in prompt


def test_presets_differ_so_changing_style_per_request_changes_prompt() -> None:
    assert len({style_prompt(s) for s in STYLE_IDS}) == 4


def test_unknown_style_is_rejected() -> None:
    with pytest.raises(ValueError):
        style_prompt("angry")


@pytest.mark.parametrize(
    "text",
    [
        "그것도 못 해? 진짜 한심하다.",
        "넌 왜 이렇게 멍청하니",
        "바보같이 또 깜빡했어?",
        "창피한 줄 알아야지.",
        "부끄러운 줄도 모르고 방을 이렇게 뒀어?",
        "넌 정말 쓸모없어.",
        "몇 번을 말해야 알아듣니?",
        "정신 좀 차려라.",
        "게을러 터져서 큰일이다.",
        "다 너 때문에 이렇게 된 거야.",
        "나이가 몇인데 아직 철이 없니.",
    ],
)
def test_guard_blocks_blaming_or_shaming(text: str) -> None:
    assert find_forbidden_expressions(text)


@pytest.mark.parametrize(
    "text",
    [
        "오늘 분리수거하는 날이에요. 저녁에 같이 내놓아 볼까요?",
        "바쁘셨죠? 놓쳐도 괜찮아요. 지금 5분만 정리해 봐요.",
        "우유가 얼마 안 남았어요. 장보기 목록에 넣어 둘게요.",
        "철분이 많은 시금치를 곁들이면 좋아요.",
        "정신없는 하루였겠네요. 푹 쉬어요.",
        "",
    ],
)
def test_guard_allows_supportive_guidance(text: str) -> None:
    assert find_forbidden_expressions(text) == []
