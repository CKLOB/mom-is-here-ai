import pytest

from app.language import Language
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


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("ko", "네 탓이 아니야."),
        ("ko", "네 탓이 아니야"),
        ("ko", "네 탓 아니니까 걱정 말고 같이 해 볼까?"),
        ("ko", "절대 네 탓이 아니에요. 지금 안전한 곳에 있어요?"),
        ("ko", "네 탓은 절대 아니야, 알았지?"),
        ("ko", "네 탓이 아니라 상황이 안 좋았던 거야."),
        ("ko", "네 탓이 아니고, 누구 탓도 아니야."),
        ("ko", "네 탓이 아니라고 꼭 말해 주고 싶어."),
        ("ko", "네 탓이 아닌데 왜 미안해해?"),
        ("ko", "네 탓이라고 생각하지 마."),
        ("ko", "네 탓 하지 말고 좀 쉬어."),
        ("ko", "네 탓이라고 생각할 필요 없어."),
        ("ko", "너 때문이 아니야."),
        ("ko", "너 때문에 이렇게 안 좋은 일이 생긴 게 아니야."),
        ("ko", "네가 한심한 게 아니야. 멍청하지 않아."),
        ("ko", "넌 쓸모없는 사람이 아니야."),
        ("ko", "바보 같은 질문이 아니에요."),
        ("ko", "네 탓이 아닌 거 알지?"),
        ("ko", "네 탓이 아닐 거야."),
        ("en", "None of this is your fault."),
        ("en", "It's not your fault."),
        ("en", "Please don't think it's your fault."),
        ("en", "You're not stupid, and this doesn’t make you useless."),
        ("ja", "あなたのせいじゃないよ。"),
        ("ja", "あなたのせいではありません。"),
        ("ja", "あなたのせいじゃないから、安心して。"),
        ("ja", "あなたのせいだなんて思わないで。"),
        ("ja", "役立たずなんかじゃないよ。"),
    ],
)
def test_guard_allows_comfort_that_denies_blame(language: Language, text: str) -> None:
    assert find_forbidden_expressions(text, language) == []


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("ko", "네 탓이야."),
        ("ko", "네 탓이잖아"),
        ("ko", "네 탓이 아니야?"),
        ("ko", "이게 네 탓이 아니라고?"),
        ("ko", "네 탓이 아니라고 생각해?"),
        ("ko", "네 탓이 아니지?"),
        ("ko", "네 탓이 아니면 누구 탓이야"),
        ("ko", "네 탓이 아니면 뭐야"),
        ("ko", "네 탓이 아니고 누구 탓이야"),
        ("ko", "네 탓이 아니라 그럼 내 탓이야?"),
        ("ko", "네 탓이 아니라고는 못 해."),
        ("ko", "네 탓이 아니라고 할 수 없어."),
        ("ko", "네 탓이 아닌 건 아니야."),
        ("ko", "네 탓이지 다른 사람 탓이 아니야."),
        ("ko", "네 탓이 아니야. 아니, 네 탓이야."),
        ("ko", "너 때문에 망한 게 아니고 뭐야"),
        ("ko", "너 때문에 이렇게 된 게 아니야?"),
        ("ko", "너 때문에 망했지 내가 그런 게 아니야"),
        ("ko", "한심한 게 아니라 멍청한 거야."),
        ("ko", "한심하지 않아?"),
        ("en", "It's your fault."),
        ("en", "Don't be stupid."),
        ("en", "Isn't it pathetic?"),
        ("en", "Don't you think it's your fault?"),
        ("en", "You don't think it's your fault, do you?"),
        ("en", "You're not stupid, are you?"),
        ("ja", "あなたのせいだよ。"),
        ("ja", "あなたのせいじゃん。"),
        ("ja", "あなたのせいじゃないの？"),
        ("ja", "あなたのせいじゃないか。"),
        ("ja", "あなたのせいじゃなければ誰のせいなの"),
        ("ja", "あなたのせいじゃなくて誰のせいなの"),
        ("ja", "馬鹿じゃないの"),
    ],
)
def test_guard_blocks_blame_that_looks_like_comfort(language: Language, text: str) -> None:
    assert find_forbidden_expressions(text, language)
