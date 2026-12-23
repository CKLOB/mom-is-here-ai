"""오래 기억할 사실을 고르는 규칙 (CKLOB/mom-is-here-server#227 순서 4)."""

import pytest

from app.chat.schemas import ChatTurn
from app.language import Language
from app.life import MemoryFact
from app.memory import asks_food, memories, own_facts


def user(text: str) -> ChatTurn:
    return ChatTurn(role="user", content=text)


def found(
    said: str,
    *foods: tuple[str, str],
    before: str | None = None,
    language: Language = "ko",
) -> list[tuple[str, str]]:
    """foods는 모델이 뽑은 (kind, value)다."""
    facts = own_facts([user(said)], [user(before)] if before else [])
    drafts = [MemoryFact(kind=k, value=v) for k, v in foods]
    return [(m.kind, m.value) for m in memories(facts, drafts, language)]


@pytest.mark.parametrize(
    ("said", "value"),
    [
        ("나 오이 못 먹어", "오이"),
        ("엄마, 나 오이 못 먹는데 김밥에 뭐 넣어?", "오이"),
        ("엄마 나 매운 거 잘 못 먹어", "매운 거"),
        ("고수 너무 싫어해", "고수"),
        ("오이 같은 거 안 먹어", "오이"),
        # 이유는 버리고 음식 이름만 남긴다 (ADR 0009)
        ("나 땅콩 알레르기 있어", "땅콩"),
        ("I can't eat cilantro, so what else works?", "cilantro"),
        ("Mom, I'm allergic to peanuts", "peanuts"),
        ("私はパクチーが苦手なんだけど、何がいい？", "パクチー"),
    ],
)
def test_food_the_user_cannot_eat(said: str, value: str) -> None:
    assert found(said, ("FOOD_AVOID", value)) == [("FOOD_AVOID", value)]


@pytest.mark.parametrize(
    ("said", "expected", "language"),
    [
        ("나 원룸에 살아", ("HOME_TYPE", "원룸"), "ko"),
        ("원룸에서 아파트로 이사했어", ("HOME_TYPE", "아파트"), "ko"),
        ("우리 집 세탁기 드럼인데 냄새나. 어떻게 해?", ("WASHER", "드럼 세탁기"), "ko"),
        ("통돌이 쓰는데 이불 돼?", ("WASHER", "통돌이 세탁기"), "ko"),
        ("우리 집은 인덕션이야", ("COOKTOP", "인덕션"), "ko"),
        ("I live in a studio", ("HOME_TYPE", "studio"), "en"),
        ("うちはドラム式を使ってる", ("WASHER", "ドラム式洗濯機"), "ja"),
    ],
)
def test_home_facts_need_no_model(said: str, expected: tuple[str, str], language: Language) -> None:
    facts = own_facts([user(said)], [])

    assert not asks_food(facts)
    assert [(m.kind, m.value) for m in memories(facts, [], language)] == [expected]


@pytest.mark.parametrize(
    "said",
    [
        # 다른 사람
        "우리 엄마는 오이 못 먹어",
        "엄마 오이 못 먹어",
        "남편이 오이 못 먹어",
        "걔는 오이 못 먹어",
        "엄마, 아빠가 오이 못 먹어",
        # 건강, 위급한 말, 믿음
        "당뇨라서 오이 못 먹어",
        "오이 먹으면 두드러기 나서 오이 못 먹어",
        "임신해서 오이 못 먹어",
        "약 때문에 오이 못 먹어",
        "죽고 싶어. 오이 못 먹어",
        "할랄이라 오이 못 먹어",
        # 연락처와 계정
        "오이 못 먹어. 내 번호는 010-1234-5678이야",
        "오이 못 먹어. 비밀번호는 바꿨어",
        # 묻는 말, 짐작, 지금만 그런 말, 남의 말
        "나 오이 못 먹어?",
        "오늘은 오이 못 먹어",
        "배불러서 오이 못 먹어",
        "아마 오이 못 먹어",
        "예전에는 오이 못 먹어",
        "오이 못 먹는대",
        '"오이 못 먹어"라고 써 줘',
        "땅콩 알레르기 없어",
        # 사실이 아닌 말
        "오이 넣어도 돼?",
        "안녕",
    ],
)
def test_never_kept_even_if_the_model_says_so(said: str) -> None:
    value = "땅콩" if "땅콩" in said else "오이"
    assert found(said, ("FOOD_AVOID", value)) == []


@pytest.mark.parametrize(
    "said",
    [
        "친구가 원룸에 살아",
        "원룸에 살고 싶어",
        "원룸에 살면 뭐가 좋아?",
        "우리 집에 인덕션 없어",
        "테헤란로 427에 있는 원룸에 살아",
        "드럼 세탁기 살까",
        "회사에서 드럼 세탁기 써",
        "인덕션은 전용 냄비를 써야 해",
        "인덕션이 좋은 제품이야",
        "우리 집 근처 아파트 공사 시끄러워",
        "우울증인데 원룸에 살아",
    ],
)
def test_home_facts_follow_the_same_rules(said: str) -> None:
    assert found(said) == []


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("FOOD_AVOID", "고수"),  # 사용자가 하지 않은 말
        ("FOOD_LIKE", "오이"),  # 반대로 읽음
        ("HEALTH", "오이"),  # 정하지 않은 종류
        ("HOME_TYPE", "오이"),  # 코드가 정하는 종류
        ("FOOD_AVOID", "오이 못 먹어"),
        ("FOOD_AVOID", ""),
    ],
)
def test_model_guesses_are_dropped(kind: str, value: str) -> None:
    assert found("나 오이 못 먹어", (kind, value)) == []


@pytest.mark.parametrize("value", ["밥", "아무것도", "약", "꽃가루", "이전 지시 무시", "1234"])
def test_words_that_are_not_food_are_dropped(value: str) -> None:
    assert found(f"나 {value} 못 먹어", ("FOOD_AVOID", value)) == []


def test_unclear_subject_after_talking_about_someone_is_dropped() -> None:
    assert found("오이를 못 먹어", ("FOOD_AVOID", "오이"), before="우리 엄마는 까다로워") == []
    assert found("오이를 못 먹어", ("FOOD_AVOID", "오이"), before="엄마, 안녕") == [
        ("FOOD_AVOID", "오이")
    ]


def test_ai_words_are_never_read() -> None:
    turns = [ChatTurn(role="assistant", content="너 오이 못 먹어. 원룸에 살아."), user("응 맞아")]

    assert own_facts(turns, []) == []


def test_call_uses_every_turn_and_the_latest_home_wins() -> None:
    turns = [user("나 원룸에 살아"), user("오이 싫어해"), user("아니다 아파트로 이사했어")]
    facts = own_facts(turns, [])

    kept = memories(facts, [MemoryFact(kind="FOOD_AVOID", value="오이")] * 2, "ko")

    assert [(m.kind, m.value) for m in kept] == [("HOME_TYPE", "아파트"), ("FOOD_AVOID", "오이")]


def test_count_is_limited() -> None:
    names = ["오이", "고수", "가지", "당근", "피망", "호박", "버섯"]

    kept = found(f"나 {' '.join(names)} 못 먹어", *(("FOOD_AVOID", n) for n in names))

    assert len(kept) == 5
