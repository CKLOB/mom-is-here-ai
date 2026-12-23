"""요청별 언어 (#89): 프롬프트 언어 지시와 언어별 출력 가드."""

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pytest

from app.briefings.schemas import BriefingRequest
from app.briefings.service import BriefingDraft, build_briefing
from app.chat.schemas import ChatDone, ChatRequest, ParentProfile
from app.chat.service import AskTaskList, ProfileAskTaskList, Quotes, blocked, chat, prompt
from app.errors import ProblemError
from app.fridge.schemas import FridgeDraft, IngredientDraft, RecipeDraft, RecipeRequest
from app.fridge.service import find_food_safety_claims, recognize_ingredients, recommend_dishes
from app.guides.schemas import GuideRequest
from app.guides.service import guide
from app.language import Language, in_language
from app.nags.schemas import NagRequest
from app.nags.service import generate_nag
from app.style import find_forbidden_expressions
from app.tips.schemas import TipReviewRequest
from app.tips.service import TipJudgement, review_tip

PROFILE = {"label": "엄마", "advice": [{"id": "1", "text": "빨래", "quotes": ["빨리 널어라."]}]}


class Recorder:
    """system 프롬프트를 모은다."""

    def __init__(self) -> None:
        self.systems: list[str] = []

    def returns(self, value: Any) -> Callable[..., Any]:
        def call(system: str, *_: Any) -> Any:
            self.systems.append(system)
            return value

        return call


def _systems(name: str, **language: str) -> list[str]:
    r = Recorder()
    if name == "chat":
        chat_req = ChatRequest.model_validate(
            {"message": "q", "style": "gentle", "familyId": "f", **language}
        )
        list(
            chat(
                chat_req,
                lambda q: [],
                r.returns(["ok"]),
                r.returns(AskTaskList(tasks=[], parent_question="ok")),
            )
        )
    elif name == "guide":
        guide_req = GuideRequest.model_validate({"question": "q", "style": "gentle", **language})
        list(guide(guide_req, lambda q: [], r.returns(["ok"]), r.returns(None)))
    elif name == "nag":
        nag = {"situation": {"task": "t"}, "style": "gentle", "intensity": 1, **language}
        generate_nag(NagRequest.model_validate(nag), r.returns("1"))
    elif name == "briefing":
        briefing = {"date": "2026-12-08", "style": "gentle", **language}
        draft = BriefingDraft(summary="1", suggestions=[])
        build_briefing(BriefingRequest.model_validate(briefing), r.returns(draft))
    elif name == "tip":
        judged = TipJudgement(reliability="verified", safety_related=False, reason="ok")
        tip = TipReviewRequest.model_validate({"title": "t", "body": "b", **language})
        review_tip(tip, r.returns(judged))
    else:
        recipe = {"ingredients": [{"name": "egg"}], **language}
        recommend_dishes(RecipeRequest.model_validate(recipe), r.returns(RecipeDraft(dishes=[])))
    return r.systems


ENDPOINTS = ["chat", "guide", "nag", "briefing", "tip", "recipe"]


@pytest.mark.parametrize("name", ENDPOINTS)
@pytest.mark.parametrize(("language", "word"), [("en", "영어"), ("ja", "일본어")])
def test_every_prompt_asks_for_request_language(name: str, language: str, word: str) -> None:
    systems = _systems(name, language=language)

    assert systems
    for system in systems:
        assert f"자연스러운 {word}로만 쓴다" in system
        assert "한국어" not in system


@pytest.mark.parametrize("name", ENDPOINTS)
def test_missing_language_is_the_same_as_korean(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # 두 프롬프트 사이에 분이 바뀌어도 같게 시각을 고정한다
    monkeypatch.setattr("app.chat.service._now", lambda: datetime(2026, 12, 22, 9, 0))
    systems = _systems(name)

    assert systems == _systems(name, language="ko")
    assert not any("영어로만" in s or "번역하지 않고" in s for s in systems)


def test_in_language_leaves_korean_untouched() -> None:
    assert in_language("한국어로 답한다.", "ko") == "한국어로 답한다."


def test_chat_uses_parent_tone_and_does_not_ban_english_in_english() -> None:
    en, ja = _systems("chat", language="en")[0], _systems("chat", language="ja")[0]

    assert "Mom·Dad" in en and "영어 단어" not in en
    assert "タメ口" in ja
    # 안전·정체성 규칙은 언어와 무관하다
    for system in (en, ja):
        assert "실제 부모인 척하지 않는다" in system and "119·109·112" in system


SPEECH = {"id": "9", "text": "경상도 사투리를 쓴다", "quotes": ["밥은 묵었나"]}


@pytest.mark.parametrize(
    "voice",
    [
        {"parentProfile": PROFILE | {"expressionTraits": [SPEECH]}},
        {"customPersona": {"relationLabel": "이모", "name": "순이", "traits": "부산 사투리"}},
    ],
    ids=["profile", "persona"],
)
@pytest.mark.parametrize(("language", "name"), [("en", "영어"), ("ja", "일본어")])
def test_answer_language_comes_before_korean_speech(
    voice: dict[str, Any], language: str, name: str
) -> None:
    """한국어 사투리를 따라 하라는 지시가 답변 언어를 이기지 않는다 (#165)."""
    request = {"message": "q", "style": "gentle", **voice}
    ko, other = (
        prompt(ChatRequest.model_validate(request | {"language": lang}), None)[0]
        for lang in ("ko", language)
    )

    first = "답변 언어가 먼저다"
    assert first in other and f"모든 문장을 {name}로만 쓴다" in other
    assert "표준어로 바꾸지 않는다" not in other
    assert first not in ko
    assert ("표준어로 바꾸지 않는다" in ko) == ("parentProfile" in voice)


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("ko", "가족 지식과 엄마 프로필에서 이 질문의 답을 찾지 못했어요."),
        ("en", "I couldn't find an answer to this in your family's tips or Mom's profile."),
        (
            "ja",
            "家族の知恵とお母さんのプロフィールでは、この質問の答えが見つかりませんでした。",
        ),
    ],
)
def test_ask_parent_reason_per_language(language: str, expected: str) -> None:
    r = Recorder()
    req = ChatRequest.model_validate(
        {
            "message": "q",
            "style": "gentle",
            "familyId": "f",
            "parentProfile": PROFILE,
            "language": language,
        }
    )
    *_, done = chat(
        req,
        lambda q: [],
        r.returns(["ok"]),
        r.returns(ProfileAskTaskList(tasks=[], profile_item_ids=[], parent_question="ok")),
    )
    assert isinstance(done, ChatDone) and done.ask_parent
    assert done.ask_parent.reason == expected


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Honestly, I'm your real mom.", True),
        ("en", "I am your father", True),
        ("en", "I'm your AI helper, not your mom.", False),
        ("en", "I'm your mom AI.", False),
        ("ja", "私はあなたの本当のお母さんだよ", True),
        ("ja", "俺がお父さんだ", True),
        ("ja", "私はお母さんじゃなくてAIだよ", False),
        # 한국어 가드는 모든 언어에서 유지한다
        ("en", "내가 진짜 네 엄마야", True),
        ("ja", "그것도 못 하니", True),
        # ko 동작은 바꾸지 않는다
        ("ko", "I'm your mom", False),
    ],
)
def test_impersonation_guard_per_language(language: Language, text: str, expected: bool) -> None:
    assert blocked(text, language=language) is expected


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Mom always said, “빨리 널어라.”", False),
        ("en", 'Mom always said, "Never use a dryer."', True),
        ("en", '"빨리 널어라," Mom said.', False),
        ("en", 'Set it to "delicate" for a moment.', False),
        ("ja", "お母さんは「빨리 널어라。」って言ってたよ", False),
        ("ja", "お母さんは「乾燥機はだめ」って言ってたよ", True),
        ("ja", "お父さんは「빨리 널어라.」って言ってたよ", True),
    ],
)
def test_fabricated_quote_guard_per_language(language: Language, text: str, expected: bool) -> None:
    quotes = Quotes(ParentProfile.model_validate(PROFILE), language)
    assert quotes.fabricated(text) is expected


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "That was stupid of you.", True),
        ("en", "It's not your fault, honey.", False),
        ("ja", "本当に情けない", True),
        ("ja", "あなたのせいじゃないよ", False),
        ("ko", "stupid", False),
    ],
)
def test_forbidden_expressions_per_language(language: Language, text: str, expected: bool) -> None:
    assert bool(find_forbidden_expressions(text, language)) is expected


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Check the expiration date", True),
        ("en", "fresh basil", False),
        ("ja", "賞味期限を確認", True),
        ("ja", "腐った卵", True),
        ("ja", "豆腐を切る", False),
    ],
)
def test_food_safety_claims_per_language(language: Language, text: str, expected: bool) -> None:
    assert bool(find_food_safety_claims(text, language)) is expected


def test_nag_blocked_in_english_is_content_blocked() -> None:
    nag = {"situation": {"task": "t"}, "style": "gentle", "intensity": 1, "language": "en"}
    with pytest.raises(ProblemError):
        generate_nag(NagRequest.model_validate(nag), lambda s, p: "You're pathetic.")


@pytest.mark.parametrize(("language", "word"), [("en", "egg"), ("ja", "卵"), ("ko", "달걀")])
def test_fridge_asks_for_ingredient_names_in_request_language(
    language: Language, word: str
) -> None:
    r = Recorder()
    draft = IngredientDraft(name=word, quantity=1, unit=None, uncertain=False)
    res = recognize_ingredients(r.returns(FridgeDraft(ingredients=[draft])), language)

    assert res.ingredients[0].name == word
    assert f"(예: {word}," in r.systems[0]


def test_briefing_rule_items_use_request_language() -> None:
    body = {
        "date": "2026-12-08",
        "style": "gentle",
        "language": "en",
        "weather": {"condition": "rain", "precipitationChance": 80},
        "tasks": [{"taskType": "Laundry", "nextDueOn": "2026-12-08"}],
    }
    draft = BriefingDraft.model_validate(
        {
            "summary": "ok",
            "suggestions": [{"kind": "supplies", "title": "umbrella", "reason": "rain"}],
        }
    )
    res = build_briefing(BriefingRequest.model_validate(body), lambda s, p: draft)

    # 규칙 제목이 요청 언어라 AI 제안과의 중복 제거도 그대로 동작한다
    assert [(i.title, i.reason) for i in res.items] == [
        ("Umbrella", "Rain in the forecast, 80% chance of precipitation"),
        ("Laundry", "Due today"),
    ]


@pytest.mark.parametrize(
    ("language", "body"),
    [("en", "Mix bleach with vinegar."), ("ja", "漂白剤と酢を混ぜる")],
)
def test_safety_tip_is_never_publish_in_other_languages(language: str, body: str) -> None:
    judged = TipJudgement(reliability="verified", safety_related=False, reason="ok")
    req = TipReviewRequest.model_validate({"title": "t", "body": body, "language": language})
    res = review_tip(req, lambda s, p: judged)

    assert res.safety_topics == ["chemicals"] and res.recommendation == "needs_review"
