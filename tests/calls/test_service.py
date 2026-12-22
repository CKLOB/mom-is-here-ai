import pytest

from app.calls.service import RETRY, intro, split_sentences
from app.chat.service import blocked
from app.language import Language


@pytest.mark.parametrize(
    ("text", "done", "rest"),
    [
        ("수건은 삶아요. 그다음 말려요", ["수건은 삶아요."], "그다음 말려요"),
        ("정말요?! 네~ 좋아요\n다음", ["정말요?!", "네~", "좋아요"], "다음"),
        # 숫자 소수점과 문장 끝 공백 없는 마침표는 자르지 않는다
        ("3.5컵 넣어요.", [], "3.5컵 넣어요."),
        # 번호 목록 머리("1. ")에서 자르지 않는다
        ("1. 라벨을 확인해요. 다음", ["1. 라벨을 확인해요."], "다음"),
        # 인용 안의 문장 끝에서 자르지 않는다: 부모 인용 가드가 인용 전체를 한 문장에서 본다
        (
            '엄마가 "빨리 널어. 냄새 나." 하셨어요. 끝',
            ['엄마가 "빨리 널어. 냄새 나." 하셨어요.'],
            "끝",
        ),
        ("「먼저 헹궈. 그리고 짜.」 라고요. 네", ["「먼저 헹궈. 그리고 짜.」 라고요."], "네"),
    ],
)
def test_split_sentences(text: str, done: list[str], rest: str) -> None:
    assert split_sentences(text) == (done, rest)


@pytest.mark.parametrize(
    ("text", "done", "rest"),
    [
        ("タオルは煮洗いしてね。そのあと干して", ["タオルは煮洗いしてね。"], "そのあと干して"),
        # 부호가 더 이어질 수 있으므로 다음 글자가 올 때까지 자르지 않는다
        ("本当?!うん。", ["本当?!"], "うん。"),
        (
            "お母さんは「早く干して。臭うよ。」って。次",
            ["お母さんは「早く干して。臭うよ。」って。"],
            "次",
        ),
    ],
)
def test_split_japanese_sentences_without_spaces(text: str, done: list[str], rest: str) -> None:
    assert split_sentences(text, "ja") == (done, rest)


@pytest.mark.parametrize(
    ("language", "persona", "expected"),
    [
        ("ko", "mom", "AI 통화라는 것만 짧게 알려줄게. 여보세요? 엄마야!"),
        ("en", "mom", "Quick heads-up, this is an AI call. Hello? It's Mom!"),
        (
            "ja",
            "dad",
            "AIとの通話だってことだけ、先に伝えておくね。もしもし？お父さんだよ！",
        ),
    ],
)
def test_intro_is_fixed_per_language(language: Language, persona: str, expected: str) -> None:
    said = intro(persona=persona, custom_relation=None, custom_voice=False, language=language)
    assert said == expected


@pytest.mark.parametrize(
    ("language", "word"), [("ko", "합성"), ("en", "synthetic"), ("ja", "合成")]
)
def test_intro_always_discloses_ai_and_synthetic_voice(language: Language, word: str) -> None:
    for relation in (None, "엄마", "할머니"):
        said = intro(persona=None, custom_relation=relation, custom_voice=True, language=language)
        assert "AI" in said and word in said


def test_intro_translates_contract_label_but_keeps_custom_relation() -> None:
    def said(relation: str) -> str:
        return intro(persona=None, custom_relation=relation, custom_voice=False, language="en")

    assert "It's Dad!" in said("아빠")
    assert "It's Grandma!" in said("Grandma")


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_retry_sentence_passes_answer_guard(language: Language) -> None:
    assert not blocked(RETRY[language], language=language)
