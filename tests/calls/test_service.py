import time

import pytest

from app.calls.service import CHECK_IN, RETRY, intro, is_echo, split_sentences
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
def test_fixed_sentences_pass_answer_guard(language: Language) -> None:
    for sentence in (RETRY[language], CHECK_IN[language]):
        assert not blocked(sentence, language=language)


SPOKEN: dict[Language, str] = {
    "ko": "아이고, 그랬구나. 수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져.",
    "en": "Oh, honey. Just soak the towels in hot water and dry them in the sun.",
    "ja": "そっか。タオルは熱いお湯で煮洗いして、日なたでしっかり乾かすといいよ。",
}


@pytest.mark.parametrize(
    ("language", "heard"),
    [
        ("ko", "아이고 그랬구나 수건은 뜨거운 물에 삶아서 햇볕에 바짝 말리면 냄새가 없어져"),
        ("ko", "뜨거운 물에 삶아서 햇볕에"),
        ("ko", "수건은 뜨거운 물에 살아서 햇볕에 바짝"),  # 한 글자를 잘못 들었다
        ("en", "just soak the towels in hot water"),
        ("en", "Soak the towel in hot water, and dry them"),
        ("ja", "タオルは熱いお湯で煮洗いして"),
        ("ja", "熱いお湯で煮洗いして 日なたで"),
    ],
)
def test_echo_of_whole_or_part_is_detected(language: Language, heard: str) -> None:
    assert is_echo(heard, SPOKEN[language], language)


@pytest.mark.parametrize(
    ("language", "heard"),
    [
        ("ko", "응"),
        ("ko", "수건?"),
        ("ko", "햇볕에 바짝?"),
        ("ko", "수건은 뜨거운 물에 삶아서 말리라고?"),
        ("ko", "수건은 뜨거운 물에 삶아서 왜?"),
        ("ko", "뜨거운 물에 삶아서 햇볕에 바짝 말리면 니트도?"),
        ("ko", "그럼 뜨거운 물에 삶아서 햇볕에 바짝 말리면"),
        ("ko", "수건은 뜨거운 물에 안 삶아서 햇볕에 바짝 말리면"),
        ("en", "Yeah"),
        ("en", "In hot water?"),
        ("en", "Soak the towels in hot water, why?"),
        ("en", "Soak the towels in hot water and what about sweaters"),
        ("ja", "うん"),
        ("ja", "タオル？"),
        ("ja", "タオルは熱いお湯で煮洗いして、ニットも？"),
    ],
)
def test_short_or_new_user_speech_is_not_echo(language: Language, heard: str) -> None:
    assert not is_echo(heard, SPOKEN[language], language)


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_echo_of_fixed_sentences_is_detected(language: Language) -> None:
    said = intro(persona="mom", custom_relation=None, custom_voice=False, language=language)
    for sentence in (RETRY[language], CHECK_IN[language], said):
        assert is_echo(sentence, sentence, language)


def test_echo_check_stays_fast_on_repetitive_speech() -> None:
    """같은 글자가 길게 이어져도 이벤트 루프를 오래 막지 않는다."""
    began = time.perf_counter()
    assert not is_echo("하" * 150 + "호" * 149, "하" * 5000, "ko")
    assert not is_echo("하" * 2000 + "호", "하" * 5000, "ko")
    assert time.perf_counter() - began < 1
