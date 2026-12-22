import pytest

from app.calls.service import classify, split_sentences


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
    ("text", "ai_speaking", "recent_ai_text", "expected"),
    [
        # AI가 말하는 중이 아니면 뭐든 받아들인다 - AI의 질문에 답했을 수 있다
        ("응", False, "", "accept"),
        ("어 그래", False, "", "accept"),
        # AI가 말하는 중의 맞장구·추임새는 버린다
        ("응", True, "", "drop"),
        ("어 그래", True, "", "drop"),
        ("그렇구나 맞아", True, "", "drop"),
        # 멈춰 달라는 말은 끼어들기로 본다
        ("엄마 잠깐만", True, "", "stop"),
        ("잠깐", True, "", "stop"),
        ("그만", True, "", "stop"),
        # 스피커로 되돌아온 AI 자신의 목소리(에코)는 버린다
        ("찬물에 삼십 분만 담가 놔", True, "찬물에 삼십 분만 담가 놔", "drop"),
        # 짧은 문장이라도 맞장구·끊기 말·에코가 아니면 버리지 않는다 - "살려줘"를 놓치면 안 된다
        ("살려줘", True, "", "accept"),
        ("아파", True, "", "accept"),
        # 빈 전사는 버린다
        ("", True, "", "drop"),
        ("   ", True, "", "drop"),
    ],
)
def test_classify(text: str, ai_speaking: bool, recent_ai_text: str, expected: str) -> None:
    assert classify(text, ai_speaking=ai_speaking, recent_ai_text=recent_ai_text) == expected


def test_classify_does_not_echo_match_short_unrelated_text() -> None:
    """에코 판정은 6글자 이상일 때만 한다. 짧은 말이 우연히 AI 말의 일부와 겹쳐도 버리지 않는다."""
    assert (
        classify("담가놔", ai_speaking=True, recent_ai_text="찬물에 삼십 분만 담가 놔") == "accept"
    )
