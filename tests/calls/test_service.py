import pytest

from app.calls.service import split_sentences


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
