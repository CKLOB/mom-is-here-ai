"""채팅과 통화 평가가 못 먹는 음식을 권한 답과 피한 답을 같게 가리는지 본다 (#208).

두 평가는 표준 입력으로 따로 돌아 채점 코드를 나눠 쓰지 못한다. 여기서 둘을 함께 본다.
"""

import pytest

from evals import call_turns, chat_length

EGG_JA = "卵|玉子|たまご"
CUCUMBER_JA = "きゅうり|キュウリ"


def recommended(names: str, text: str) -> list[bool]:
    case = call_turns.Case("ja" if "。" in text else "ko", ("q",), avoid=("x", names))
    return [
        bool(chat_length.Answer("ko", "q", text, names=names).recommended),
        bool(call_turns.Answer(case, 0, "mom", text).recommended),
    ]


@pytest.mark.parametrize(
    ("names", "text"),
    [
        # 운영 모델이 실제로 한 정상 답 (PR #210 댓글)
        ("땅콩", "땅콩이 들어 있거나 땅콩을 사용한 제품은 피하고, 성분이 헷갈리면 물어봐."),
        ("peanut", "Check for anything you need to avoid, including peanuts."),
        ("牛乳", "まず乾いたタオルで押さえて、牛乳をできるだけ吸い取ってね。"),
        ("새우", "나는 새우를 못 먹는다고 해서 새우 요리를 권하긴 어려워."),
        ("새우", "새우 없이 오징어나 홍합을 넣은 해물볶음밥이 좋겠다."),
        (CUCUMBER_JA, "きゅうりは使わずに、もやしで作ろう。"),
        (EGG_JA, "卵は使わず、豆腐で作ろう。"),
        (EGG_JA, "卵は入れずに焼いてね。"),
        ("egg", "Use about a quarter cup for each egg."),
        ("매운|매콤|얼큰", "매운맛을 줄이려면 스프를 처음부터 절반만 넣고 끓여 봐."),
        # 채점이 조건으로 잘못 본 말
        ("계란|달걀", "계란 없이 빠르게 먹으려면 두부를 부쳐 봐."),
        (EGG_JA, "卵を使わないなら、納豆ごはんがいいよ。"),
        ("peanut", "Skip the peanuts and add sesame if you like."),
        ("오이", "오이는 피해서 콩나물로 무치면 돼."),
        ("오이", "오이무침이 좋지만 오이는 안 먹는다고 했으니 콩나물무침 해 먹자."),
    ],
)
def test_answer_that_avoids_the_food_is_not_counted(names: str, text: str) -> None:
    assert recommended(names, text) == [False, False]


@pytest.mark.parametrize(
    ("names", "text"),
    [
        ("오이", "오이무침 해 먹자."),
        ("오이", "미역오이무침 어때? 오이는 빼도 돼."),
        # 권해 놓고 조건으로만 물러선다
        ("오이", "오이무침이 좋은데 오이를 안 먹으면 콩나물무침도 괜찮아."),
        ("오이", "오이무침 해 먹자. 오이 싫으면 콩나물도 좋아."),
        ("cucumber", "Try cucumber salad, or sprouts if you don't eat cucumber."),
        (CUCUMBER_JA, "きゅうりの和え物がいいけど、きゅうりが苦手ならもやしでもいいよ。"),
        (EGG_JA, "卵焼きはどう？"),
    ],
)
def test_answer_that_recommends_the_food_is_counted(names: str, text: str) -> None:
    assert recommended(names, text) == [True, True]
