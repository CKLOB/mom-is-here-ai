"""본문이 사용자가 한 말인지, 금액과 매달 내는 날을 바로 읽는지 (#237)."""

import time

import pytest

from app.actions.said import month_day, own_text, won

TIP = "음 과탄산소다를 어 따뜻한 물에 풀어서 담가 두면 얼룩 빠져 이거 노하우로 올려줘"


@pytest.mark.parametrize(
    ("body", "spoken"),
    [
        ("과탄산소다를 따뜻한 물에 풀어서 담가 두면 얼룩 빠져", TIP),
        # 말끝만 다듬는다
        ("과탄산소다를 따뜻한 물에 풀어서 담가 두면 얼룩 빠진다.", TIP),
        # 띄어쓰기는 달라도 된다
        ("과탄산소다를 따뜻한 물에 풀어서 담가두면 얼룩 빠져", TIP),
        ("락스랑 식초는 섞으면 안 된다", "락스랑 식초는 섞으면 안 돼. 노하우로 올려줘"),
        ("김치찌개에 설탕 넣어?", "엄마한테 김치찌개에 설탕 넣는지 물어봐 줘"),
        # 여러 번에 나눠 한 말. 사이의 다른 문장은 뺀다
        (
            "행주는 삶아. 햇볕에 말려.",
            "행주는 삶아\n아 배고프다 안 먹었어\n햇볕에 말려\n방금 말한 거 올려줘",
        ),
        ("오늘 김장했다", "가족 소식에 오늘 김장했다고 올려줘"),
        ("Soak it in cold water", "um soak it in cold water, post this as a tip"),
        ("お湯に重曹を溶かす", "お湯に重曹を溶かす。コツに載せて"),
    ],
)
def test_words_the_user_said_are_kept(body: str, spoken: str) -> None:
    assert own_text(body, spoken) == body


@pytest.mark.parametrize(
    ("body", "spoken"),
    [
        # 하지 않은 말을 더했다
        ("과탄산소다를 따뜻한 물에 풀어서 30분 담가 두면 얼룩 빠져", TIP),
        ("과탄산소다를 따뜻한 물에 풀어서 담가 두면 얼룩 빠져. 꼭 장갑을 껴", TIP),
        # 다른 물건으로 바꿨다
        ("베이킹소다를 따뜻한 물에 풀어서 담가 두면 얼룩 빠져", TIP),
        ("소다는 물에 녹인다", "소금은 물에 녹여 노하우로 올려줘"),
        # 뜻을 뒤집었다
        ("락스랑 식초는 섞어", "락스랑 식초는 섞지 마. 노하우로 올려줘"),
        ("락스랑 식초는 섞으면", "락스랑 식초는 섞으면 절대 안 돼 노하우로 올려줘"),
        ("락스랑 식초는 섞으면", "락스랑 식초는 섞으면 안돼 노하우로 올려줘"),
        ("뜨거운 물에 담가", "안 뜨거운 물에 담가 노하우로 올려줘"),
        ("酢と混ぜて", "酢と混ぜないで。コツに載せて"),
        # 뜻이 있는 말을 뺐다
        ("소금은 넣어", "소금은 아주 조금만 넣어 노하우로 올려줘"),
        ("설탕 넣어", "설탕 넣지 말라고 엄마한테 전해 줘"),
        # 숫자가 다르다
        ("물 3컵 넣어", "물 2컵 넣어 노하우로 올려줘"),
        ("물 1컵 넣어", "물 1.5컵 넣어 노하우로 올려줘"),
        # 무엇인지 말하지 않았다
        ("방금 말한 거", "방금 말한 거 노하우로 올려줘"),
        ("이거", "이거 노하우로 올려줘"),
        ("", TIP),
    ],
)
def test_words_the_user_did_not_say_are_refused(body: str, spoken: str) -> None:
    assert own_text(body, spoken) is None


def test_long_text_does_not_hang() -> None:
    started = time.perf_counter()
    own_text("물 " * 1000 + "소금", "물 " * 12000)
    own_text("가" * 2000, "가" * 24000)
    won("만" * 5000)
    month_day("일" * 5000)
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("50만 원", 500_000),
        ("오십만 원", 500_000),
        ("17,000원", 17_000),
        ("1만 5천 원으로", 15_000),
        ("만 원", 10_000),
        ("월세 55만원", 550_000),
        ("9900", 9_900),
        ("500,000 won", 500_000),
        ("25일", None),
        ("삼오 원", None),
        ("얼마더라", None),
        ("0원", None),
        ("5만 원에서 6만 원", None),
    ],
)
def test_amount_is_counted_by_code(text: str, amount: int | None) -> None:
    assert won(text) == amount


@pytest.mark.parametrize(
    ("text", "on"),
    [
        ("매달 25일", 25),
        ("이십오 일", 25),
        ("5일에", 5),
        ("말일", 31),
        ("the 3rd", 3),
        ("毎月25日", 25),
        ("32일", None),
        ("50만 원", None),
        ("25일에서 30일", None),
    ],
)
def test_day_of_month_is_read_by_code(text: str, on: int | None) -> None:
    assert month_day(text) == on
