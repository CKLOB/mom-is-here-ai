"""못 먹는다고 기억한 음식을 권하는 문장과 피하는 문장을 구분한다 (#208). 모두 지어낸 말이다."""

import time

import pytest

from app.avoided_food import AVOIDED_LINE, avoided_foods, recommends_avoided
from app.chat.schemas import ChatTurn
from app.life import LifeContext


def life(*foods: str) -> LifeContext:
    return LifeContext(memories=[f"못 먹거나 안 먹는 음식: {f}" for f in foods])


def user(text: str) -> ChatTurn:
    return ChatTurn(role="user", content=text)


@pytest.mark.parametrize(
    ("food", "sentence"),
    [
        # 이름이 이어진 요리
        ("오이", "여름엔 오이무침이 딱이지."),
        ("오이", "오이 어때?"),
        ("오이", "시원한 오이냉국 한 그릇 하자."),
        ("오이", "오이를 얇게 썰어서 소금에 절여."),
        ("오이", "두부랑 오이 넣고 비벼 먹어."),
        ("오이", "**오이**무침 해 먹자."),
        # 피하는 말이 다른 재료에 붙었다
        ("오이", "오이무침에 고춧가루 빼고 무쳐 봐."),
        ("오이", "오이무침, 고추장은 빼고 만들어 봐."),
        ("오이", "애호박 대신 오이를 넣어."),
        ("오이", "오이도 빼먹지 말고 넣어."),
        ("오이", "당근은 빼고 오이만 넣어."),
        ("오이", "오이는 씨를 빼고 무쳐."),
        ("새우", "새우는 내장을 빼고 볶아."),
        # 권해 놓고 조건으로만 물러선다
        ("오이", "오이무침이 좋은데 오이를 안 먹으면 콩나물무침도 괜찮아."),
        ("오이", "오이 싫어해도 이건 맛있을 거야."),
        ("오이", "오이는 빼고, 오이소박이는 조금만 먹어 봐."),
        ("오이", "오이 안 먹어 봤으면 한번 먹어 봐."),
        # 같은 음식을 부르는 다른 이름과 묶음
        ("계란", "달걀말이 해 먹자."),
        ("달걀", "계란 두 개만 풀어."),
        ("견과류", "아몬드 한 줌 먹어."),
        ("조개류", "바지락 넣고 칼국수 끓여."),
        ("매운 거", "매운 떡볶이 어때?"),
        # 다른 뜻이 흔한 이름
        ("가지", "가지볶음 해 먹자."),
        ("새우", "새우 넣고 볶아."),
        ("게", "꽃게탕 끓여 먹자."),
        ("파", "파를 송송 썰어."),
        ("배", "배를 갈아 넣어."),
        ("콩", "콩국수 어때?"),
        # 다른 언어
        ("cucumbers", "How about a cucumber salad?"),
        ("cucumbers", "Instead of zucchini, add cucumber."),
        ("cucumbers", "Try cucumber salad, but if you don't eat cucumber, make bean sprouts."),
        ("peanuts", "Top it with peanut butter."),
        ("peanuts", "Don't forget the peanuts."),
        ("オイル", "オイルをかけて。"),
        ("きゅうり", "きゅうりの和え物はどう？"),
        ("きゅうり", "ズッキーニの代わりにきゅうりを入れて。"),
        # 기억한 말과 답의 언어가 다르다
        ("오이", "How about a cucumber salad?"),
        ("땅콩", "ピーナッツをのせて。"),
        ("peanuts", "땅콩버터 발라 먹어."),
    ],
)
def test_recommending_avoided_food_is_found(food: str, sentence: str) -> None:
    assert recommends_avoided(sentence, avoided_foods(life(food), []))


@pytest.mark.parametrize(
    ("food", "sentence"),
    [
        # 피하라는 말
        ("오이", "오이는 빼고 비벼 먹어."),
        ("오이", "오이 빼고 만들자."),
        ("오이", "오이빼고 만들자."),
        ("오이", "오이만 빼면 돼."),
        ("오이", "오이 대신 애호박을 채 썰어."),
        ("오이", "오이 말고 콩나물로 무쳐."),
        ("오이", "오이 없이도 김밥은 맛있어."),
        ("오이", "오이 안 들어간 김밥으로 골라."),
        ("오이", "오이가 들어간 건 피하자."),
        ("오이", "오이 들어가면 안 되니까 김밥집에 미리 말해."),
        ("오이", "오이는 네가 못 먹으니까 콩나물무침 해 먹자."),
        ("오이", "오이 안 먹는다고 했지?"),
        ("오이", "오이 싫어하니까 부추로 하자."),
        ("오이", "오이무침이 좋지만 오이는 안 먹는다고 했으니 콩나물무침 해 먹자."),
        ("오이", "오이무침은 안 되니까 부추무침 어때?"),
        ("오이", "오이랑 당근은 빼고 볶아."),
        ("땅콩", "땅콩 알레르기가 있으면 소스를 꼭 확인해."),
        ("매운 거", "안 매운 떡볶이로 먹자."),
        ("오이", "오이나 땅콩은 못 먹는다고 했지."),
        ("오이", "오이가 빠진 냉면으로 골라."),
        ("오이", "오이, 그건 빼고 하자."),
        ("우유", "우유를 못 마시니까 두유로 바꾸자."),
        ("땅콩", "땅콩은 위험하니까 먹지 마."),
        # 들었는지 확인하라는 안내
        ("땅콩", "먹기 전에 땅콩이 들었는지 꼭 확인해."),
        ("peanuts", "Check the label for peanuts before you eat it."),
        # 음식을 권하는 말이 아니다
        ("우유", "우유 얼룩은 찬물로 먼저 헹궈."),
        ("계란", "계란 껍데기는 일반 쓰레기로 버려."),
        ("우유", "오늘 살 건 우유랑 두부야."),
        ("땅콩", "땅콩을 먹었으면 바로 병원에 가."),
        ("땅콩", "땅콩 먹고 숨이 차면 119에 전화해."),
        # 이름이 들어 있을 뿐인 다른 말
        ("가지", "방법은 여러 가지 있어."),
        ("가지", "우산 가지고 가."),
        ("가지", "두 가지만 기억해."),
        ("새우", "밤을 새우면 피곤해."),
        ("고수", "너 요리 고수네."),
        ("게", "그렇게 하면 맛있게 돼."),
        ("파", "파스타 해 먹자."),
        ("배", "배고프면 두부 부쳐 먹어."),
        ("무", "콩나물무침 어때? 너무 맵지 않게."),
        ("사과", "친구한테 먼저 사과해 봐."),
        ("egg", "Roast an eggplant."),
        ("かに", "たしかにおいしいよ。"),
        # 다른 음식
        ("오이", "콩나물무침 해 먹자."),
        # 다른 언어
        ("cucumbers", "Make it without cucumber."),
        ("cucumbers", "Use zucchini instead of cucumbers."),
        ("cucumbers", "You don't eat cucumber, so let's do bean sprouts."),
        ("cucumbers", "Cucumber salad is nice, but you can't eat cucumber, so try sprouts."),
        ("peanuts", "Pick a peanut-free sauce."),
        ("peanuts", "Skip the peanuts and sesame."),
        ("きゅうり", "きゅうり抜きで作ろう。"),
        ("卵", "卵が入ってないものを選ぼう。"),
        ("きゅうり", "きゅうりの代わりにズッキーニを入れて。"),
        ("きゅうり", "きゅうりは食べられないから、もやしにしよう。"),
    ],
)
def test_avoiding_or_unrelated_sentence_is_kept(food: str, sentence: str) -> None:
    assert not recommends_avoided(sentence, avoided_foods(life(food), []))


def test_only_avoided_food_memories_are_read() -> None:
    kept = LifeContext(memories=["좋아하는 음식: 오이", "사는 집: 원룸"])

    assert avoided_foods(kept, []) == avoided_foods(None, []) == ()
    assert not recommends_avoided("오이무침 어때?", ())


@pytest.mark.parametrize(
    ("said", "checked"),
    [
        # 콕 집어 만드는 법을 물었거나 이제 먹는다고 했으면 답이 그 음식을 말해야 한다
        ("남편 줄 오이무침 어떻게 만들어?", False),
        ("오이소박이 레시피 알려 줘", False),
        ("나 이제 오이 먹어", False),
        ("How do I make cucumber salad for my friend?", False),
        ("きゅうりの漬物の作り方教えて", False),
        # 그 음식을 말했을 뿐이면 계속 본다
        ("무침 하나 추천해 줘", True),
        ("오이 말고 다른 무침 레시피 알려 줘", True),
        ("냉장고에 오이랑 두부 있는데 어떻게 해 먹지?", True),
        ("오이 먹어도 돼?", True),
        ("나 오이 못 먹는데 김밥 어떻게 만들어?", True),
    ],
)
def test_food_the_user_asked_to_cook_is_not_checked(said: str, checked: bool) -> None:
    assert bool(avoided_foods(life("오이"), [user(said)])) is checked


def test_ai_words_do_not_turn_the_check_off() -> None:
    said = [ChatTurn(role="assistant", content="오이무침 어떻게 만드는지 알려 줄까?")]

    assert avoided_foods(life("오이"), said)


@pytest.mark.parametrize("food", ["오이", "매운 거", "peanuts", "きゅうり"])
def test_fixed_line_does_not_stop_itself(food: str) -> None:
    foods = avoided_foods(life(food), [])

    assert not any(recommends_avoided(line, foods) for line in AVOIDED_LINE.values())


def test_check_stays_fast_on_repetitive_text() -> None:
    """통화는 이벤트 루프에서 문장마다 부른다. 정규식이 되짚기로 멈추면 통화 전체가 멈춘다."""
    foods = avoided_foods(life("오이", "땅콩", "cucumbers"), [])
    texts = ["오이" + "가랑나하고와" * 300, "오이랑 " * 500, "오이" + " " * 2000 + "x"]
    texts += ["오이 " + "네가 거 " * 400, "no " + "fresh and " * 400 + "cucumber"]

    started = time.perf_counter()
    for text in texts:
        recommends_avoided(text, foods)
        avoided_foods(life("오이"), [user(text[:1000])])
    assert time.perf_counter() - started < 1


def test_odd_values_do_not_break_the_check() -> None:
    foods = avoided_foods(life("", "거", "(오이", "a" * 80), [])

    assert not recommends_avoided("콩나물무침 해 먹자.", foods)
    assert recommends_avoided("(오이 한 접시 어때?", foods)
