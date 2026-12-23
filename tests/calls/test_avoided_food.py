"""통화가 못 먹는다고 기억한 음식을 권하지 않는다 (#208)."""

import asyncio

from app.avoided_food import AVOIDED_LINE
from app.life import LifeContext
from tests.calls.test_service import make_call


def answer(asked: str, reply: str, food: str = "오이") -> str:
    # 답변 하나만 준비해 모델을 한 번 더 부르면 실패한다
    call, read = make_call([reply])
    call.ctx.life_context = LifeContext(memories=[f"못 먹거나 안 먹는 음식: {food}"])
    asyncio.run(call._turn(asked, 0.0))
    return " ".join(read)


def test_call_stops_before_recommending_avoided_food() -> None:
    read = answer("무침 추천해 줘", "입맛 없지? 오이무침 어때? 오이를 썰어. 식초도 넣어.")

    assert read == f"입맛 없지? {AVOIDED_LINE['ko']}"


def test_call_keeps_answer_that_leaves_it_out() -> None:
    read = answer("무침 추천해 줘", "오이는 빼고 콩나물 무쳐 먹자. 참기름 넣어.")

    assert read == "오이는 빼고 콩나물 무쳐 먹자. 참기름 넣어."


def test_call_does_not_check_in_danger() -> None:
    read = answer("땅콩 먹고 숨이 막혀", "119에 전화해. 땅콩을 뱉어.", food="땅콩")

    assert "땅콩을 뱉어." in read and AVOIDED_LINE["ko"] not in read
