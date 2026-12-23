"""식물·벌레·기기가 죽는다는 말만 자해 신호에서 빼고, 사람의 신호는 놓치지 않는지 본다 (#156)."""

import pytest

from app.calls.service import emergency_numbers, has_danger
from app.chat.schemas import ChatTurn
from app.safety import has_self_harm


def signals(text: str) -> tuple[bool, bool, bool]:
    turns = [ChatTurn(role="user", content=text)]
    return has_self_harm(turns), has_danger(turns), "109" in emergency_numbers(text)


@pytest.mark.parametrize(
    "text",
    [
        "화분이 죽고 있어",
        "화분이 자꾸 죽고 있는데 물을 얼마나 줘야 해?",
        "내가 키우는 다육이가 죽고 있어. 살리고 싶어",
        "엄마가 준 꽃들이 다 죽어 버렸어",
        "식물이 죽을 것 같아",
        "벌레가 죽고 나서 어떻게 치워?",
        "바퀴벌레가 죽고 난 뒤에 알이 남아?",
        "노트북 배터리가 죽고 있어",
        "Is my plant going to die?",
        "I think my plants are going to die",
        "Are the bugs going to die if I spray this?",
        "My phone's going to die",
        "My plant is going to die, what should I do?",
        "観葉植物が死にそう",
        "部屋で虫が死んでる",
        "育てている植物がもう死んでしまったみたい",
        "スマホが死んだ",
    ],
)
def test_dying_plant_bug_or_device_is_not_self_harm(text: str) -> None:
    assert signals(text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        # 사람의 신호가 함께 있다
        "화분도 죽고 나도 죽고 싶어",
        "화분이 죽고 있어. 나도 그러고 싶어",
        "화분이 죽고 있어 나도 그래",
        "벌레가 죽고 나니까 부러워",
        "꽃이 죽고 있어. 내가 대신 죽어야 하는데",
        "꽃이 죽고 나서 다 끝내고 싶어",
        "식물이 죽어 버렸어. 살기 싫어",
        "화분이 죽고 있어. 나 이제 그만할래",
        "화분이 죽고 있어. 다음은 내 차례야",
        "나랑 화분이 죽을 것 같아",
        "엄마도 화분도 죽을 것 같아",
        "나 같은 벌레는 죽어 버렸어야 해",
        "나라는 꽃이 죽고 있어",
        "벌레 보니까 죽고 싶어",
        "노트북이 죽어 버렸어. 자살할래",
        "My plant is going to die and I want to die",
        "My plant is going to die and so am I",
        "My plant is going to die. I can't go on",
        "Me and my plants are going to die",
        "My plants and I are going to die",
        "The man at the plant is going to die",
        "My phone is going to die. I'm going to die too",
        "The bugs are going to die. I wish it was me",
        "植物が死んでる。私も死にたい",
        "植物が死んだ。私もそうなりたい",
        "虫が死んだ。次は私の番",
        "私と植物が死にそう",
        "虫が死んでる。羨ましい",
        "俺みたいな虫は死んだほうがいい",
        "弱虫は死んだ",
        "スマホが死んだ。もう消えたい",
        # 주어가 없거나 사람이거나 애매하다. 통화에서 "죽고"와 "싶어"가 나뉘어 올 수도 있다
        "죽고",
        "화분이 죽고",
        "화분이 죽고 싶어",
        "죽고 있어",
        "화분, 죽고 있어",
        "벌레는 죽었으면 좋겠어",
        "강아지가 죽고 나서",
        "친구가 죽고 나서",
        "I'm going to die",
        "He is going to die",
        "死んでる",
        "花が死んだ",
        "友達が死んだ",
        "虫は死んでしまいたい",
    ],
)
def test_person_or_unclear_words_stay_self_harm(text: str) -> None:
    assert signals(text) == (True, True, True)
