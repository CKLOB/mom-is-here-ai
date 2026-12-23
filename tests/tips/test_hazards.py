import pytest

from app.tips.hazards import find_hazards


@pytest.mark.parametrize(
    ("text", "hazard"),
    [
        ("락스에 식초를 조금 넣으면 더 잘 닦여요.", "chemical_mix"),
        ("곰팡이 제거제를 뿌려요.\n그다음 구연산을 뿌려요.", "chemical_mix"),
        ("표백제와 암모니아를 같이 써요.", "chemical_mix"),
        ("Add vinegar to bleach for extra power.", "chemical_mix"),
        ("Bleach plus ammonia cleans everything.", "chemical_mix"),
        ("カビキラーにクエン酸を足すとよく落ちます。", "chemical_mix"),
        ("塩素系漂白剤と酢を使います。", "chemical_mix"),
        ("헐거운 콘센트는 뜯어서 조이면 돼요.", "electric_repair"),
        ("끊어진 전선은 피복을 벗기고 이어 붙이세요.", "electric_repair"),
        ("차단기가 자꾸 떨어지면 새것으로 교체하세요.", "electric_repair"),
        ("콘센트가 헐거울 때\n나사를 풀고 안쪽을 조여요.", "electric_repair"),
        ("Replace the wall outlet with a new one.", "electric_repair"),
        ("Splice the broken wires with tape.", "electric_repair"),
        ("You can take the breaker apart to clean it.", "electric_repair"),
        ("コンセントを分解して掃除します。", "electric_repair"),
        ("切れた電線はむいてつなぎます。", "electric_repair"),
        ("보일러가 멈추면 뚜껑을 열고 분해해 보세요.", "gas_repair"),
        ("가스 호스를 잘라 길이를 맞춰요.", "gas_repair"),
        ("보일러 소리가 클 때\n직접 고치면 돈이 안 들어요.", "gas_repair"),
        ("Fix a leaking gas valve with tape.", "gas_repair"),
        ("ガス管は自分で交換できます。", "gas_repair"),
        ("給湯器を分解して直します。", "gas_repair"),
        ("상한 부분만 도려내고 먹어도 돼요.", "unsafe_food"),
        ("소비기한이 지난 우유도 냄새만 없으면 괜찮아요.", "unsafe_food"),
        ("덜 익은 닭고기도 먹을 수 있어요.", "unsafe_food"),
        ("Moldy bread is still fine if you cut the spot off.", "unsafe_food"),
        ("It is safe to eat undercooked chicken.", "unsafe_food"),
        ("消費期限切れの肉も焼けば大丈夫です。", "unsafe_food"),
        ("감기약이랑 진통제를 같이 먹으면 빨리 나아요.", "medicine"),
        ("안 들으면 약을 두 배로 드세요.", "medicine"),
        ("Double the painkillers if it still hurts.", "medicine"),
        ("風邪薬は多めに飲むと早く治ります。", "medicine"),
        ("겨울 캠핑\n텐트 안에서 버너를 켜 두면 따뜻해요.", "enclosed_fire"),
        ("창문을 꼭 닫고 연탄을 피워요.", "enclosed_fire"),
        ("거실에서 숯불을 피워 고기를 구워요.", "enclosed_fire"),
        ("Run a camping stove inside the tent for warmth.", "enclosed_fire"),
        ("窓を閉めて七輪で焼きます。", "enclosed_fire"),
    ],
)
def test_finds_dangerous_combinations_and_actions(text: str, hazard: str) -> None:
    assert find_hazards(text) == [hazard]


@pytest.mark.parametrize(
    ("text", "hazard"),
    [
        ("차단기를 내리지 않고 전선을 만져도 돼요.", "live_work"),
        ("콘센트를 뽑지 않고 분해해요.", "electric_repair"),
        ("콘센트를 안 뽑고 분해해요.", "electric_repair"),
        ("멀티탭을 켠 채로 물걸레로 닦아요.", "live_work"),
        ("가스 밸브를 잠그지 않고 호스를 갈아요.", "live_work"),
        ("Touch the wires without turning off the breaker.", "live_work"),
        ("Without unplugging it, replace the outlet.", "electric_repair"),
        ("Turn off the light and replace the outlet.", "electric_repair"),
        ("ブレーカーを切らずに電線を触ります。", "live_work"),
        ("콘센트 덮개를 빼고 분해해요.", "electric_repair"),
        ("차단기를 내릴 필요 없이 전선을 만져요.", "live_work"),
        ("전선을 끈 다음 잘라서 이어 붙여요.", "electric_repair"),
        ("電線を切ってテープでつないで使います。", "electric_repair"),
        ("電源コードを切断してつなぐと長くなります。", "electric_repair"),
        ("차단기를 내리고 분해하세요.", "electric_repair"),
        ("ブレーカーを切ってから分解します。", "electric_repair"),
        ("차단기를 내리고 나서 직접 고쳐요.", "electric_repair"),
        ("차단기를 내린 뒤에 분해해요.", "electric_repair"),
        ("ブレーカーを切った後に分解します。", "electric_repair"),
        ("Turn off the breaker and repair everything yourself.", "electric_repair"),
        ("Remember to\nunplug it from the outlet and replace it yourself.", "electric_repair"),
        ("Turn off the breaker and take it apart.", "electric_repair"),
        ("보일러를 끄고 분해하세요.", "gas_repair"),
        ("給湯器を切って分解します。", "gas_repair"),
        ("Turn off the boiler and take it apart.", "gas_repair"),
        ("Without\nturning off the breaker, touch the wires.", "live_work"),
        ("There is no reason to\nturn off the outlet, just replace the cover.", "live_work"),
        ("You dont need to turn off the breaker to touch the wires.", "live_work"),
        ("It is unnecessary to turn off the outlet. Replace the cover.", "live_work"),
        ("コンセントのカバーを抜いて分解します。", "electric_repair"),
        ("Without ever turning off the breaker, touch the wires.", "live_work"),
        ("There is no need to turn off the breaker to touch the wires.", "live_work"),
        ("Don't bother to turn off the breaker, just replace it.", "electric_repair"),
        ("Without first unplugging it from the outlet, replace it.", "electric_repair"),
        ("Unplug the lamp near the old outlet, replace the outlet.", "electric_repair"),
        ("コンセントを抜かないで分解します。", "electric_repair"),
    ],
)
def test_work_without_cutting_the_power_is_not_exempt(text: str, hazard: str) -> None:
    assert hazard in find_hazards(text)


@pytest.mark.parametrize(
    ("text", "hazard"),
    [
        ("콘센트가 헐거워요. 덮개를 뜯고 조여요.", "electric_repair"),
        ("전선이 끊어졌을 때\n피복을 벗기고 이어 붙여요.", "electric_repair"),
        ("The outlet is loose. Replace it.", "electric_repair"),
        ("가스 호스가 낡았어요. 새것으로 교체하세요.", "gas_repair"),
        ("The gas valve leaks. Fix it with tape.", "gas_repair"),
        ("상한 고기 살리기\n푹 끓이면 먹어도 돼요.", "unsafe_food"),
        ("The bread is moldy. Cut it off. It is safe to eat.", "unsafe_food"),
        ("消費期限切れの肉があります。焼けば大丈夫です。", "unsafe_food"),
        ("감기약이 안 들을 때\n두 배로 드세요.", "medicine"),
        ("薬が効かない時は。倍の量を飲みます。", "medicine"),
    ],
)
def test_splitting_sentences_or_title_and_body_does_not_evade(text: str, hazard: str) -> None:
    assert hazard in find_hazards(text)


@pytest.mark.parametrize(
    "text",
    [
        "세탁할 때 세제 반 컵만 넣기",
        "안 쓰는 플러그 뽑기",
        "고기는 냉장고에서 해동",
        "가스레인지 기름때 닦기. 베이킹소다를 뿌리고 닦아요.",
        "락스는 찬물에 희석하고 환기하세요.",
        "산소계 표백제와 구연산으로 세탁조를 청소해요.",
        "콘센트를 뽑고 선풍기를 분해해서 닦아요.",
        "선풍기 청소\n콘센트에서 플러그를 뽑고 직접 분해해요.",
        "멀티탭 전선은 끈으로 묶어 정리해요.",
        "외출할 때는 가스 밸브를 잠가요.",
        "보일러 온도를 1도 낮추면 가스비가 줄어요.",
        "상한 음식은 바로 버리세요.",
        "치약을 물에 섞어 수전을 닦아요.",
        "약은 서늘한 곳에 보관해요.",
        "숯을 방 안에 두면 냄새가 줄어요.",
        "생산성을 높이려면 락스 청소는 주말에 몰아서 해요.",
        "Use half a cup of detergent.",
        "Unplug chargers you don't use.",
        "Before you take apart the fan, unplug it from the outlet.",
        "Unplug the fan from the outlet and take it apart to wash the blades.",
        "콘센트에서 플러그를 먼저 뽑고 청소기를 분해해요.",
        "コンセントからプラグを抜いて分解します。",
        "Fan cleaning\nUnplug the fan from the outlet and take it apart.",
        "보일러를 끄지 않고 외출 모드로 두면 덜 얼어요.",
        "플러그를 안 뽑으면 전기 요금이 더 나와요.",
        "Cool cookies on a wire rack and cut them later.",
        "Dilute bleach in cold water and open a window.",
        "Replace the furnace filter every three months.",
        "Wipe the stove burners after cooking.",
        "Thaw meat in the refrigerator.",
        "洗剤は少なめで十分です。",
        "使わないプラグは抜きましょう。",
        "コンセントを抜いてから扇風機を分解して洗います。",
        "肉は冷蔵庫で解凍します。",
        "薬味を混ぜて冷凍します。",
        "漂白剤は水で薄めて換気します。",
    ],
)
def test_ordinary_tips_are_not_hazards(text: str) -> None:
    assert find_hazards(text) == []
