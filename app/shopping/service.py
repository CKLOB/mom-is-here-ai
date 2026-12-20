"""레시피 재료에서 보유 물품을 빼 장보기 목록을 만든다 (LIV-06).

결정적 계산이며 LLM을 쓰지 않는다.
"""

from dataclasses import dataclass, field

from app.shopping.schemas import Amount, ShoppingItem, ShoppingListRequest

# 같은 재료의 다른 이름. 공백을 없애고 소문자로 바꾼 이름을 기준 이름으로 합친다.
# ponytail: 확실한 동의어만 둔다. 실제 누락 사례가 쌓이면 늘린다.
SYNONYMS = {"달걀": "계란", "쇠고기": "소고기"}

# 단위(소문자) → (기준 단위, 배수). 여기 없는 단위는 글자가 같은 단위끼리만 더한다.
UNITS = {
    "mg": ("g", 0.001),
    "g": ("g", 1),
    "그램": ("g", 1),
    "kg": ("g", 1000),
    "킬로그램": ("g", 1000),
    "킬로": ("g", 1000),
    "ml": ("ml", 1),
    "밀리리터": ("ml", 1),
    "cc": ("ml", 1),
    "l": ("ml", 1000),
    "리터": ("ml", 1000),
    "개": ("개", 1),
}
# 기준 단위로 1000 이상이면 큰 단위로 보인다
LARGER = {"g": "kg", "ml": "L"}

# 단위 키: 기준 단위, 단위 없는 수량은 "", 수량이 없으면 None
UnitKey = str | None


@dataclass
class _Need:
    amount: float = 0
    recipes: list[str] = field(default_factory=list)


def _name_key(name: str) -> str:
    key = "".join(name.split()).casefold()
    return SYNONYMS.get(key, key)


def _measure(item: Amount) -> tuple[UnitKey, float]:
    if item.quantity is None:
        return None, 0
    unit = (item.unit or "").strip()
    # 모르는 단위는 대소문자를 구분한다 (T 큰술, t 작은술)
    base, factor = UNITS.get(unit.casefold(), (unit, 1))
    return base, item.quantity * factor


def _display(unit: str, amount: float) -> tuple[float, str | None]:
    if unit in LARGER and amount >= 1000:
        amount, unit = amount / 1000, LARGER[unit]
    return round(amount, 3), unit or None


def build_shopping_list(request: ShoppingListRequest) -> list[ShoppingItem]:
    names: dict[str, str] = {}
    needs: dict[str, dict[UnitKey, _Need]] = {}
    for recipe in request.recipes:
        for item in recipe.ingredients:
            key = _name_key(item.name)
            names.setdefault(key, " ".join(item.name.split()))
            unit, amount = _measure(item)
            need = needs.setdefault(key, {}).setdefault(unit, _Need())
            need.amount += amount
            if recipe.name not in need.recipes:
                need.recipes.append(recipe.name)

    stock: dict[str, dict[UnitKey, float]] = {}
    for item in request.pantry:
        unit, amount = _measure(item)
        units = stock.setdefault(_name_key(item.name), {})
        units[unit] = units.get(unit, 0) + amount

    items = []
    for key, groups in needs.items():
        have = stock.get(key, {})
        if None in have:  # 수량 없이 있다고 확인한 물품은 충분하다고 본다
            continue
        for unit, need in groups.items():
            conflict = len(groups) > 1 or any(u != unit for u in have)
            if unit is None:  # 양을 정하지 않은 재료는 조금이라도 있으면 된다
                if not have:
                    items.append(
                        ShoppingItem(
                            name=names[key],
                            quantity=None,
                            unit=None,
                            recipes=need.recipes,
                            unit_conflict=conflict,
                        )
                    )
                continue
            # 부동소수 오차를 기준 단위의 소수 셋째 자리에서 자른다
            remaining = round(need.amount - have.get(unit, 0), 3)
            if remaining <= 0:
                continue
            quantity, shown = _display(unit, remaining)
            items.append(
                ShoppingItem(
                    name=names[key],
                    quantity=quantity,
                    unit=shown,
                    recipes=need.recipes,
                    unit_conflict=conflict,
                )
            )
    return items
