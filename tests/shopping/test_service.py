import pytest

from app.shopping.schemas import Amount, Recipe, ShoppingListRequest
from app.shopping.service import build_shopping_list

Row = tuple[str, float | None, str | None, list[str], bool]


def a(name: str, quantity: float | None = None, unit: str | None = None) -> Amount:
    return Amount(name=name, quantity=quantity, unit=unit)


def shop(recipes: dict[str, list[Amount]], pantry: list[Amount] | None = None) -> list[Row]:
    request = ShoppingListRequest(
        recipes=[Recipe(name=n, ingredients=i) for n, i in recipes.items()], pantry=pantry or []
    )
    return [
        (i.name, i.quantity, i.unit, i.recipes, i.unit_conflict)
        for i in build_shopping_list(request)
    ]


@pytest.mark.parametrize(
    "need, have, expected",
    [
        (a("돼지고기", 600, "g"), a("돼지고기", 0.2, "kg"), ("돼지고기", 400, "g")),
        (a("돼지고기", 1.5, "kg"), None, ("돼지고기", 1.5, "kg")),
        (a("돼지고기", 1500, "그램"), a("돼지고기", 300, "g"), ("돼지고기", 1.2, "kg")),
        (a("우유", 1, "L"), a("우유", 200, "ml"), ("우유", 800, "ml")),
        (a("우유", 500, "mL"), a("우유", 0.2, "l"), ("우유", 300, "ml")),
        (a("우유", 2000, "cc"), None, ("우유", 2, "L")),
        (a("양파", 3, "개"), a("양파", 1, "개"), ("양파", 2, "개")),
        (a("간장", 3, "큰술"), a("간장", 1, "큰술"), ("간장", 2, "큰술")),
        (a("계란", 4), a("계란", 1), ("계란", 3, None)),
    ],
    ids=[
        "g-minus-kg",
        "kg-kept",
        "korean-alias",
        "L-minus-ml",
        "unit-case",
        "cc",
        "count",
        "unknown-same-unit",
        "no-unit",
    ],
)
def test_converts_units_and_subtracts_stock(
    need: Amount, have: Amount | None, expected: tuple[str, float, str | None]
) -> None:
    assert shop({"r": [need]}, [have] if have else []) == [(*expected, ["r"], False)]


@pytest.mark.parametrize(
    "have",
    [a("양파", 3, "개"), a("양파", 5, "개"), a("양파"), a(" 양 파 ", 3, "개")],
    ids=["exact", "more", "no-quantity-means-enough", "name-normalized"],
)
def test_drops_items_fully_in_stock(have: Amount) -> None:
    assert shop({"r": [a("양파", 3, "개")]}, [have]) == []


def test_sums_duplicates_across_recipes_in_first_seen_order() -> None:
    rows = shop(
        {
            "카레": [a("감자", 2, "개"), a("돼지고기", 300, "g")],
            "제육볶음": [a("돼지고기", 0.5, "kg"), a("Gochujang", 2, "큰술")],
            "된장국": [a("감자", 1, "개"), a(" gochujang", 1, "큰술")],
        },
        [a("감자", 1, "개")],
    )

    assert rows == [
        ("감자", 2, "개", ["카레", "된장국"], False),
        ("돼지고기", 800, "g", ["카레", "제육볶음"], False),
        ("Gochujang", 3, "큰술", ["제육볶음", "된장국"], False),
    ]


def test_same_recipe_listed_twice_counts_once_in_recipe_names() -> None:
    assert shop({"r": [a("양파", 1, "개"), a("양파", 2, "개")]}) == [
        ("양파", 3, "개", ["r"], False)
    ]


def test_merges_known_synonyms() -> None:
    rows = shop({"r": [a("계란", 3, "개"), a("달걀", 1, "개")]}, [a("달걀", 2, "개")])

    assert rows == [("계란", 2, "개", ["r"], False)]


def test_flags_stock_in_unit_that_cannot_be_compared() -> None:
    rows = shop({"r": [a("양파", 300, "g")]}, [a("양파", 2, "개")])

    assert rows == [("양파", 300, "g", ["r"], True)]


def test_flags_recipes_using_units_that_cannot_be_compared() -> None:
    rows = shop({"카레": [a("양파", 2, "개")], "볶음밥": [a("양파", 100, "g")]})

    assert rows == [
        ("양파", 2, "개", ["카레"], True),
        ("양파", 100, "g", ["볶음밥"], True),
    ]


def test_unknown_units_compare_only_to_the_same_unit() -> None:
    rows = shop({"r": [a("간장", 2, "큰술")]}, [a("간장", 1, "작은술")])

    assert rows == [("간장", 2, "큰술", ["r"], True)]


def test_unknown_units_are_case_sensitive() -> None:
    # T(큰술)와 t(작은술)를 섞지 않는다
    rows = shop({"r": [a("설탕", 1, "T")]}, [a("설탕", 1, "t")])

    assert rows == [("설탕", 1, "T", ["r"], True)]


def test_partial_stock_in_same_unit_still_subtracts_when_other_units_present() -> None:
    rows = shop({"r": [a("양파", 500, "g")]}, [a("양파", 200, "g"), a("양파", 1, "개")])

    assert rows == [("양파", 300, "g", ["r"], True)]


def test_ingredient_without_quantity() -> None:
    assert shop({"r": [a("소금")]}) == [("소금", None, None, ["r"], False)]
    assert shop({"r": [a("소금")]}, [a("소금", 10, "g")]) == []


def test_avoids_float_noise() -> None:
    assert shop({"r": [a("밀가루", 0.3, "kg")]}, [a("밀가루", 0.1, "kg")]) == [
        ("밀가루", 200, "g", ["r"], False)
    ]
