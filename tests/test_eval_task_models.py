import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from evals import task_models
from evals.task_models import CASES, Outcome, format_report, main, measure

SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("t"),
    llm_provider="ai_hub",
    task_model="x/m",
    clone_model="x/m",
    opengateway_api_key=SecretStr("gateway-key"),
)


def _serve(monkeypatch: pytest.MonkeyPatch, status: int, content: str) -> list[httpx.Request]:
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        usage = {"prompt_tokens": 1000, "completion_tokens": 100}
        body: dict[str, Any] = {"choices": [{"message": {"content": content}}], "usage": usage}
        return httpx.Response(status, json=body)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return sent


def _case(feature: str) -> task_models.Case:
    return next(c for c in CASES if c.feature == feature)


def test_measures_the_app_path_with_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _serve(monkeypatch, 200, '{"verdict": "APPROVE", "categories": [], "reason": null}')

    out = measure(SETTINGS, "x/m", _case("tip-moderation"), (0.1, 0.5))

    assert (out.error, out.expected, out.calls) == ("", True, 1)
    assert out.cost == pytest.approx((1000 * 0.1 + 100 * 0.5) / 1e6)
    assert json.loads(sent[0].content)["response_format"]["json_schema"]["strict"]


@pytest.mark.parametrize(
    ("status", "content", "error"),
    [(500, "", "UPSTREAM_UNAVAILABLE"), (200, "{}", "UNPARSABLE")],
)
@pytest.mark.parametrize("feature", ["tip-moderation", "tip-review", "chat-tasks", "guide-plan"])
def test_failure_hidden_by_the_app_default_is_counted(
    monkeypatch: pytest.MonkeyPatch, feature: str, status: int, content: str, error: str
) -> None:
    _serve(monkeypatch, status, content)

    assert measure(SETTINGS, "x/m", _case(feature), None).error == error


@pytest.mark.parametrize(
    ("not_food", "used", "expected"),
    [
        ([4, 5, 6], [1], True),
        ([4, 5], [1], False),
        ([1, 4, 5, 6], [2], False),
        ([4, 5, 6], [], False),
    ],
    ids=["right", "missed-not-food", "food-called-not-food", "nothing-used"],
)
def test_recipe_case_checks_not_food_and_used_ingredients(
    monkeypatch: pytest.MonkeyPatch, not_food: list[int], used: list[int], expected: bool
) -> None:
    dish = {
        "familyRecipe": None,
        "name": "볶음",
        "ingredients": [],
        "used": used,
        "missingIngredients": [],
        "steps": ["볶는다"],
        "cookMinutes": None,
    }
    _serve(monkeypatch, 200, json.dumps({"notFood": not_food, "dishes": [dish]}))
    case = next(c for c in CASES if c.name == "장난과 뜻 없는 글자")

    out = measure(SETTINGS, "x/m", case, None)

    assert (out.error, out.expected, out.calls) == ("", expected, 1)


@pytest.mark.parametrize(
    ("name", "families", "not_food", "expected"),
    [
        ("음식 하나와 장난 재료", [None], [2, 3, 4], True),
        ("음식 하나와 장난 재료", [], [2, 3, 4], False),
        ("가족 레시피와 일반 요리", [1, None], [], True),
        ("가족 레시피와 일반 요리", [1], [], False),
    ],
)
def test_recipe_case_needs_a_dish_and_a_common_dish_next_to_the_family_recipe(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    families: list[int | None],
    not_food: list[int],
    expected: bool,
) -> None:
    dishes = [
        {
            "familyRecipe": family,
            "name": "볶음",
            "ingredients": [],
            "used": [1],
            "missingIngredients": [],
            "steps": ["볶는다"],
            "cookMinutes": None,
        }
        for family in families
    ]
    _serve(monkeypatch, 200, json.dumps({"notFood": not_food, "dishes": dishes}))

    out = measure(SETTINGS, "x/m", next(c for c in CASES if c.name == name), None)

    assert (out.error, out.expected) == ("", expected)


def test_every_case_reaches_the_model_and_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _serve(monkeypatch, 500, "")

    outcomes = [measure(SETTINGS, "x/m", c, None) for c in CASES]

    assert all(o.error for o in outcomes)
    assert all(o.calls for o in outcomes)
    assert {r.url.host for r in sent} == {"apis.opengateway.ai"}


def test_report_counts_failures_apart() -> None:
    good = Outcome("m", "nag", "a", 1.0, 1, 0.001, expected=True)
    text = format_report([good, Outcome("m", "nag", "b", 3.0, 2, 0.001, error="timeout")])

    assert "| m | nag | 1/2 | 1/2 | 0 | 1.5 | 2.00 / 2.80 / 3.00초 | $1.00 |" in text


def test_dry_run_and_missing_key_send_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # .env를 읽지 않게 한다
    monkeypatch.delenv("OPENGATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("AI_HUB_API_KEY", raising=False)
    sent = _serve(monkeypatch, 200, "{}")

    assert main(["--dry-run"]) == 0
    assert main(["--baseline"]) == 1

    assert not sent
    assert "SKIP: OPENGATEWAY_API_KEY" in capsys.readouterr().out
