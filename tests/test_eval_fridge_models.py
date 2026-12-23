import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.fridge.schemas import IngredientCandidate
from evals import fridge_models
from evals.fridge_models import (
    PHOTOS,
    Outcome,
    Photo,
    format_report,
    main,
    measure,
    recording,
    score,
)
from tests.fridge.images import tiny_png

PHOTO = Photo("p", "f.jpg", "CC0", "a", "u", must=(("사과",), ("달걀", "계란")), may=("치즈",))
EMPTY = Photo("e", "f.jpg", "CC0", "a", "u")
SETTINGS = Settings(
    _env_file=None,
    service_token=SecretStr("t"),
    llm_provider="ai_hub",
    vision_model="x/m",
    opengateway_api_key=SecretStr("gateway-key"),
)


def _item(name: str, uncertain: bool = False) -> IngredientCandidate:
    return IngredientCandidate(name=name, quantity=None, unit=None, uncertain=uncertain)


def _serve(monkeypatch: pytest.MonkeyPatch, *names: str, status: int = 200) -> list[httpx.Request]:
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.method == "GET":
            return httpx.Response(200, content=tiny_png())
        items = [_item(n).model_dump() for n in names]
        content = json.dumps({"ingredients": items})
        usage = {"prompt_tokens": 1000, "completion_tokens": 100}
        body: dict[str, Any] = {"choices": [{"message": {"content": content}}], "usage": usage}
        return httpx.Response(status, json=body)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return sent


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.chdir(tmp_path)  # .env를 읽지 않게 한다
    monkeypatch.setattr(fridge_models, "OUT", tmp_path / "out")
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "gateway-key")
    monkeypatch.delenv("AI_HUB_API_KEY", raising=False)
    return tmp_path / "out"


def test_score_finds_missing_and_invented() -> None:
    found = [_item("빨간 사과 (3개)"), _item("슬라이스 치즈"), _item("우유", uncertain=True)]

    missed, invented = score(PHOTO, found)

    assert missed == ["달걀"]
    assert [i.name for i in invented] == ["우유"]
    # 말끝만 본다. 사과주스는 사과가 아니다
    assert score(PHOTO, [_item("사과주스"), _item("계란")])[0] == ["사과"]
    assert [i.name for i in score(EMPTY, [_item("물")])[1]] == ["물"]


def test_measures_the_app_path_with_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _serve(monkeypatch, "사과", "우유")

    with recording():
        out = measure(SETTINGS, "x/m", PHOTO, ("image/png", tiny_png()), (0.1, 0.5))

    assert (out.error, out.calls, out.missed, out.invented) == ("", 1, ["달걀"], ["우유"])
    assert (out.found, out.uncertain, out.sure_invented) == (2, 0, 1)
    assert out.cost == pytest.approx((1000 * 0.1 + 100 * 0.5) / 1e6)
    assert json.loads(sent[0].content)["model"] == "x/m"


def test_failure_is_not_counted_as_a_clean_empty_fridge() -> None:
    good = Outcome("m", "p", 2, 1.0, 1, 0.001, found=4, missed=["a"], invented=["b"], uncertain=1)
    failed = Outcome("m", "p", 2, 3.0, 2, 0.0, error="timeout")
    empty = Outcome("m", "e", 0, 2.0, 1, 0.002, found=1, invented=["c"], sure_invented=1)

    text = format_report([good, failed, empty])

    # 실패한 사진의 재료는 모두 놓친 것이다
    assert "| m | 2/3 | 3/4 (75%) | 2/5 (40%) | 1/1 | 1/5 | 1 |" in text
    assert "2.00 / 2.80 / 3.00초 | $1.00 |" in text


def test_every_photo_has_source_and_license() -> None:
    assert {p.name for p in PHOTOS if not p.must} == {"빈 냉장고", "책상"}
    for p in PHOTOS:
        assert p.url.startswith("https://thumb.wikimedia.org/")
        assert p.page.startswith("https://commons.wikimedia.org/wiki/File:")
        assert p.license and p.author


def test_dry_run_and_missing_key_send_nothing(
    monkeypatch: pytest.MonkeyPatch, folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENGATEWAY_API_KEY")
    sent = _serve(monkeypatch)

    assert main(["--dry-run"]) == 0
    assert main(["--baseline"]) == 1

    assert not sent and not folder.exists()
    assert "SKIP: OPENGATEWAY_API_KEY" in capsys.readouterr().out


def test_run_stops_at_the_cost_limit_and_reuses_photos(
    monkeypatch: pytest.MonkeyPatch, folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _serve(monkeypatch, "사과")
    one = ["--models", "x/m", "--price", "x/m=1,1", "--runs", "1"]

    assert main([*one, "--max-cost", "0.001"]) == 1
    assert [r.method for r in sent] == ["GET"] * len(PHOTOS)
    assert "비용 상한" in capsys.readouterr().out

    assert main(one) == 0
    assert [r.method for r in sent[len(PHOTOS) :]] == ["POST"] * len(PHOTOS)
    assert len(list(folder.glob("*/report.md"))) == 1


def test_photo_that_cannot_be_downloaded_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = httpx.Client
    blocked = httpx.MockTransport(lambda request: httpx.Response(429))
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=blocked, **kw))

    assert main([]) == 1
    assert "429" in capsys.readouterr().out
