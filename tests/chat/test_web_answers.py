"""채팅에서 웹에서 찾아 답하기 (#251). 실제 검색과 모델은 부르지 않는다."""

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import llm, web_search
from app.chat.router import get_family_retriever
from app.chat.service import TaskList
from app.config import Settings, get_settings
from app.main import app
from app.web_search import Found, WebPage, WebSearch

ASK = "남산타워 몇 시까지 해?"
FOUND = Found("남산타워는 밤 11시까지 연다.", [WebPage(title="N서울타워", url="https://a.kr/")])
WEB_SOURCE = {"origin": "web", "title": "N서울타워", "url": "https://a.kr/"}


class Talk:
    def __init__(self) -> None:
        self.found: Found | None = FOUND
        self.answer = "밤 11시까지래."
        self.judged: list[str] = []
        self.searched: list[tuple[str, float]] = []
        self.system = ""
        self.settings = Settings(
            service_token=SecretStr("token"),
            opengateway_api_key=SecretStr("key"),
            web_search=True,
        )

    def needed(self, text: str) -> bool:
        self.judged.append(text)
        return False

    async def find(self, query: str, seconds: float) -> Found | None:
        self.searched.append((query, seconds))
        return self.found

    def ask(self, message: str = ASK, **patch: Any) -> tuple[str, dict[str, Any]]:
        body = {"message": message, "style": "gentle", "canSearch": True} | patch
        headers = {"Authorization": "Bearer token"}
        text = TestClient(app).post("/v1/chat", json=body, headers=headers).text
        blocks = [b.split("\ndata: ") for b in text.strip().split("\n\n")]
        events = [(name.removeprefix("event: "), json.loads(data)) for name, data in blocks]
        assert events[-1][0] == "done"
        return "".join(d["text"] for n, d in events if n == "delta"), events[-1][1]


@pytest.fixture
def talk(monkeypatch: pytest.MonkeyPatch) -> Iterator[Talk]:
    it = Talk()

    def stream(settings: Settings, **kwargs: Any) -> Iterator[str]:
        it.system = kwargs["system"]
        yield from it.answer

    real = web_search.web_search
    monkeypatch.setattr(llm, "stream", stream)
    monkeypatch.setattr(llm, "complete_json", lambda settings, **kw: TaskList(tasks=[]))
    monkeypatch.setattr(
        web_search, "web_search", lambda s: WebSearch(it.needed, it.find) if real(s) else None
    )
    app.dependency_overrides[get_settings] = lambda: it.settings
    app.dependency_overrides[get_family_retriever] = lambda: lambda query, family_id: []
    yield it
    app.dependency_overrides.clear()


def test_found_facts_reach_the_model_and_sources_reach_the_app(talk: Talk) -> None:
    text, done = talk.ask()

    assert talk.searched == [(ASK, web_search.CHAT_SECONDS)] and talk.judged == []
    assert "<찾은글>\n남산타워는 밤 11시까지 연다." in talk.system
    assert "https://" not in talk.system
    assert text == "밤 11시까지래."
    assert done["sources"] == [WEB_SOURCE] and done["searched"] is True


def test_weather_data_without_a_source_is_told_and_counted(talk: Talk) -> None:
    talk.found = Found("부산은 맑고 3도다.", [])
    _, done = talk.ask("부산 날씨 어때?")

    assert "<찾은글>\n부산은 맑고 3도다.\n</찾은글>" in talk.system
    assert "찾아봤지만" not in talk.system
    assert done["sources"] == [] and done["searched"] is True


def test_weather_without_a_place_uses_the_weather_of_the_app(talk: Talk) -> None:
    life = {"weather": {"summary": "흐리고 비", "temperature": 7}}
    _, done = talk.ask("오늘 날씨 추워?", lifeContext=life)
    assert talk.searched == [] and "searched" not in done
    assert "오늘 날씨: 흐리고 비, 7도" in talk.system

    talk.ask("부산 날씨 추워?", lifeContext=life)
    assert [query for query, _ in talk.searched] == ["부산 날씨 추워?"]


def test_nothing_found_is_told_and_counted(talk: Talk) -> None:
    talk.found = None
    _, done = talk.ask()

    assert "찾지 못했다" in talk.system and "<찾은글>" not in talk.system
    assert done["sources"] == [] and done["searched"] is True


def test_address_written_by_the_model_is_dropped(talk: Talk) -> None:
    talk.answer = "밤 11시까지래 (https://fake.kr/x). [여기](https://fake.kr) 봐."
    text, done = talk.ask()

    assert text == "밤 11시까지래. 여기 봐."
    assert done["sources"] == [WEB_SOURCE]


def without_request(t: Talk) -> dict[str, Any]:
    return {"canSearch": False}


def without_setting(t: Talk) -> dict[str, Any]:
    t.settings = t.settings.model_copy(update={"web_search": False})
    return {}


def without_key(t: Talk) -> dict[str, Any]:
    t.settings = t.settings.model_copy(update={"opengateway_api_key": None})
    return {}


@pytest.mark.parametrize("off", [without_request, without_setting, without_key])
def test_off_is_the_same_as_before(talk: Talk, off: Callable[[Talk], dict[str, Any]]) -> None:
    _, done = talk.ask(**off(talk))

    assert talk.searched == [] and "찾아" not in talk.system.rsplit("\n\n", 1)[1]
    assert "searched" not in done and done["sources"] == []


@pytest.mark.parametrize(
    "patch",
    [
        {"message": "수건 냄새 어떻게 없애?"},
        # 위급한 말과 그 뒤의 말
        {"message": "집에 불이 났어. 소방서 몇 시까지 해?"},
        {"history": [{"role": "user", "content": "죽고 싶어"}]},
        # 앱을 바꾼 말과 내 기록을 찾은 말
        {"actionResults": [{"kind": "ADD_EVENT", "status": "DONE", "text": "일정을 넣었어요"}]},
        {"lifeContext": {"lookup": {"records": [{"title": "고정 지출", "items": []}]}}},
    ],
)
def test_other_words_are_not_searched(talk: Talk, patch: dict[str, Any]) -> None:
    _, done = talk.ask(**patch)

    assert talk.searched == [] and "searched" not in done


def test_unclear_words_follow_the_judge(talk: Talk) -> None:
    talk.ask("성심당 어디에 있어?")

    assert talk.judged == ["성심당 어디에 있어?"] and talk.searched == []


def test_question_that_was_searched_is_not_passed_to_parents(
    talk: Talk, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs: list[str] = []

    def extract(settings: Settings, **kw: Any) -> TaskList:
        outputs.append(kw["output"].__name__)
        return TaskList(tasks=[])

    monkeypatch.setattr(llm, "complete_json", extract)
    talk.ask(familyId="f1")
    talk.ask(familyId="f1", canSearch=False)
    assert outputs == ["TaskList", "AskTaskList"]
