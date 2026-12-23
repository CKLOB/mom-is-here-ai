"""통화 요약을 server가 가져갈 때까지 두는 기능 (CKLOB/mom-is-here-server#227)."""

import json
import time
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.actions.results import ActionResult
from app.actions.schemas import ActionCommand, PlanResponse
from app.calls import memo
from app.calls.router import get_call_deps
from app.calls.service import CallMemoDraft, CallMemoFoodDraft
from app.chat.schemas import TaskCandidate
from app.config import Settings
from app.errors import ProblemError
from app.knowledge.schemas import FamilyKnowledgeHit
from app.life import MemoryFact
from app.main import app
from tests.calls.test_router import CTX, Fakes, client, connect, end, settings, start, ticket, use
from tests.test_life import LIFE

__all__ = ["client", "settings"]
DRAFT = CallMemoDraft(
    summary="저녁 메뉴를 정했다.",
    tasks=[TaskCandidate(title="장보기")],
    decisions=["내일 김치찌개 끓이기", " ", "한심한 일 그만하기"],
)


@pytest.fixture(autouse=True)
def _empty() -> Iterator[None]:
    memo._memos.clear()
    yield
    memo._memos.clear()


class MemoFakes(Fakes):
    """남기는 통화의 요약 호출을 따로 센다."""

    def __init__(self, *replies: Any) -> None:
        super().__init__(*replies)
        self.memo_calls: list[tuple[str, str]] = []
        self.memo_outputs: list[type[CallMemoDraft]] = []
        self.draft: CallMemoDraft | Exception = DRAFT

    def summarize_memo(
        self, system: str, prompt: str, output: type[CallMemoDraft]
    ) -> CallMemoDraft:
        self.memo_calls.append((system, prompt))
        self.memo_outputs.append(output)
        if isinstance(self.draft, Exception):
            raise self.draft
        return self.draft


def use_memo(fakes: MemoFakes) -> MemoFakes:
    app.dependency_overrides[get_call_deps] = lambda: replace(
        fakes.deps(), summarize_memo=fakes.summarize_memo
    )
    return fakes


def fetch(client: TestClient, sid: str = "call-7", user: str = "1", token: str = "token") -> Any:
    headers = {"Authorization": f"Bearer {token}", "X-User-Id": user}
    return client.get(f"/v1/call-summaries/{sid}", headers=headers)


def family_hit(item_id: str, score: float = 0.9) -> FamilyKnowledgeHit:
    return FamilyKnowledgeHit(
        id=item_id, kind="tip", title="팁", content="방법", ingredients=[], steps=[], score=score
    )


def use_family(fakes: MemoFakes, found: dict[str, list[FamilyKnowledgeHit]]) -> MemoFakes:
    """말마다 정해 둔 가족 지식을 찾는다."""
    app.dependency_overrides[get_call_deps] = lambda: replace(
        fakes.deps(),
        summarize_memo=fakes.summarize_memo,
        retrieve=lambda query, family_id: found[query],
    )
    return fakes


def talk(client: TestClient, said: str, *, hang_up: bool, ctx: str = CTX, **claims: Any) -> Any:
    """한마디 하고 끝낸다. hang_up이면 end 없이 끊는다."""
    claims = {"sid": "call-7", "sub": "1", "keepMemo": True} | claims
    with connect(client, ticket(ctx, **claims)) as ws:
        start(ws, ctx)
        ws.send_bytes(f"final:{said}".encode())
        ws.receive_bytes()
        time.sleep(0.05)
        if not hang_up:
            return end(ws)
        ws.close()
        time.sleep(0.1)  # 서버가 끊김을 처리할 시간
    return None


@pytest.mark.parametrize("hang_up", [False, True], ids=["end", "disconnect"])
def test_keeps_summary_and_decisions_when_call_ends_or_drops(
    client: TestClient, hang_up: bool
) -> None:
    fakes = use_memo(MemoFakes(["김치찌개 어때?"]))

    message = talk(client, "저녁 뭐 먹지", hang_up=hang_up)

    if message:
        assert message["summary"] == DRAFT.summary
        assert message["taskCandidates"] == [{"title": "장보기", "dueHint": None}]
        assert "decisions" not in message
    # 빈 것과 가드에 걸린 것은 뺀다. 요약 모델은 한 번만 부른다
    assert fetch(client).json() == {
        "summary": DRAFT.summary,
        "decisions": ["내일 김치찌개 끓이기"],
        "familyItemIds": [],
    }
    assert len(fakes.memo_calls) == 1 and fakes.summary_prompts == []


@pytest.mark.parametrize("hang_up", [False, True], ids=["end", "disconnect"])
def test_keeps_ids_of_family_items_given_to_any_answer(client: TestClient, hang_up: bool) -> None:
    """프롬프트에 넣은 가족 글은 답이 말했는지와 상관없이 근거로 남긴다. 점수가 낮아 넣지 않은 글은
    남기지 않는다."""
    found = {
        "저녁 뭐 먹지": [family_hit("12"), family_hit("13", score=0.1)],
        "그다음엔": [family_hit("9"), family_hit("12")],
    }
    use_family(MemoFakes(["글쎄."], ["그러게."]), found)

    with connect(client, ticket(CTX, sid="call-7", sub="1", keepMemo=True)) as ws:
        start(ws)
        for said in found:
            ws.send_bytes(f"final:{said}".encode())
            while "bytes" not in ws.receive():
                pass  # 앞 답의 지연 메시지
            time.sleep(0.05)
        if hang_up:
            ws.close()
            time.sleep(0.1)
        else:
            assert "familyItemIds" not in end(ws)  # 앱에는 주지 않는다

    assert fetch(client).json()["familyItemIds"] == ["12", "9"]


def test_dangerous_call_does_not_keep_family_items(client: TestClient) -> None:
    use_family(MemoFakes(["지금 안전해?"]), {"가스 냄새가 나": [family_hit("12")]})

    talk(client, "가스 냄새가 나", hang_up=True)

    assert fetch(client).json() == {"summary": "", "decisions": []}


@pytest.mark.parametrize("hang_up", [False, True], ids=["end", "disconnect"])
def test_ticket_without_keep_memo_behaves_as_before(client: TestClient, hang_up: bool) -> None:
    fakes = use_memo(MemoFakes(["김치찌개 어때?"]))

    talk(client, "저녁 뭐 먹지", hang_up=hang_up, keepMemo=False)

    assert fetch(client).status_code == 404
    assert fakes.memo_calls == [] and len(fakes.summary_prompts) == (0 if hang_up else 1)


@pytest.mark.parametrize("said", ["죽고 싶어", "가스 냄새가 나", "아빠가 때렸어"])
@pytest.mark.parametrize("hang_up", [False, True], ids=["end", "disconnect"])
def test_dangerous_call_leaves_nothing(client: TestClient, said: str, hang_up: bool) -> None:
    fakes = use_memo(MemoFakes(["지금 안전해?"]))

    talk(client, said, hang_up=hang_up)

    assert fetch(client).json() == {"summary": "", "decisions": []}
    assert fakes.memo_calls == []
    # 앱에 한 번 보여 주는 요약은 지금과 같고, 끊긴 통화는 요약 모델에 보내지 않는다
    assert len(fakes.summary_prompts) == (0 if hang_up else 1)


def test_self_harm_in_past_chat_also_leaves_nothing(client: TestClient) -> None:
    use_memo(MemoFakes(["그래."]))
    ctx = json.dumps({"style": "gentle", "history": [{"role": "user", "content": "죽고 싶어"}]})

    talk(client, "아까 그 얘기야", hang_up=False, ctx=ctx)

    assert fetch(client).json() == {"summary": "", "decisions": []}


def test_summary_failure_leaves_empty_memo(client: TestClient) -> None:
    fakes = use_memo(MemoFakes(["네."]))
    fakes.draft = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    talk(client, "저녁 뭐 먹지", hang_up=True)

    assert fetch(client).json() == {"summary": "", "decisions": []}


def test_only_the_server_can_fetch_the_callers_summary(client: TestClient) -> None:
    use_memo(MemoFakes(["김치찌개 어때?"]))
    talk(client, "저녁 뭐 먹지", hang_up=False)

    assert fetch(client, token="wrong").status_code == 401
    assert fetch(client, user="2").status_code == 404
    assert fetch(client, sid="call-8").status_code == 404
    assert client.get("/v1/calls/call-7").status_code == 404  # 앱에 열린 경로에는 없다


def test_memo_expires(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memo, "KEEP_SECONDS", 0)
    use_memo(MemoFakes(["김치찌개 어때?"]))

    talk(client, "저녁 뭐 먹지", hang_up=True)

    assert fetch(client).status_code == 404


def test_memo_is_never_logged(
    client: TestClient, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    fakes = use_memo(MemoFakes(["김치찌개 어때?"]))
    fakes.draft = ValueError("김치찌개")
    caplog.set_level("DEBUG")

    talk(client, "저녁 뭐 먹지", hang_up=True)

    assert "통화 요약을 남기지 못했다" in caplog.text and "김치찌개" not in caplog.text


def test_call_answers_with_life_context_and_keeps_english_in_titles(client: TestClient) -> None:
    life = LIFE | {"shopping": ["강아지have 사료"]}
    ctx = json.dumps({"style": "gentle", "history": [], "lifeContext": life}, ensure_ascii=False)
    fakes = use(Fakes(["강아지have 사료 사야지."]))

    with connect(client, ticket(ctx)) as ws:
        start(ws, ctx)
        ws.send_bytes("final:뭐 사야 해".encode())
        # 앱에 적어 둔 낱말은 섞인 영어로 보고 지우지 않는다
        assert ws.receive_bytes().decode() == "<강아지have 사료 사야지.>"
        end(ws)

    [(system, _)] = fakes.prompts
    assert "치과" in system and "여기 적힌 날씨는 알려 준다" in system


FOOD = CallMemoFoodDraft(
    summary="김밥 이야기를 했다.",
    tasks=[],
    decisions=[],
    memories=[
        MemoryFact(kind="FOOD_AVOID", value="오이"),
        MemoryFact(kind="FOOD_AVOID", value="고수"),  # 사용자가 하지 않은 말
    ],
)


@pytest.mark.parametrize("hang_up", [False, True], ids=["end", "disconnect"])
def test_call_keeps_what_the_user_said_about_themselves(client: TestClient, hang_up: bool) -> None:
    fakes = use_memo(MemoFakes(["빼고 싸자. 고수는 어때?"]))
    fakes.draft = FOOD

    talk(client, "나 오이 못 먹어. 원룸에 살아", hang_up=hang_up, remember=True)

    assert fetch(client).json()["memories"] == [
        {"kind": "HOME_TYPE", "value": "원룸"},
        {"kind": "FOOD_AVOID", "value": "오이"},
    ]
    # 요약과 한 번에 묻는다
    [(system, prompt)] = fakes.memo_calls
    assert "FOOD_AVOID" in system and "<사실>\n나 오이 못 먹어\n</사실>" in prompt
    assert fakes.memo_outputs == [CallMemoFoodDraft]


@pytest.mark.parametrize(
    ("said", "claims"),
    [("나 오이 못 먹어", {}), ("우리 엄마는 오이 못 먹어", {"remember": True})],
    ids=["off", "someone-else"],
)
def test_call_summary_is_unchanged_when_nothing_to_remember(
    client: TestClient, said: str, claims: dict[str, Any]
) -> None:
    fakes = use_memo(MemoFakes(["그래."]))
    fakes.draft = FOOD

    talk(client, said, hang_up=True, **claims)

    assert fetch(client).json() == {
        "summary": FOOD.summary,
        "decisions": [],
        "familyItemIds": [],
    }
    assert fakes.memo_outputs == [CallMemoDraft] and "FOOD_AVOID" not in fakes.memo_calls[0][0]


def test_dangerous_call_remembers_nothing(client: TestClient) -> None:
    use_memo(MemoFakes(["119에 전화해."]))

    talk(client, "가스 냄새가 나. 나 원룸에 살아", hang_up=True, remember=True)

    assert fetch(client).json() == {"summary": "", "decisions": []}


def test_home_is_kept_even_if_the_summary_fails(client: TestClient) -> None:
    fakes = use_memo(MemoFakes(["그래."]))
    fakes.draft = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    talk(client, "나 원룸에 살아", hang_up=True, remember=True)

    assert fetch(client).json()["memories"] == [{"kind": "HOME_TYPE", "value": "원룸"}]


def test_what_the_app_already_did_is_not_kept_as_a_decision(client: TestClient) -> None:
    """말로 시킨 일(#226)은 할 일과 정한 일에서 뺀다."""
    done = ActionResult(
        kind="ADD_EVENT", status="DONE", text="'치과'(12월 24일) 일정을 추가했어요."
    )
    fakes = MemoFakes(["답"], ["답"])
    fakes.draft = CallMemoDraft(
        summary="치과 일정을 넣었다.",
        tasks=[TaskCandidate(title="치과 가기"), TaskCandidate(title="장보기")],
        decisions=["내일 치과 가기", "내일 김치찌개 끓이기"],
    )

    async def act(sid: str, commands: Any) -> list[ActionResult]:
        assert sid == "call-7"
        return [done]

    app.dependency_overrides[get_call_deps] = lambda: replace(
        fakes.deps(),
        summarize_memo=fakes.summarize_memo,
        plan=lambda req: PlanResponse(commands=[ActionCommand(kind="ADD_EVENT", title="치과")]),
        act=act,
    )

    message = talk(client, "내일 치과 넣어줘", hang_up=False, canAct=True)

    assert message["taskCandidates"] == [{"title": "장보기", "dueHint": None}]
    assert fetch(client).json()["decisions"] == ["내일 김치찌개 끓이기"]
    assert "앱이 이미 처리했으니" in fakes.memo_calls[0][0]
