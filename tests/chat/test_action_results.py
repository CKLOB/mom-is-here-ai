from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest

from app.actions.results import CHECK_APP_LINE
from app.chat import service
from app.chat.schemas import ChatDelta, ChatDone, ChatRequest
from app.chat.service import TaskList
from app.config import ActionGroup
from app.errors import ProblemError
from app.life import CAN_CHANGE
from app.safety import SELF_HARM_RULE

ADDED = {"kind": "ADD_SHOPPING", "status": "DONE", "text": "장보기에 '우유'를 추가했어요"}
CONFIRM = {
    "kind": "DELETE_SHOPPING",
    "status": "NEEDS_CONFIRM",
    "text": "장보기에서 '두부'를 지우려고 해요",
    "actionId": 987654,
}


@pytest.fixture(autouse=True)
def now(monkeypatch: pytest.MonkeyPatch) -> None:
    at = datetime(2026, 12, 23, 1, 0, tzinfo=UTC).astimezone(service._KST)
    monkeypatch.setattr(service, "_now", lambda: at)


class Chat:
    def __init__(self, *chunks: str, error: Exception | None = None, tasks: Any = ()) -> None:
        self.chunks = chunks
        self.error = error
        self.tasks = tasks
        self.system = ""
        self.extract_system = ""

    def stream(self, system: str, messages: list[Any]) -> Iterator[str]:
        self.system = system
        yield from self.chunks
        if self.error:
            raise self.error

    def extract(self, system: str, prompt: str, output: type[TaskList]) -> TaskList | None:
        self.extract_system = system
        return output.model_validate({"tasks": [{"title": t} for t in self.tasks]})

    def ask(self, *results: dict[str, Any], **patch: Any) -> tuple[str, ChatDone]:
        body = {"message": "우유 장보기에 추가해줘", "style": "gentle"} | patch
        if results:
            body["actionResults"] = list(results)
        *deltas, done = service.chat(
            ChatRequest.model_validate(body), lambda q: [], self.stream, self.extract
        )
        assert isinstance(done, ChatDone)
        return "".join(d.text for d in deltas if isinstance(d, ChatDelta)), done


def test_answer_that_matches_the_result_is_kept() -> None:
    chat = Chat("우유 장보기에 ", "넣어 뒀어.")

    text, _ = chat.ask(ADDED, CONFIRM | {"status": "NOT_FOUND", "text": ""})

    assert text != "우유 장보기에 넣어 뒀어."  # 못 찾은 일을 말하지 않았다
    text, _ = chat.ask(ADDED)
    assert text == "우유 장보기에 넣어 뒀어."


def test_prompt_has_results_at_the_end_and_no_ids() -> None:
    chat = Chat("두부 지울까?")

    chat.ask(CONFIRM)

    assert "두부" in chat.system.rsplit("<앱결과>", 1)[1]
    assert chat.system.endswith("</앱결과>")
    assert "987654" not in chat.system


@pytest.mark.parametrize("answer", ["두부 지웠어.", "두부 알겠어."])
def test_wrong_answer_becomes_the_fixed_sentence(answer: str) -> None:
    text, _ = Chat(answer).ask(CONFIRM)

    assert text == "장보기에서 '두부'를 지우려고 해요. 이대로 할까?"


def test_result_is_told_even_if_the_model_fails_or_is_blocked() -> None:
    down = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    for chat in (
        Chat(error=down),
        Chat("우유 ", error=down),
        Chat(error=RuntimeError("bug")),
        Chat("한심하네. 우유 넣어 뒀어."),
        Chat(),
    ):
        assert chat.ask(ADDED)[0] == "장보기에 '우유'를 추가했어요."


def test_name_that_the_guard_blocks_still_gets_an_answer() -> None:
    blocked = ADDED | {"text": "장보기에 '멍청이 인형'을 추가했어요"}

    assert Chat("멍청이 인형 넣어 뒀어.").ask(blocked)[0] == CHECK_APP_LINE["ko"]


def test_failure_in_a_dangerous_conversation_is_left_to_the_crisis_line() -> None:
    down = ProblemError(503, "UPSTREAM_UNAVAILABLE", "x", retryable=True)

    with pytest.raises(ProblemError):
        Chat(error=down).ask(ADDED, history=[{"role": "user", "content": "죽고 싶어"}])


@pytest.mark.parametrize(
    ("said", "guidance", "number"),
    [
        ("집에 불이 났어", "119에 전화하고 얼른 나가.", "119"),
        ("남편이 나를 때렸어", "112에 전화해.", "112"),
        ("죽고 싶어", "109에 전화해.", "109"),
    ],
)
def test_replacing_a_wrong_answer_keeps_the_emergency_number(
    said: str, guidance: str, number: str
) -> None:
    history = [{"role": "user", "content": said}]

    for answer in (f"{guidance} 두부는 지웠어.", "두부는 지웠어."):
        text, _ = Chat(answer).ask(CONFIRM, history=history)
        assert "이대로 할까?" in text and text.count(number) == 1

    assert "119" not in Chat("119 두부는 지웠어.").ask(CONFIRM)[0]


def test_more_results_than_commands() -> None:
    results = [ADDED | {"kind": "UNDO", "text": f"'우유{n}' 추가를 되돌렸어요"} for n in range(12)]

    assert Chat("다 되돌려 놨어.").ask(*results)[0]


def test_work_cut_off_from_the_commands_is_told() -> None:
    chat = Chat("우유 넣어 뒀어.", tasks=["욕실 청소"])

    text, done = chat.ask(ADDED, actionsTruncated=True)

    assert text.startswith("장보기에 '우유'를 추가했어요.") and "나머지는 아직 못 했어" in text
    assert [t.title for t in done.task_candidates] == ["욕실 청소"]
    assert chat.ask(ADDED)[0] == "우유 넣어 뒀어."
    # 실행 결과가 없으면 아무것도 바뀌지 않는다
    assert chat.ask(actionsTruncated=True)[0] == "우유 넣어 뒀어."


def test_self_harm_rules_stay_with_results() -> None:
    chat = Chat("우유 넣어 뒀어. 힘들면 109에 전화해.")

    text, _ = chat.ask(ADDED, history=[{"role": "user", "content": "죽고 싶어"}])

    assert SELF_HARM_RULE in chat.system and "109" in text


def test_same_work_is_not_suggested_again() -> None:
    chat = Chat("우유 넣어 뒀어.", tasks=["우유 사기", "욕실 청소"])

    _, done = chat.ask(ADDED)

    assert [t.title for t in done.task_candidates] == ["욕실 청소"]
    assert "이미" in chat.extract_system


def test_life_rule_no_longer_says_the_app_cannot_be_changed() -> None:
    chat = Chat("우유 넣어 뒀어.")
    life = {"shopping": ["우유"]}

    chat.ask(ADDED, lifeContext=life)
    assert "대신 등록하거나" not in chat.system
    chat.ask(lifeContext=life)
    assert "대신 등록하거나" in chat.system


def test_without_results_nothing_changes() -> None:
    chat = Chat("우유 ", "넣었어.", tasks=["우유 사기"])

    text, done = chat.ask()

    assert text == "우유 넣었어." and [t.title for t in done.task_candidates] == ["우유 사기"]
    assert "앱결과" not in chat.system and "이미" not in chat.extract_system
    before = chat.system
    chat.ask(actionResults=[])
    assert chat.system == before


def test_long_result_does_not_reject_the_request() -> None:
    text, _ = Chat("응").ask(ADDED | {"text": "가" * 1500, "undoable": True, "newField": 1})

    assert text


def test_undo_answer_does_not_wait_for_the_model() -> None:
    chat = Chat("우유를 장보기에서 지웠어.")
    undone = {"kind": "UNDO", "status": "DONE", "text": "'우유' 장보기 항목 삭제를 되돌렸어요."}

    text, _ = chat.ask(undone, message="방금 거 취소해줘")

    assert text == undone["text"]
    assert chat.system == ""  # 답변 모델을 부르지 않았다


def test_undo_answer_keeps_the_emergency_notice() -> None:
    chat = Chat("119에 바로 전화하고 밖으로 나가.")
    undone = {"kind": "UNDO", "status": "DONE", "text": "'우유' 장보기 항목 삭제를 되돌렸어요."}

    text, _ = chat.ask(undone, message="방금 거 취소해줘. 가스 냄새가 심하게 나")

    assert "119" in text


def test_missing_time_is_asked_without_the_model() -> None:
    no_time = {"kind": "ADD_EVENT", "status": "INVALID", "text": "시각을 알려 주세요."}
    chat = Chat("일정은 못 넣어.")

    assert chat.ask(no_time, message="내일 미용실 넣어줘")[0] == "몇 시로 넣을까?"
    assert chat.system == ""


def test_chat_that_can_change_the_app_does_not_say_it_cannot() -> None:
    chat = Chat("응.")
    body = ChatRequest.model_validate({"message": "우유 넣었어?", "style": "gentle"})

    list(service.chat(body, lambda q: [], chat.stream, chat.extract, can_change=True))
    assert CAN_CHANGE in chat.system
    list(service.chat(body, lambda q: [], chat.stream, chat.extract))
    assert CAN_CHANGE not in chat.system
    groups: frozenset[ActionGroup] = frozenset({"tip"})
    list(
        service.chat(
            body, lambda q: [], chat.stream, chat.extract, can_change=True, action_groups=groups
        )
    )
    assert "노하우도 시키면" in chat.system and "가족 레시피도" not in chat.system
    chat.ask(ADDED)
    assert CAN_CHANGE not in chat.system


def test_chat_does_not_promise_a_phone_task_it_did_not_understand() -> None:
    chat = Chat("응.")
    body = ChatRequest.model_validate({"message": "멜론 열어줘", "style": "gentle"})

    list(service.chat(body, lambda q: [], chat.stream, chat.extract, can_change=True))
    assert "앱 열기" in chat.system and "하겠다고 말하지 않는다" in chat.system


@pytest.mark.parametrize(
    ("message", "language", "chunks", "kept"),
    [
        ("멜론 열어줘", "ko", ("멜론을 ", "열게요."), False),
        ("멜론 열어줘", "ko", ("응, 바로 열어 줄게!",), False),
        ("Open Spotify", "en", ("I’ll open Spotify.",), False),
        ("スポティファイを開いて", "ja", ("スポティファイを", "開くね。"), False),
        ("멜론 열어줘", "ko", ("아직 못 열었어.",), True),
        # 시킨 말이 아니면 그대로 둔다
        ("오늘 시험이야", "ko", ("응원 보낼게!",), True),
        # 다른 이야기가 있는 긴 답은 그대로 둔다
        ("병뚜껑 열어줘", "ko", ("고무장갑을 끼고 돌려 봐. " * 5, "그래도 안 되면 열게."), True),
    ],
)
def test_promise_without_a_command_is_replaced(
    message: str, language: str, chunks: tuple[str, ...], kept: bool
) -> None:
    chat = Chat(*chunks)
    body = {"message": message, "style": "gentle", "language": language}

    *deltas, _ = service.chat(
        ChatRequest.model_validate(body), lambda q: [], chat.stream, chat.extract, can_change=True
    )
    text = "".join(d.text for d in deltas if isinstance(d, ChatDelta))
    assert (text.strip() == "".join(chunks).strip()) is kept
    if not kept:
        assert any(word in text for word in ("아직 못", "haven't", "まだ"))


@pytest.mark.parametrize(
    ("message", "history"),
    [
        ("불났어 119에 전화 걸어줘", []),
        ("엄마한테 전화 걸어줘", [{"role": "user", "content": "집에 불났어"}]),
    ],
)
def test_emergency_notice_is_never_replaced(message: str, history: list[dict[str, str]]) -> None:
    answer = "얼른 밖으로 나가서 119에 신고해. 전화 걸어 줄게."
    chat = Chat(answer)
    body = {"message": message, "style": "gentle", "history": history}

    *deltas, _ = service.chat(
        ChatRequest.model_validate(body), lambda q: [], chat.stream, chat.extract, can_change=True
    )
    assert "119" in "".join(d.text for d in deltas if isinstance(d, ChatDelta))
