"""여러 말에 걸친 명령 (#235). 빠진 것을 되묻고, 다음 말을 앞에서 시킨 말과 합친다."""

from typing import Any

import pytest

from app.actions.orders import says_yes
from app.actions.results import ActionResult, direct_answer, fixed_answer
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import by_rule, plan
from app.language import Language
from evals.action_plan import CASES, FRESH_OTHERS, OTHERS, request
from tests.actions.test_plan import Model, req

SALON = "내일 미용실 일정 넣어줘"
SALON_AT = {"kind": "ADD_EVENT", "title": "미용실", "dateText": "내일", "timeText": "세 시"}


def invalid(text: str, kind: str = "ADD_EVENT") -> ActionResult:
    return ActionResult(kind=kind, status="INVALID", text=text)


NO_TIME = invalid("시각을 알려 주세요.")
NO_DATE = invalid("날짜를 알려 주세요.")
MILK = ActionResult(kind="ADD_SHOPPING", status="DONE", text="장보기에 '우유'를 추가했어요.")
ASK = ActionResult(
    kind="DELETE_SHOPPING", status="NEEDS_CONFIRM", text="장보기에서 '우유'를 지울까요?"
)


def asked(result: ActionResult, language: Language = "ko") -> str:
    answer = direct_answer([result], language)
    assert answer is not None
    return answer


def talk(*turns: str) -> list[dict[str, str]]:
    """사용자부터 번갈아 한 말."""
    return [{"role": ("user", "assistant")[n % 2], "content": t} for n, t in enumerate(turns)]


def follow(
    message: str, history: list[dict[str, str]], *drafts: dict[str, Any]
) -> list[ActionCommand]:
    return plan(req(message, history=history), Model(*drafts)).commands


# --- 되묻기 ---


@pytest.mark.parametrize(
    ("result", "ko"),
    [
        (NO_TIME, "몇 시로 넣을까?"),
        (NO_DATE, "며칠로 넣을까?"),
        (invalid("이름을 알려 주세요.", "ADD_SHOPPING"), "장보기에 뭐 넣어 줄까?"),
        (invalid("이름을 알려 주세요."), "무슨 일정 넣어 줄까?"),
        (invalid("어떤 할 일인지 이름을 알려 주세요.", "DELETE_TASK"), "어떤 거 말하는 거야?"),
        (invalid("언제로 미룰지 날짜를 알려 주세요.", "POSTPONE_TASK"), "며칠로 미룰까?"),
        (
            invalid("무엇을 어떻게 바꿀지 알려 주세요.", "UPDATE_EVENT"),
            "날짜나 시각을 언제로 바꿀까?",
        ),
    ],
)
def test_missing_value_is_asked_without_the_model(result: ActionResult, ko: str) -> None:
    assert direct_answer([result], "ko") == ko
    for language in ("en", "ja"):
        answer = direct_answer([result], language)
        assert answer and answer[-1] in "?？" and "n't" not in answer and "できな" not in answer


@pytest.mark.parametrize(
    "text",
    [
        "날짜나 시각이 올바르지 않아요.",
        "할 수 없는 일이라 하지 않았어요.",
        "지난 날짜로는 할 일을 추가할 수 없어요.",
        "종료 시각은 시작 시각보다 늦어야 합니다.",
    ],
)
def test_other_invalid_results_are_not_questions(text: str) -> None:
    assert direct_answer([invalid(text)], "ko") is None
    assert fixed_answer([invalid(text)], "ko") == f"{text} 이건 아직 못 했어."


def test_only_one_thing_is_asked() -> None:
    # 한 일을 먼저 말하고 묻는다
    assert direct_answer([NO_TIME, MILK], "ko") == f"{MILK.text} 몇 시로 넣을까?"
    for results in ([NO_TIME, NO_TIME], [NO_TIME, ASK]):
        answer = direct_answer(results, "ko")
        assert answer and "몇 시로" not in answer and "하나씩" in answer
        assert answer.count("?") == results.count(ASK)


# --- 앞 요청과 합치기 ---


@pytest.mark.parametrize(
    "message",
    [
        "세 시",
        "세시",
        "3시요",
        "음 세 시쯤",
        "세 시로 해줘",
        "미용실은 세 시야",
        "응 오후 세 시에 넣어줘",
        "3",
    ],
)
def test_time_joins_the_order_before(message: str) -> None:
    said = SALON_AT | {"timeText": "3" if message == "3" else "세 시"}
    if "세 시" not in message and message != "3":
        said["timeText"] = message.removesuffix("요")
    model = Model(said)
    said_now = req(message, history=talk(SALON, asked(NO_TIME)))

    [command] = plan(said_now, model).commands

    assert (command.kind, command.title) == ("ADD_EVENT", "미용실")
    assert (str(command.date), command.time) == ("2026-12-24", "15:00")
    [(_, prompt)] = model.calls
    assert f"<이번말>\n{SALON}\n{message}\n</이번말>" in prompt


@pytest.mark.parametrize(
    ("language", "order", "answer", "draft"),
    [
        (
            "en",
            "Add a haircut tomorrow",
            "around three",
            {"title": "haircut", "dateText": "tomorrow", "timeText": "three"},
        ),
        (
            "ja",
            "明日美容院の予定を入れて",
            "3時くらい",
            {"title": "美容院", "dateText": "明日", "timeText": "3時"},
        ),
    ],
)
def test_other_languages_join(
    language: Language, order: str, answer: str, draft: dict[str, Any]
) -> None:
    [command] = follow(answer, talk(order, asked(NO_TIME, language)), {"kind": "ADD_EVENT"} | draft)

    assert (str(command.date), command.time) == ("2026-12-24", "15:00")


def test_date_and_then_time() -> None:
    history = talk("미용실 일정 넣어줘", asked(NO_DATE), "내일", asked(NO_TIME))

    [command] = follow("세 시", history, SALON_AT)

    assert (str(command.date), command.time) == ("2026-12-24", "15:00")


def test_postponing_and_changing_join_too() -> None:
    no_day = invalid("언제로 미룰지 날짜를 알려 주세요.", "POSTPONE_TASK")
    for slot in ({"dateText": "모레"}, {"newDateText": "모레"}):
        draft = {"kind": "POSTPONE_TASK", "title": "빨래", **slot}
        [command] = follow("모레", talk("빨래 미뤄줘", asked(no_day)), draft)
        assert str(command.new_date) == "2026-12-25" and command.date is None
    no_change = invalid("무엇을 어떻게 바꿀지 알려 주세요.", "UPDATE_EVENT")
    draft = {"kind": "UPDATE_EVENT", "title": "치과", "timeText": "네 시"}
    [command] = follow("네 시", talk("치과 시간 바꿔줘", asked(no_change)), draft)
    assert (command.new_time, command.time) == ("16:00", None)


def test_names_join() -> None:
    no_name = invalid("이름을 알려 주세요.", "ADD_SHOPPING")
    drafts = [{"kind": "ADD_SHOPPING", "title": t} for t in ("우유", "계란")]

    commands = follow("우유랑 계란", talk("장보기에 넣어줘", asked(no_name)), *drafts)

    assert [c.title for c in commands] == ["우유", "계란"]


@pytest.mark.parametrize(
    "message",
    [
        "세 시에 비 온대?",
        "나 세 시까지 잤어",
        "세 시는 안 돼",
        "세 시에 친구 만나기로 했어",
        "배고파",
        "됐어",
        "됐어 그만둬",
        "그만둬",
        "아니 하지 마",
        "취소해줘",
        "그거 취소해줘",
        "방금 거 취소해줘",
    ],
)
def test_other_talk_or_giving_up_is_not_joined(message: str) -> None:
    history = talk(SALON, asked(NO_TIME))
    # 모델이 앞 요청을 되살려도 쓰지 않는다
    model = Model(SALON_AT)

    assert plan(req(message, history=history, canUndo=True), model).commands == []
    assert all(f"{SALON}\n{message}" not in prompt for _, prompt in model.calls)


@pytest.mark.parametrize("message", ["배고파", "몰라", "오늘 날씨 좋다", "뭐가 있지?", "됐어"])
def test_other_talk_is_not_a_name(message: str) -> None:
    no_name = asked(invalid("이름을 알려 주세요.", "ADD_SHOPPING"))
    model = Model({"kind": "ADD_SHOPPING", "title": "우유"})

    assert plan(req(message, history=talk("장보기에 넣어줘", no_name)), model).commands == []


def test_a_new_order_after_the_question_stands_alone() -> None:
    history = talk(SALON, asked(NO_TIME))

    [command] = follow("두부 장보기에 넣어줘", history, {"kind": "ADD_SHOPPING", "title": "두부"})

    assert command.title == "두부"


def test_an_old_question_or_a_dangerous_word_is_not_joined() -> None:
    model = Model(SALON_AT)
    old = talk(SALON, asked(NO_TIME), "배고파", "뭐라도 먹자.")

    plan(req("세 시", history=old), model)
    assert all(f"{SALON}\n" not in prompt for _, prompt in model.calls)
    assert by_rule(req("세 시", history=talk("죽고 싶어", "괜찮아?", SALON, asked(NO_TIME)))) == []


def test_only_the_missing_order_is_carried_out() -> None:
    order = "우유 장보기에 넣고 내일 미용실 일정 넣어줘"
    history = talk(order, f"{MILK.text} {asked(NO_TIME)}")
    milk = {"kind": "ADD_SHOPPING", "title": "우유"}

    assert [c.title for c in follow("세 시", history, milk, SALON_AT)] == ["미용실"]

    dentist = {"kind": "ADD_EVENT", "title": "치과", "dateText": "내일", "timeText": "두 시"}
    history = talk(
        "내일 두 시 치과랑 내일 미용실 일정 넣어줘",
        f"'치과'(12월 24일 14:00~15:00) 일정을 추가했어요. {asked(NO_TIME)}",
    )
    assert [c.title for c in follow("세 시", history, dentist, SALON_AT)] == ["미용실"]
    # 어느 것의 시각인지 모르면 하지 않는다
    other = SALON_AT | {"title": "일정"}
    assert follow("세 시", talk(SALON, asked(NO_TIME)), SALON_AT, other) == []


# --- 물건만 이어 말하기 ---


@pytest.mark.parametrize(
    ("message", "titles"),
    [
        ("계란도", ["계란"]),
        ("그리고 계란이랑", ["계란"]),
        ("아 그리고 계란이랑 두부도", ["계란", "두부"]),
        ("and eggs", ["eggs"]),
        ("卵も", ["卵"]),
    ],
)
def test_more_items_go_on_with_the_adding(message: str, titles: list[str]) -> None:
    history = talk("우유 장보기에 넣어줘", MILK.text)
    # 앞에서 넣은 것을 다시 내도 두 번 넣지 않는다
    drafts = [{"kind": "ADD_SHOPPING", "title": t} for t in ["우유", *titles]]

    assert by_rule(req(message, history=history)) is None
    assert [c.title for c in follow(message, history, *drafts)] == titles
    more = [*history, *talk(message, "넣어 뒀어.")]
    assert by_rule(req("양파도", history=more)) is None


@pytest.mark.parametrize(
    ("message", "history"),
    [
        ("나도", talk("우유 장보기에 넣어줘", MILK.text)),
        ("오늘도", talk("우유 장보기에 넣어줘", MILK.text)),
        ("그리고 고마워", talk("우유 장보기에 넣어줘", MILK.text)),
        ("그리고 졸려", talk("우유 장보기에 넣어줘", MILK.text)),
        ("엄마랑", talk("내일 3시에 치과 넣어줘", "넣어 뒀어. 누구랑 가?")),
        ("계란도", talk("우유 어디 둬?", "냉장고 안쪽에 둬.")),
        ("계란도", talk("우유 장보기에서 지워줘", "지웠어.")),
    ],
)
def test_items_that_do_not_go_on_with_adding(message: str, history: list[dict[str, str]]) -> None:
    assert by_rule(req(message, history=history)) == []


# --- 시킨 것 같은데 불분명한 말 ---


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("장보기에 좀 넣어줘", "ADD_SHOPPING"),
        ("할 일에 추가해줘", "ADD_TASK"),
        ("일정 하나 등록해줘", "ADD_EVENT"),
        ("장보기에서 빼줘", "DELETE_SHOPPING"),
        ("add something to my shopping list", "ADD_SHOPPING"),
        ("買い物リストに入れて", "ADD_SHOPPING"),
    ],
)
def test_order_without_a_thing_is_sent_empty_so_it_is_asked(message: str, kind: str) -> None:
    [command] = follow(message, [])

    assert command.model_dump(exclude_defaults=True) == {"kind": kind}


@pytest.mark.parametrize(
    "message",
    [
        "노래 불러줘",
        "찌개에 두부 넣어줘",
        "장보기 목록 보여줘",
        "일정에 뭐 있는지 알려줘",
        "밥 해줘",
    ],
)
def test_other_requests_are_not_asked_about(message: str) -> None:
    assert follow(message, []) == []


def test_plain_talk_is_never_asked_about() -> None:
    talks = [request(c) for c in CASES if not c.expected]
    talks += [req(m) for m in (*OTHERS, *FRESH_OTHERS)]

    assert [r.message for r in talks if plan(r, Model()).commands] == []


# --- 확인 대기 ---


@pytest.mark.parametrize(
    "message",
    [
        "어 지워줘",
        "응 빼 줘",
        "빼줘",
        "응 그거 지워줘",
        "어 그래 없애줘",
        "yes delete it",
        "うん、消して",
    ],
)
def test_saying_the_same_work_again_confirms(message: str) -> None:
    assert by_rule(req(message, pending=ASK.text)) == [ActionCommand(kind="CONFIRM")]


@pytest.mark.parametrize(
    "message", ["두부 지워줘", "응 두부 빼 줘", "다른 거 지워줘", "다 지워줘", "바꿔줘"]
)
def test_another_target_does_not_confirm(message: str) -> None:
    assert not says_yes(message, ASK.text)


def test_the_verb_must_match_the_question() -> None:
    change = "'지우개 사기' 일정을 바꿀까요? 바꿀 값: 날짜 12월 25일"
    assert says_yes("응 바꿔줘", change) and says_yes("옮겨줘", change)
    assert not says_yes("지워줘", change)
    assert says_yes("미뤄줘", "'빨래' 할 일을 12월 25일로 미룰까요?")


def test_plan_request_is_unchanged_without_a_question() -> None:
    model = Model()
    plan(PlanRequest.model_validate(req("우유 추가해줘").model_dump()), model)
    assert "빠진 것" not in model.calls[0][1]


# --- 여러 번 이어 말하기 ---


ADD_MILK = "우유 장보기에 넣어줘"
DONE = "장보기에 넣어 뒀어."


def shopping(*titles: str, **said: str) -> list[dict[str, Any]]:
    return [{"kind": "ADD_SHOPPING", "title": t} | said for t in titles]


def test_the_model_sees_the_first_order_and_the_last_words_together() -> None:
    model = Model(*shopping("우유", "두부"))
    before = talk("안녕", "안녕!", ADD_MILK, DONE, "계란도", DONE)

    [command] = plan(req("두부도", history=before), model).commands

    prompt = model.calls[-1][1]
    # 이미 한 우유는 모델이 다시 내도 버린다
    assert command.title == "두부"
    assert f"<이번말>\n{ADD_MILK}\n두부도\n</이번말>" in prompt
    assert "사용자: 안녕" in prompt and "계란도" not in prompt


@pytest.mark.parametrize(
    ("order", "message", "new"),
    [
        (ADD_MILK, "딸기우유도", "딸기우유"),
        ("딸기우유 장보기에 넣어줘", "우유도", "우유"),
        (ADD_MILK, "그리고 저지방 우유", "저지방 우유"),
        ("Add milk to my shopping list", "oat milk too", "oat milk"),
        ("牛乳を買い物リストに入れて", "豆乳も", "豆乳"),
        ("卵を買い物リストに入れて", "卵豆腐も", "卵豆腐"),
    ],
)
def test_only_the_new_item_is_left_when_names_overlap(order: str, message: str, new: str) -> None:
    old = next(t for t in ("딸기우유", "우유", "milk", "牛乳", "卵") if t in order)

    for drafts in (shopping(old, new), shopping(new), shopping(old)):
        titles = [c.title for c in follow(message, talk(order, DONE), *drafts)]
        assert titles == [d["title"] for d in drafts if d["title"] == new]


def test_items_go_on_after_an_answered_question() -> None:
    no_name = asked(invalid("이름을 알려 주세요.", "ADD_SHOPPING"))
    history = talk("장보기에 넣어줘", no_name, "우유", DONE, "계란도", DONE)

    assert [c.title for c in follow("두부도", history, *shopping("우유", "계란", "두부"))] == [
        "두부"
    ]


def test_values_of_the_first_order_are_not_given_to_the_new_one() -> None:
    history = talk("우유 두 개 장보기에 넣어줘", DONE)
    [eggs] = follow("계란도", history, *shopping("계란", quantity="두 개"))
    assert (eggs.title, eggs.quantity) == ("계란", None)

    history = talk("내일 세 시에 미용실 일정 넣어줘", "넣어 뒀어.")
    dentist = {"kind": "ADD_EVENT", "title": "치과", "dateText": "내일", "timeText": "세 시"}
    [event] = follow("치과도", history, SALON_AT, dentist)
    assert (event.title, event.date, event.time) == ("치과", None, None)

    # 그러면 server가 묻고, 답은 새 일의 것이다
    history += talk("치과도", asked(NO_DATE), "모레", asked(NO_TIME))
    dentist |= {"dateText": "모레", "timeText": "네 시"}
    [event] = follow("네 시", history, SALON_AT, dentist)
    assert (event.title, str(event.date), event.time) == ("치과", "2026-12-25", "16:00")


def test_duty_and_reported_words_are_not_more_items() -> None:
    for message in ("그리고 계란 사야돼", "그리고 엄마가 계란 사오래"):
        assert follow(message, talk(ADD_MILK, DONE), *shopping("우유", "계란")) == []
