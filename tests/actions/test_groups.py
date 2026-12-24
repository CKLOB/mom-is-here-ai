"""켜서 더하는 묶음의 명령 (#237). 끄면 전과 같고, 켜도 시키지 않은 일은 만들지 않는다."""

import time
from typing import Any, get_args

import pytest
from pydantic import SecretStr, ValidationError

from app.actions.groups import (
    GROUPS,
    NO_GROUPS,
    asks_shared,
    can_change_rule,
    kinds_of,
    may_be_more,
    meant,
)
from app.actions.judge import IS_ORDER, question
from app.actions.orders import asks_to_share, to_parent
from app.actions.results import ActionResult, BaseKind, direct_answer, missing
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import PlanDraft, by_rule, draft_type, plan, system_prompt
from app.config import ActionGroup, Settings
from app.life import CAN_CHANGE
from evals.action_plan import AFTER, BLIND, CASES, MORE, NOW, Case, matches, request

ALL = frozenset(GROUPS)
SHARED_ASK = (
    "'얼룩 빼기' 노하우를 올릴까요? 검토를 거쳐 모든 사용자에게 공개돼요. "
    "내용: 과탄산소다를 물에 풀어"
)


def run(
    message: str,
    *drafts: dict[str, Any],
    groups: frozenset[Any] = ALL,
    pending: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> list[ActionCommand]:
    """drafts의 값은 slot의 글이다. 여러 개면 목록으로 쓴다."""
    commands = []
    for draft in drafts:
        said = [
            {"slot": slot, "text": text, "value": value}
            for slot, given in draft.items()
            if slot not in ("kind", "title", "all")
            for text, value in (
                (v if isinstance(v, tuple) else (v, ""))
                for v in (given if isinstance(given, list) else [given])
            )
        ]
        rest = {k: v for k, v in draft.items() if k in ("kind", "title", "all")}
        commands.append(rest | {"said": said})
    out = draft_type(ALL).model_validate({"commands": commands})
    req = PlanRequest.model_validate(
        {
            "message": message,
            "now": NOW,
            "pending": pending,
            "history": [{"role": r, "content": c} for r, c in history or []],
        }
    )
    return plan(req, lambda system, prompt: out, groups=groups).commands


def settings() -> Settings:
    return Settings(_env_file=None, service_token=SecretStr("test"))


def values(command: ActionCommand) -> dict[str, Any]:
    dumped = command.model_dump(mode="json", by_alias=True, exclude_none=True)
    return {k: v for k, v in dumped.items() if v is not False}


def test_nothing_changes_while_every_group_is_off() -> None:
    assert settings().action_groups == NO_GROUPS
    assert draft_type(NO_GROUPS) is PlanDraft
    assert question(NO_GROUPS) is IS_ORDER
    assert can_change_rule(NO_GROUPS) == CAN_CHANGE
    assert not any(kind in system_prompt() for kind in kinds_of(ALL))
    # 응답에도 새 칸이 생기지 않는다
    dumped = ActionCommand(kind="ADD_TASK", title="빨래").model_dump(by_alias=True)
    assert not {"body", "person", "amount", "dayOfMonth", "ingredients", "steps"} & dumped.keys()


def test_only_the_groups_that_are_on_reach_the_model() -> None:
    groups: frozenset[ActionGroup] = frozenset({"tip"})
    assert "ADD_TIP" in system_prompt(groups)
    assert "ADD_FAMILY_RECIPE" not in system_prompt(groups)
    with pytest.raises(ValidationError):
        draft_type(groups).model_validate({"commands": [{"kind": "ADD_POST"}]})


def test_groups_are_read_from_a_comma_separated_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACTION_GROUPS", "tip, recipe,")
    assert settings().action_groups == {"tip", "recipe"}
    monkeypatch.setenv("ACTION_GROUPS", "tips")
    with pytest.raises(ValidationError):
        settings()


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        (
            "수건은 식초 넣고 헹궈 이거 노하우로 올려줘",
            {"kind": "ADD_TIP", "title": "수건 헹구기", "body": "수건은 식초 넣고 헹궈"},
            {"kind": "ADD_TIP", "body": "수건은 식초 넣고 헹궈"},
        ),
        (
            "수건 냄새 노하우 지워줘",
            {"kind": "DELETE_TIP", "title": "수건 냄새"},
            {"kind": "DELETE_TIP", "title": "수건 냄새"},
        ),
        (
            "얼룩 빼기 노하우 저장해줘",
            {"kind": "SAVE_TIP", "title": "얼룩 빼기"},
            {"kind": "SAVE_TIP", "title": "얼룩 빼기"},
        ),
        (
            "가족 레시피에 된장찌개 올려줘. 재료는 두부 반 모랑 된장이고 두부를 썰어. 된장을 풀어",
            {
                "kind": "ADD_FAMILY_RECIPE",
                "title": "된장찌개",
                "ingredient": [("두부", "반 모"), ("된장", "두 숟갈")],
                "step": ["두부를 썰어", "된장을 풀어"],
            },
            {
                "kind": "ADD_FAMILY_RECIPE",
                "title": "된장찌개",
                "ingredients": [{"name": "두부", "quantity": "반 모"}, {"name": "된장"}],
                "steps": ["두부를 썰어", "된장을 풀어"],
            },
        ),
        (
            "이사 준비 가이드 만들어줘",
            {"kind": "ADD_GUIDE", "title": "이사 준비"},
            {"kind": "ADD_GUIDE", "title": "이사 준비"},
        ),
        (
            "이사 가이드에서 박스 구하기 체크해줘",
            {"kind": "CHECK_GUIDE_ITEM", "title": "이사", "item": "박스 구하기"},
            {"kind": "CHECK_GUIDE_ITEM", "title": "이사", "body": "박스 구하기"},
        ),
        (
            "월세 50만 원 매달 25일로 추가해줘",
            {"kind": "ADD_BILL", "title": "월세", "amount": "50만 원", "dayOfMonth": "25일"},
            {"kind": "ADD_BILL", "title": "월세", "amount": 500_000, "dayOfMonth": 25},
        ),
        ("월세 냈어", {"kind": "PAY_BILL", "title": "월세"}, {"kind": "PAY_BILL", "title": "월세"}),
        (
            "엄마한테 김치찌개에 설탕 넣는지 물어봐 줘",
            {"kind": "ASK_PARENT", "person": "엄마", "body": "김치찌개에 설탕 넣어?"},
            {"kind": "ASK_PARENT", "person": "엄마", "body": "김치찌개에 설탕 넣어?"},
        ),
        (
            "가족 소식에 오늘 김장했다고 올려줘",
            {"kind": "ADD_POST", "body": "오늘 김장했다"},
            {"kind": "ADD_POST", "body": "오늘 김장했다"},
        ),
        (
            "우유 두 개로 바꿔줘",
            {"kind": "UPDATE_SHOPPING", "title": "우유", "quantity": "두 개"},
            {"kind": "UPDATE_SHOPPING", "title": "우유", "quantity": "두 개"},
        ),
    ],
)
def test_order_becomes_a_command(
    message: str, draft: dict[str, Any], expected: dict[str, Any]
) -> None:
    [command] = run(message, draft)
    assert expected.items() <= values(command).items()


@pytest.mark.parametrize(
    ("message", "draft"),
    [
        ("수건은 식초 넣고 헹구면 좋더라", {"kind": "ADD_TIP", "title": "수건"}),
        ("노하우는 어떻게 올려?", {"kind": "ADD_TIP"}),
        ("어제 노하우 올려 줬어?", {"kind": "ADD_TIP"}),
        ("친구가 노하우 올려 달래", {"kind": "ADD_TIP"}),
        ("이 노하우 올릴까 말까", {"kind": "ADD_TIP"}),
        ("김치찌개 레시피 알려줘", {"kind": "ADD_FAMILY_RECIPE", "title": "김치찌개"}),
        ("된장찌개 끓였어 두부 넣고", {"kind": "ADD_FAMILY_RECIPE", "title": "된장찌개"}),
        ("이사 준비 어떻게 해?", {"kind": "ADD_GUIDE", "title": "이사 준비"}),
        ("엄마한테 물어봤어", {"kind": "ASK_PARENT", "person": "엄마"}),
        ("엄마한테 물어봐야겠다", {"kind": "ASK_PARENT", "person": "엄마"}),
        ("엄마, 내 질문에 답해 줘", {"kind": "ANSWER_PARENT"}),
        ("오늘 가족이랑 밥 먹었어", {"kind": "ADD_POST", "body": "가족이랑 밥 먹었어"}),
        ("지난달 월세 냈어", {"kind": "PAY_BILL", "title": "월세"}),
        ("월세 내야 해", {"kind": "PAY_BILL", "title": "월세"}),
        ("월세가 50만 원이야", {"kind": "ADD_BILL", "title": "월세", "amount": "50만 원"}),
        ("화분에 물 줬어", {"kind": "CHECK_GUIDE_ITEM", "item": "화분에 물"}),
    ],
)
def test_story_or_question_never_becomes_a_command(message: str, draft: dict[str, Any]) -> None:
    assert run(message, draft) == []


MORE_CASES = [c for cases in MORE.values() for c in cases]


@pytest.mark.parametrize("case", [c for c in MORE_CASES if c.expected], ids=lambda c: c.message)
def test_rules_send_every_new_order_to_the_model(case: Case) -> None:
    decided = by_rule(request(case), ALL)
    assert decided is None or matches(decided, case.expected)


@pytest.mark.parametrize("case", [c for c in MORE_CASES if not c.expected], ids=lambda c: c.message)
def test_guards_drop_every_new_kind_the_model_makes_up(case: Case) -> None:
    for kind in kinds_of(ALL):
        assert run(case.message, {"kind": kind, "title": case.message[:20]}) == [], kind


@pytest.mark.parametrize(
    ("message", "draft", "expected"),
    [
        # 운영 모델이 실제로 낸 것
        ("냄비 닦기 노하우 저장해줘", ("ADD_TASK", "냄비 닦기"), ("SAVE_TIP", "냄비 닦기")),
        (
            "냄비 닦기 노하우 저장해줘",
            ("ADD_TASK", "냄비 닦기 노하우 저장"),
            ("SAVE_TIP", "냄비 닦기"),
        ),
        (
            "냄비 닦기 노하우 저장 취소해줘",
            ("DELETE_TASK", "냄비 닦기"),
            ("UNSAVE_TIP", "냄비 닦기"),
        ),
        ("냄비 닦기 노하우 올려줘", ("ADD_TASK", "냄비 닦기 노하우"), ("ADD_TIP", "냄비 닦기")),
        (
            "냄비 닦기 노하우 제목을 냄비 광내기로 고쳐줘",
            ("UPDATE_EVENT", "냄비 닦기"),
            ("UPDATE_TIP", "냄비 닦기"),
        ),
        ("냄비 닦기 노하우 지워줘", ("DELETE_TASK", "냄비 닦기"), ("DELETE_TIP", "냄비 닦기")),
        (
            "냄비 닦기 가족 팁으로 올려줘",
            ("ADD_TASK", "냄비 닦기"),
            ("ADD_FAMILY_RECIPE", "냄비 닦기"),
        ),
        (
            "김치찌개 레시피 지워줘",
            ("DELETE_TASK", "김치찌개"),
            ("DELETE_FAMILY_RECIPE", "김치찌개"),
        ),
        ("이사 준비 가이드 만들어줘", ("ADD_TASK", "이사 준비"), ("ADD_GUIDE", "이사 준비")),
        ("고정 지출에 넷플릭스 추가해줘", ("ADD_SHOPPING", "넷플릭스"), ("ADD_BILL", "넷플릭스")),
        ("김장했다고 올린 소식 지워줘", ("DELETE_EVENT", "김장"), ("DELETE_POST", "김장")),
        ("Save the pan cleaning tip", ("ADD_TASK", "pan cleaning"), ("SAVE_TIP", "pan cleaning")),
        ("鍋磨きのコツを保存して", ("ADD_TASK", "鍋磨き"), ("SAVE_TIP", "鍋磨き")),
        (
            "수건은 식초로 헹궈. 이거 노하우로 올려줘",
            ("ADD_TASK", "수건 식초로 헹구기"),
            ("ADD_TIP", None),
        ),
        # 글에 든 "지워", "저장"은 시킨 말이 아니다
        ("노하우에 옷 얼룩 지워지는 법 올려줘", ("ADD_TASK", "옷 얼룩"), ("ADD_TIP", "옷 얼룩")),
        ("노하우에 반찬 저장하는 법 올려줘", ("ADD_TASK", "반찬"), ("ADD_TIP", "반찬")),
        # 무엇으로 바꿀지 정할 수 없으면 하지 않는다
        ("김치찌개 레시피 저장해줘", ("ADD_TASK", "김치찌개"), None),
        ("이사 가이드에서 박스 구하기 체크해줘", ("COMPLETE_TASK", "박스 구하기"), None),
    ],
)
def test_order_for_a_group_never_becomes_other_work(
    message: str, draft: tuple[str, str], expected: tuple[str, str | None] | None
) -> None:
    got = [(c.kind, c.title) for c in run(message, {"kind": draft[0], "title": draft[1]})]
    assert got == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("message", "kind", "title"),
    [
        ("노하우 글 쓰기 할 일에 넣어줘", "ADD_TASK", "노하우 글 쓰기"),
        ("노하우 저장하기 할 일에 추가해줘", "ADD_TASK", "노하우 저장하기"),
        ("내일 노하우 올리기 추가해줘", "ADD_TASK", "노하우 올리기"),
        ("이사 가이드 읽기 추가해줘", "ADD_TASK", "이사 가이드 읽기"),
        ("가이드북 추가해줘", "ADD_SHOPPING", "가이드북"),
        ("레시피에 나온 두부 추가해줘", "ADD_SHOPPING", "두부"),
        ("레시피에 있는 두부 장보기에 넣어줘", "ADD_SHOPPING", "두부"),
        ("월세 내기 추가해줘", "ADD_TASK", "월세 내기"),
        ("냄비 닦기 노하우 저장해주고 우유 추가해줘", "ADD_SHOPPING", "우유"),
        ("냄비 닦기 노하우 저장해줘 내일 3시에 치과 넣어줘", "ADD_EVENT", "치과"),
        ("냄비 닦기 노하우 저장해줘. 우유도", "ADD_SHOPPING", "우유"),
        ("이거 노하우로 올려줘. 월세 냈어", "COMPLETE_TASK", "월세"),
        ("Remind me to post a tip tomorrow", "ADD_TASK", "post a tip"),
    ],
)
def test_work_that_only_mentions_a_group_is_kept(message: str, kind: str, title: str) -> None:
    assert [(c.kind, c.title) for c in run(message, {"kind": kind, "title": title})] == [
        (kind, title)
    ]


BASE_KINDS = [k for k in get_args(BaseKind) if k not in ("CONFIRM", "CANCEL", "UNDO")]
NAMED_ORDERS = [
    c
    for name in ("tip", "recipe", "guide", "bill", "post")
    for c in MORE[name]
    if c.expected and not c.pending and "월세" not in c.message and "관리비" not in c.message
]


@pytest.mark.parametrize("case", NAMED_ORDERS, ids=lambda c: c.message)
def test_no_new_order_can_come_out_as_other_work(case: Case) -> None:
    for kind in BASE_KINDS:
        for want in case.expected:
            title = (want["title"] or "").strip("*") or case.message[:10]
            got = run(case.message, {"kind": kind, "title": title})
            assert not {c.kind for c in got} & set(get_args(BaseKind)), kind


@pytest.mark.parametrize(
    "case", [c for c in (*CASES, *BLIND, *AFTER) if c.expected], ids=lambda c: c.message
)
def test_old_orders_are_not_taken_for_a_group(case: Case) -> None:
    for want in case.expected:
        assert meant((want["title"] or "").split("|")[0], case.message, ALL) is None


def test_wrong_kind_beside_the_right_one_is_dropped() -> None:
    drafts = [{"kind": k, "title": "냄비 닦기"} for k in ("ADD_TASK", "SAVE_TIP")]
    assert [c.kind for c in run("냄비 닦기 노하우 저장해줘", *drafts)] == ["SAVE_TIP"]


def test_group_that_is_off_changes_nothing() -> None:
    draft = {"kind": "ADD_TASK", "title": "냄비 닦기"}
    for groups in (NO_GROUPS, frozenset({"guide"})):
        got = run("냄비 닦기 노하우 저장해줘", draft, groups=frozenset(groups))
        assert [c.kind for c in got] == ["ADD_TASK"]


def test_answer_quoted_with_rago_is_sent() -> None:
    [command] = run(
        "엄마 질문에 밥 잘 먹고 있어라고 답장해 줘",
        {"kind": "ANSWER_PARENT", "person": "엄마", "body": "밥 잘 먹고 있어"},
    )
    assert (command.body, command.person) == ("밥 잘 먹고 있어", "엄마")


def test_quantity_the_model_left_in_the_name_is_split() -> None:
    [command] = run(
        "가족 레시피에 된장찌개 올려줘. 재료는 두부 반 모랑 된장이야. 두부를 썰어. 된장을 풀어",
        {
            "kind": "ADD_FAMILY_RECIPE",
            "title": "된장찌개",
            "ingredient": ["두부 반 모", "된장"],
            "step": ["두부를 썰어", "된장을 풀어"],
        },
    )
    assert values(command)["ingredients"] == [
        {"name": "두부", "quantity": "반 모"},
        {"name": "된장"},
    ]


def test_words_the_user_did_not_say_are_not_posted() -> None:
    [command] = run(
        "수건은 식초 넣고 헹궈 노하우로 올려줘",
        {"kind": "ADD_TIP", "title": "수건", "body": "수건은 식초 넣고 헹구고 햇볕에 말려"},
    )
    assert command.body is None


def test_what_the_ai_said_is_not_posted_as_the_users_words() -> None:
    [command] = run(
        "방금 말한 거 노하우로 올려줘",
        {"kind": "ADD_TIP", "title": "수건", "body": "수건은 삶으면 좋아"},
        history=[("user", "수건 냄새 어떻게 빼?"), ("assistant", "수건은 삶으면 좋아")],
    )
    assert command.body is None


def test_words_said_over_several_turns_are_gathered() -> None:
    [command] = run(
        "방금 말한 거 노하우로 올려줘",
        {"kind": "ADD_TIP", "title": "행주 삶기", "body": "행주는 삶아. 햇볕에 말려."},
        history=[("user", "행주는 삶아"), ("assistant", "그렇구나"), ("user", "햇볕에 말려")],
    )
    assert command.body == "행주는 삶아. 햇볕에 말려."


def test_family_tip_is_never_published_to_everyone() -> None:
    message = "수건은 식초 넣고 헹궈 이거 가족한테 팁으로 올려줘"
    draft = {"kind": "ADD_TIP", "title": "수건", "body": "수건은 식초 넣고 헹궈"}
    assert [c.kind for c in run(message, draft)] == ["ADD_FAMILY_RECIPE"]
    assert run(message, draft, groups=frozenset({"tip"})) == []


def test_changing_a_part_does_not_replace_the_whole_text() -> None:
    [command] = run(
        "된장찌개 레시피에 두부 추가해서 고쳐줘",
        {"kind": "UPDATE_FAMILY_RECIPE", "title": "된장찌개", "ingredient": [("두부", "")]},
    )
    assert command.ingredients is None


@pytest.mark.parametrize(
    ("message", "kinds"),
    [
        ("응", ["CONFIRM"]),
        ("응 제목은 얼룩 지우기로 해서 올려줘", ["ADD_TIP"]),
        ("음 글쎄", []),
        ("아니 하지 마", ["CANCEL"]),
    ],
)
def test_shared_thing_is_confirmed_only_by_a_plain_yes(message: str, kinds: list[str]) -> None:
    drafts: list[dict[str, Any]] = [
        {"kind": "CONFIRM"},
        {"kind": "ADD_TIP", "title": "얼룩 지우기"},
    ]
    if message == "음 글쎄":
        drafts = [{"kind": "CONFIRM"}]
    assert asks_shared(SHARED_ASK)
    assert [c.kind for c in run(message, *drafts, pending=SHARED_ASK)] == kinds


def result(kind: str, status: str, text: str, **rest: Any) -> ActionResult:
    return ActionResult.model_validate({"kind": kind, "status": status, "text": text} | rest)


def test_answer_to_what_to_write_is_the_text_itself() -> None:
    asked = direct_answer([result("ADD_TIP", "INVALID", "올릴 내용을 알려 주세요.")], "ko")
    assert asked is not None
    [command] = run(
        "과탄산소다를 물에 풀어서 담가 둬",
        {"kind": "ADD_TIP", "title": "얼룩", "body": "과탄산소다로 얼룩을 말끔히 지우세요"},
        history=[("user", "얼룩 빼는 노하우 올려줘"), ("assistant", asked)],
    )
    assert (command.kind, command.body) == ("ADD_TIP", "과탄산소다를 물에 풀어서 담가 둬")


@pytest.mark.parametrize("language", ["ko", "en", "ja"])
def test_shared_question_keeps_the_servers_words(language: Any) -> None:
    said = direct_answer([result("ADD_TIP", "NEEDS_CONFIRM", SHARED_ASK)], language)
    assert said is not None
    assert SHARED_ASK in said
    # 길어도 자르지 않는다. 듣지 못한 내용을 확인하게 된다
    long = SHARED_ASK + " 담가 둬" * 100 + " 고치면 되돌릴 수 없어요."
    assert long in (direct_answer([result("ADD_TIP", "NEEDS_CONFIRM", long)], language) or "")


@pytest.mark.parametrize(
    ("kind", "text", "key"),
    [
        ("ADD_TIP", "올릴 내용을 알려 주세요.", "body"),
        ("ADD_TIP", "어떤 노하우인지 이름을 알려 주세요.", "title"),
        (
            "ADD_FAMILY_RECIPE",
            "레시피면 재료와 만드는 순서를, 팁이면 내용을 알려 주세요.",
            "recipe",
        ),
        ("UPDATE_TIP", "무엇을 어떻게 바꿀지 알려 주세요.", "rewrite"),
        ("UPDATE_SHOPPING", "무엇을 어떻게 바꿀지 알려 주세요.", "edit"),
        ("UPDATE_EVENT", "무엇을 어떻게 바꿀지 알려 주세요.", "change"),
        ("ADD_GUIDE", "어떤 가이드인지 이름을 알려 주세요.", "ADD_GUIDE"),
    ],
)
def test_missing_value_asks_one_thing(kind: str, text: str, key: str) -> None:
    assert missing(result(kind, "INVALID", text)) == key


def test_long_words_do_not_hang() -> None:
    started = time.perf_counter()
    for text in ("노하우 저장 " * 2000, "레시피에 " * 2400, "save " * 2400, "コツ" * 6000):
        meant("노하우", text, ALL)
    for text in ("엄마한테 " * 2400, "가" * 12000, "post " * 2400, "母に" * 4000, "가족 " * 4000):
        to_parent(text)
        asks_to_share(text)
        may_be_more(text, ALL)
        asks_shared(text)
        by_rule(
            PlanRequest.model_validate({"message": text[:2000], "now": NOW}),
            ALL,
        )
    assert time.perf_counter() - started < 2
