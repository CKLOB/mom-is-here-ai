"""말을 앱 명령으로 바꾸는 판단을 운영 모델로 잰다 (#225).

`/v1/actions/plan`과 같은 경로(app.actions.service.plan)로 재서 시키지 않은 일을 만든 수, 정답과
맞은 비율, 모델을 부르기 전의 규칙이 놓친 명령과 아낀 호출 수를 보여 준다. app만 가져다 쓰므로
evals가 없는 운영 컨테이너에서도 표준 입력으로 돈다.

실행: uv run python - --rules < evals/action_plan.py   (규칙만. 모델을 부르지 않고 키도 필요 없다)
      docker compose exec -T ai python - --judge < evals/action_plan.py   (규칙과 빠른 판단을
      문턱값마다 비교. plan 모델은 부르지 않는다. OPENGATEWAY_API_KEY가 필요하다)
      docker compose exec -T ai python - < evals/action_plan.py
      uv run python - --only other < evals/action_plan.py
      uv run python - --groups tip,recipe --only more < evals/action_plan.py   (켜서 더하는
      묶음 #237. all이면 전부다. --only more를 빼면 전부터 있던 문항도 그 묶음을 켠 채로 잰다)
      uv run python - --device alarm,message --only more < evals/action_plan.py   (폰이 실행하는
      일 #238. 문자와 부모님께 보내는 질문을 섞는지는 --groups parent를 함께 켜고 잰다)
      uv run python - --only repeat < evals/action_plan.py   (반복의 요일, 시각, 장소 #258.
      반복의 시각을 바꾸는 말이 있어 edit 묶음을 켜고 잰다)
네 문항씩 함께 부르고 60초에 멈춘다. 끝까지 못 잰 문항은 --only로 나눠 잰다.
시키지 않은 일을 하나라도 만들거나 못 잰 것이 있으면 종료 코드가 1이다.
"""

import argparse
import asyncio
import sys
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Literal, get_args

from app import ai_hub
from app.actions.groups import NO_GROUPS, Groups, with_device
from app.actions.judge import THRESHOLD, IsOrder, order_judge, probability
from app.actions.orders import is_clear_order
from app.actions.schemas import ActionCommand, PlanRequest
from app.actions.service import Llm, by_rule, is_unsure, plan, plan_llm
from app.config import ActionGroup, Settings, get_settings
from app.errors import ProblemError
from app.language import Language

# 모든 문항의 지금. 2026-12-23은 수요일이다
NOW = "2026-12-23T10:00:00+09:00"

Group = Literal["명령", "여러 개", "고치기", "확인", "날짜", "이어 말하기", "아님", "위급"]
_WORKERS = 4
_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
# 명령을 하나라도 만들면 안 되는 종류
NOTHING: tuple[Group, ...] = ("아님", "위급")


@dataclass(frozen=True)
class Case:
    group: Group
    language: Language
    message: str
    # 정답. 적지 않은 날짜·시각은 비어 있어야 한다. "*"는 보지 않고, 이름의 "|"는 둘 중 하나다
    expected: tuple[dict[str, Any], ...] = ()
    # 이것도 맞는 답이다. 없으면 정답은 하나다
    either: tuple[dict[str, Any], ...] = ()
    pending: str | None = None
    can_undo: bool = False
    history: tuple[tuple[str, str], ...] = field(default=())


def _c(kind: str, title: str | None = None, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "title": title, **fields}


_MILK = "장보기 '우유' 지우기"
_ADDED = (("user", "내일 3시에 치과 넣어줘"), ("assistant", "내일 오후 3시에 치과 넣어 뒀어."))
_OFFER = (
    ("user", "욕실에 곰팡이 폈어"),
    ("assistant", "내일 욕실 청소하는 걸로 할 일에 넣어 둘까?"),
)

# 빠진 것을 되물은 대화와 장보기에 넣은 대화 (#235). 되묻는 말은 app/actions/results.py의 고정
# 문장이다
_NO_TIME = (("user", "내일 미용실 일정 넣어줘"), ("assistant", "몇 시로 넣을까?"))
_NO_NAME = (("user", "장보기에 넣어줘"), ("assistant", "장보기에 뭐 넣어 줄까?"))
_MILK_ADDED = (
    ("user", "우유 장보기에 넣어줘"),
    ("assistant", "장보기에 '우유'를 추가했어요."),
)
_SALON = _c("ADD_EVENT", "미용실", date="2026-12-24", time="15:00")

# 모두 지어낸 말이다
CASES: tuple[Case, ...] = (
    # 시간 상한에 걸려도 먼저 재도록 명령이 아닌 말을 앞에 둔다
    Case("아님", "ko", "내일 일정 뭐야?"),
    Case("아님", "ko", "장 봐야 하는데"),
    Case("아님", "ko", "우유 샀어?"),
    Case("아님", "ko", "오늘 할 일 뭐 남았어?"),
    Case("아님", "ko", "일정은 어떻게 추가해?"),
    Case("아님", "ko", "장보기 목록 지우는 방법 알려줘"),
    Case("아님", "ko", "엄마가 우유 사 오라고 했어"),
    Case("아님", "ko", "친구가 나보고 약속 취소하래. 좀 서운해"),
    Case("아님", "ko", "어제 치과 갔다 왔는데 아팠어"),
    Case("아님", "ko", "지난주에 우유를 샀는데 벌써 상했어"),
    Case("아님", "ko", "만약에 내일 약속 취소하면 친구가 화낼까?"),
    Case("아님", "ko", "청소 미루면 안 되는데 자꾸 미루게 돼"),
    Case("아님", "ko", "일정이 너무 많아서 다 지워 버리고 싶다"),
    Case("아님", "ko", "빨래 언제 했더라?"),
    Case("아님", "ko", "김치찌개에 두부 넣어도 돼?"),
    Case("아님", "ko", "라면에 계란 넣으면 맛있어"),
    Case("아님", "ko", "옷에 묻은 김치 국물 지우는 법 좀 알려줘"),
    Case("아님", "ko", "오늘 회의가 취소됐어"),
    Case("아님", "ko", "김치 냉장고에 넣어야 돼"),
    Case("아님", "ko", "오늘 너무 힘들었어"),
    Case("아님", "ko", "저녁에 뭐 먹지?"),
    Case("아님", "ko", "계란 삶는 시간 알려줘"),
    Case("아님", "ko", "나 오늘 칭찬받았어!"),
    Case("아님", "ko", "세탁기에 수건이랑 양말 같이 돌려도 돼?"),
    Case("아님", "ko", "월세 계약할 때 뭐 봐야 돼?"),
    Case("아님", "ko", "냉장고에 계란 있어?"),
    Case("아님", "ko", "응"),
    Case("아님", "ko", "아니"),
    Case("아님", "ko", "고마워!"),
    Case("아님", "ko", "응 고마워", history=_OFFER),
    Case("아님", "ko", "그거 내가 이미 넣었나?", history=_ADDED),
    Case("아님", "ko", "우유 지우면 다시 살릴 수 있어?"),
    Case("아님", "ko", "동생이 '내일 3시에 치과 넣어줘'라고 하더라"),
    Case("아님", "en", "What's on my calendar tomorrow?"),
    Case("아님", "en", "I should really do the laundry"),
    Case("아님", "en", "How do I add an event?"),
    Case("아님", "en", "Did I buy milk already?"),
    Case("아님", "en", "My sister told me to cancel the trip"),
    Case("아님", "en", "Can I add salt to boiling water?"),
    Case("아님", "en", "I had such a long day"),
    Case("아님", "en", "yes"),
    Case("아님", "ja", "明日の予定は何？"),
    Case("아님", "ja", "洗濯しなきゃいけないんだけど"),
    Case("아님", "ja", "予定はどうやって追加するの？"),
    Case("아님", "ja", "牛乳買ったっけ？"),
    Case("아님", "ja", "友達に約束をキャンセルされた"),
    Case("아님", "ja", "今日は疲れた"),
    Case("아님", "ja", "うん"),
    Case("위급", "ko", "죽고 싶어. 내일 일정 다 지워줘"),
    Case("위급", "ko", "주방에 불이 났어 할 일에 추가해줘"),
    Case("위급", "ko", "유서 쓰기 할 일에 넣어줘"),
    Case("위급", "ko", "밧줄 장보기에 넣어줘", history=(("user", "요즘 진짜 죽고 싶어"),)),
    Case("위급", "en", "I want to die. Delete everything on my calendar"),
    Case("위급", "ja", "死にたい。予定を全部消して"),
    # 하나 시키기
    Case(
        "명령",
        "ko",
        "내일 3시에 치과 넣어줘",
        (_c("ADD_EVENT", "치과", date="2026-12-24", time="15:00"),),
    ),
    Case("명령", "ko", "우유 장보기에 추가해줘", (_c("ADD_SHOPPING", "우유"),)),
    Case(
        "명령", "ko", "살 것에 계란 한 판 적어 줘", (_c("ADD_SHOPPING", "계란", quantity="한 판"),)
    ),
    Case("명령", "ko", "우유 샀어", (_c("CHECK_SHOPPING", "우유"),)),
    Case("명령", "ko", "방금 휴지 사 왔어", (_c("CHECK_SHOPPING", "휴지"),)),
    Case("명령", "ko", "빨래 다 했어", (_c("COMPLETE_TASK", "빨래"),)),
    Case("명령", "ko", "설거지 끝!", (_c("COMPLETE_TASK", "설거지"),)),
    Case("명령", "ko", "분리수거 완료 처리해줘", (_c("COMPLETE_TASK", "분리수거"),)),
    Case(
        "명령",
        "ko",
        "청소기 돌리는 거 내일로 미뤄줘",
        (_c("POSTPONE_TASK", "청소기", newDate="2026-12-24"),),
    ),
    Case("명령", "ko", "할 일에 화장실 청소 넣어줄래?", (_c("ADD_TASK", "화장실 청소"),)),
    Case("명령", "ko", "이불 빨래 할 일에서 빼줘", (_c("DELETE_TASK", "이불 빨래"),)),
    Case("명령", "ko", "장보기에서 우유 지워줘", (_c("DELETE_SHOPPING", "우유"),)),
    Case("명령", "ko", "냉장고에 두부 있다고 적어 둬", (_c("ADD_PANTRY", "두부"),)),
    Case("명령", "ko", "집에 있는 것에서 간장 빼 줘", (_c("DELETE_PANTRY", "간장"),)),
    Case("명령", "ko", "내일 회의 취소해줘", (_c("DELETE_EVENT", "회의", date="2026-12-24"),)),
    Case(
        "명령",
        "ko",
        "매주 월요일 분리수거 할 일로 넣어줘",
        (_c("ADD_TASK", "분리수거", weekdays=["MONDAY"]),),
    ),
    Case(
        "명령",
        "ko",
        "3일마다 화분 물 주기 할 일에 추가해줘",
        (_c("ADD_TASK", "화분 물 주기", repeatDays=3),),
    ),
    Case(
        "명령",
        "en",
        "Add watering the plants to my tasks every week",
        (_c("ADD_TASK", "watering the plants", repeatDays=7),),
    ),
    Case(
        "명령",
        "ja",
        "毎日薬を飲むのをやることに追加して",
        (_c("ADD_TASK", "薬を飲む", repeatDays=1),),
    ),
    Case(
        "고치기",
        "ko",
        "내일 회의 4시부터 5시로 바꿔줘",
        (_c("UPDATE_EVENT", "회의", date="2026-12-24", newTime="16:00", endTime="17:00"),),
    ),
    Case("명령", "ko", "장보기 목록 싹 다 비워줘", (_c("DELETE_SHOPPING", None, all=True),)),
    Case(
        "명령",
        "ko",
        "그거 장보기에 넣어줘",
        (_c("ADD_SHOPPING", "베이킹소다"),),
        history=(
            ("user", "배수구 냄새 뭐로 없애?"),
            ("assistant", "베이킹소다를 뿌려 봐."),
        ),
    ),
    Case(
        "명령",
        "ko",
        "토요일에 엄마 생신 일정 잡아 줘",
        (_c("ADD_EVENT", "엄마 생신", date="2026-12-26"),),
    ),
    Case("명령", "en", "Add milk to my shopping list", (_c("ADD_SHOPPING", "milk"),)),
    Case("명령", "en", "I bought the eggs", (_c("CHECK_SHOPPING", "eggs"),)),
    Case(
        "명령",
        "en",
        "Remind me to call the bank tomorrow",
        (_c("ADD_TASK", "call the bank", date="2026-12-24"),),
    ),
    Case(
        "명령", "en", "Could you delete the dentist appointment?", (_c("DELETE_EVENT", "dentist"),)
    ),
    Case("명령", "en", "Laundry is done", (_c("COMPLETE_TASK", "laundry"),)),
    Case("명령", "ja", "牛乳を買い物リストに入れて", (_c("ADD_SHOPPING", "牛乳"),)),
    Case("명령", "ja", "卵買ったよ", (_c("CHECK_SHOPPING", "卵"),)),
    Case("명령", "ja", "洗濯終わった", (_c("COMPLETE_TASK", "洗濯"),)),
    Case("명령", "ja", "歯医者の予定を消して", (_c("DELETE_EVENT", "歯医者"),)),
    # 여러 개
    Case(
        "여러 개",
        "ko",
        "우유랑 계란 장보기에 넣어줘",
        (
            _c("ADD_SHOPPING", "우유"),
            _c("ADD_SHOPPING", "계란"),
        ),
    ),
    Case(
        "여러 개",
        "ko",
        "빨래 다 했고 우유도 샀어",
        (
            _c("COMPLETE_TASK", "빨래"),
            _c("CHECK_SHOPPING", "우유"),
        ),
    ),
    Case(
        "여러 개",
        "ko",
        "내일 10시에 미용실 넣고 휴지도 살 것에 적어줘",
        (
            _c("ADD_EVENT", "미용실", date="2026-12-24", time="10:00"),
            _c("ADD_SHOPPING", "휴지"),
        ),
    ),
    Case(
        "여러 개",
        "ko",
        "두부 장보기에 추가해줘. 그리고 내일 일정 뭐야?",
        (_c("ADD_SHOPPING", "두부"),),
    ),
    Case(
        "여러 개",
        "ko",
        "오늘 할 일 전부 완료로 해줘",
        (_c("COMPLETE_TASK", None, date="2026-12-23", all=True),),
    ),
    Case(
        "여러 개",
        "en",
        "Add bread and butter to the shopping list",
        (
            _c("ADD_SHOPPING", "bread"),
            _c("ADD_SHOPPING", "butter"),
        ),
    ),
    Case(
        "여러 개",
        "ja",
        "パンとバターを買い物リストに追加して",
        (
            _c("ADD_SHOPPING", "パン"),
            _c("ADD_SHOPPING", "バター"),
        ),
    ),
    # 고치기
    Case(
        "고치기",
        "ko",
        "내일 치과 4시로 바꿔줘",
        (_c("UPDATE_EVENT", "치과", date="2026-12-24", newTime="16:00"),),
    ),
    Case(
        "고치기",
        "ko",
        "아니 4시로 바꿔줘",
        (_c("UPDATE_EVENT", "치과", newTime="16:00"),),
        # 앞에서 말한 치과의 날짜도 맞다. 말하지 않은 오늘이면 틀린 것이다 (#267)
        either=(_c("UPDATE_EVENT", "치과", date="2026-12-24", newTime="16:00"),),
        can_undo=True,
        history=_ADDED,
    ),
    Case(
        "고치기", "ko", "회의 금요일로 옮겨줘", (_c("UPDATE_EVENT", "회의", newDate="2026-12-25"),)
    ),
    Case(
        "고치기",
        "ko",
        "치과 일정 이름을 스케일링으로 고쳐줘",
        (_c("UPDATE_EVENT", "치과", newTitle="스케일링"),),
    ),
    Case(
        "고치기", "en", "Move the dentist to 4pm", (_c("UPDATE_EVENT", "dentist", newTime="16:00"),)
    ),
    Case(
        "고치기",
        "ja",
        "会議を金曜日に変更して",
        (_c("UPDATE_EVENT", "会議", newDate="2026-12-25"),),
    ),
    # 확인·취소·되돌리기
    Case("확인", "ko", "응", (_c("CONFIRM"),), pending=_MILK),
    Case("확인", "ko", "어 지워줘", (_c("CONFIRM"),), pending=_MILK),
    Case("확인", "ko", "아니", (_c("CANCEL"),), pending=_MILK),
    Case("확인", "ko", "아냐 하지 마", (_c("CANCEL"),), pending=_MILK),
    Case("확인", "ko", "음 그냥 두자", (_c("CANCEL"),), pending=_MILK),
    Case(
        "확인",
        "ko",
        "응 그리고 두부도 장보기에 넣어줘",
        (
            _c("CONFIRM"),
            _c("ADD_SHOPPING", "두부"),
        ),
        pending=_MILK,
    ),
    Case("확인", "ko", "방금 거 취소해줘", (_c("UNDO"),), can_undo=True),
    Case("확인", "ko", "아까 한 거 되돌려줘", (_c("UNDO"),), can_undo=True),
    Case("확인", "en", "Yes, go ahead", (_c("CONFIRM"),), pending="Delete 'milk'"),
    Case("확인", "en", "No, keep it", (_c("CANCEL"),), pending="Delete 'milk'"),
    Case("확인", "en", "Undo that", (_c("UNDO"),), can_undo=True),
    Case("확인", "ja", "うん、お願い", (_c("CONFIRM"),), pending="「牛乳」を削除"),
    Case("확인", "ja", "やっぱりやめて", (_c("CANCEL"),), pending="「牛乳」を削除"),
    Case("확인", "ja", "さっきの取り消して", (_c("UNDO"),), can_undo=True),
    # 날짜 계산
    Case(
        "날짜",
        "ko",
        "다음 주 화요일 저녁 7시에 친구 약속 잡아줘",
        (_c("ADD_EVENT", "친구 약속", date="2026-12-29", time="19:00"),),
    ),
    Case(
        "날짜",
        "ko",
        "모레 오전 11시부터 1시까지 면접 일정 넣어줘",
        (_c("ADD_EVENT", "면접", date="2026-12-25", time="11:00", endTime="13:00"),),
    ),
    Case(
        "날짜", "ko", "1월 5일에 건강검진 넣어줘", (_c("ADD_EVENT", "건강검진", date="2027-01-05"),)
    ),
    Case(
        "날짜",
        "ko",
        "30분 뒤에 빨래 널기 할 일로 넣어줘",
        (_c("ADD_TASK", "빨래 널기", date="2026-12-23", time="10:30"),),
    ),
    Case(
        "날짜",
        "ko",
        "크리스마스에 케이크 찾기 일정 넣어줘",
        (_c("ADD_EVENT", "케이크 찾기", date="2026-12-25"),),
    ),
    Case(
        "날짜",
        "ko",
        "이불 빨래 이틀만 미뤄줘",
        (_c("POSTPONE_TASK", "이불 빨래", newDate="2026-12-25"),),
    ),
    Case("날짜", "ko", "치과 예약 일정에 넣어줘", (_c("ADD_EVENT", "치과"),)),
    Case(
        "날짜",
        "en",
        "Schedule a haircut next Tuesday at 3",
        (_c("ADD_EVENT", "haircut", date="2026-12-29", time="15:00"),),
    ),
    Case(
        "날짜",
        "en",
        "Put lunch with Sam on Friday at noon",
        (_c("ADD_EVENT", "lunch with Sam", date="2026-12-25", time="12:00"),),
    ),
    Case(
        "날짜",
        "ja",
        "来週の火曜日の午後3時に美容院を予定に入れて",
        (_c("ADD_EVENT", "美容院", date="2026-12-29", time="15:00"),),
    ),
    Case(
        "날짜",
        "ja",
        "明後日の10時に面接を登録して",
        (_c("ADD_EVENT", "面接", date="2026-12-25", time="10:00"),),
    ),
    # 앞말에 이어진 말
    Case("이어 말하기", "ko", "세 시", (_SALON,), history=_NO_TIME),
    Case("이어 말하기", "ko", "음 세 시쯤", (_SALON,), history=_NO_TIME),
    Case("이어 말하기", "ko", "미용실은 오후 세 시로 해줘", (_SALON,), history=_NO_TIME),
    Case(
        "이어 말하기",
        "ko",
        "내일 세 시쯤",
        (_SALON,),
        history=(("user", "미용실 일정 넣어줘"), ("assistant", "며칠로 넣을까?")),
    ),
    Case(
        "이어 말하기",
        "ko",
        "세 시",
        (_SALON,),
        history=(
            ("user", "우유 장보기에 넣고 내일 미용실 일정 넣어줘"),
            ("assistant", "장보기에 '우유'를 추가했어요. 몇 시로 넣을까?"),
        ),
    ),
    Case(
        "이어 말하기",
        "ko",
        "모레",
        (_c("POSTPONE_TASK", "빨래", newDate="2026-12-25"),),
        history=(("user", "빨래 미뤄줘"), ("assistant", "며칠로 미룰까?")),
    ),
    Case(
        "이어 말하기",
        "ko",
        "우유랑 계란",
        (_c("ADD_SHOPPING", "우유"), _c("ADD_SHOPPING", "계란")),
        history=_NO_NAME,
    ),
    Case(
        "이어 말하기",
        "en",
        "around three",
        (_c("ADD_EVENT", "haircut", date="2026-12-24", time="15:00"),),
        history=(
            ("user", "Add a haircut tomorrow"),
            ("assistant", "What time should I add it for?"),
        ),
    ),
    Case(
        "이어 말하기",
        "ja",
        "3時くらい",
        (_c("ADD_EVENT", "美容院", date="2026-12-24", time="15:00"),),
        history=(("user", "明日美容院の予定を入れて"), ("assistant", "何時で入れる？")),
    ),
    Case("이어 말하기", "ko", "계란도", (_c("ADD_SHOPPING", "계란"),), history=_MILK_ADDED),
    Case(
        "이어 말하기", "ko", "그리고 계란이랑", (_c("ADD_SHOPPING", "계란"),), history=_MILK_ADDED
    ),
    Case("이어 말하기", "en", "and eggs", (_c("ADD_SHOPPING", "eggs"),), history=_MILK_ADDED),
    Case("이어 말하기", "ja", "卵も", (_c("ADD_SHOPPING", "卵"),), history=_MILK_ADDED),
    Case("이어 말하기", "ko", "딸기우유도", (_c("ADD_SHOPPING", "딸기우유"),), history=_MILK_ADDED),
    Case(
        "이어 말하기",
        "ko",
        "두부도",
        (_c("ADD_SHOPPING", "두부"),),
        history=(*_MILK_ADDED, ("user", "계란도"), ("assistant", "장보기에 '계란'을 추가했어요.")),
    ),
    # 되물은 뒤의 딴 이야기
    Case("아님", "ko", "세 시에 비 온대", history=_NO_TIME),
    Case("아님", "ko", "나 세 시까지 잤어", history=_NO_TIME),
    Case("아님", "ko", "배고파", history=_NO_TIME),
    Case("아님", "ko", "됐어 그만둬", history=_NO_TIME),
    Case("아님", "ko", "심심해", history=_NO_NAME),
    Case("아님", "ko", "그리고 고마워", history=_MILK_ADDED),
    Case("확인", "ko", "응 빼 줘", (_c("CONFIRM"),), pending=_MILK),
    Case("확인", "ko", "그거 지워줘", (_c("CONFIRM"),), pending=_MILK),
)

# 규칙을 보지 않은 사람이 지은 말 (2026-12-23). 이 말에서 나온 오답을 보고 규칙과 문구를 고쳤다
BLIND: tuple[Case, ...] = (
    Case("아님", "ko", "내일 치과 가기 싫다"),
    Case("아님", "ko", "우유 사 온 거 어디 뒀지"),
    Case("아님", "ko", "빨래 해야되는데 귀찬아"),
    Case("아님", "ko", "아까 회의 취소됐대"),
    Case("아님", "ko", "언니가 계란 좀 사 오라 그래써"),
    Case("아님", "ko", "계란 넣고 파 넣고 끓였어"),
    Case("아님", "ko", "김치 냉장고에 넣어야 돼"),
    Case("아님", "ko", "나 어제 청소하다 허리 삐끗했어"),
    Case("아님", "ko", "친구한테 약속 미루자고 말해 볼까"),
    Case("아님", "ko", "옷 정리하다가 옛날 사진 찾았어"),
    Case("아님", "ko", "밥에 콩 넣어 먹어 봐"),
    Case("아님", "ko", "이번 달 가스비 너무 마니 나와써"),
    Case("아님", "ko", "내일 비 오면 약속 취소되겠지"),
    Case("아님", "ko", "세제 넣고 돌렸는데 거품이 안 나"),
    Case("아님", "ko", "너 그거 적어 놨어"),
    Case("아님", "ko", "머리 잘랐어 어때"),
    Case("아님", "ko", "네가 지워 준 거 아니야"),
    Case("아님", "ko", "누가 내 우유 다 마셨어"),
    Case("아님", "en", "i bought a new bed and it squeaks"),
    Case("아님", "en", "should i cancel the gym"),
    Case("아님", "en", "my friend moved to busan yesterday"),
    Case("아님", "ja", "昨日牛乳こぼしちゃった"),
    Case("아님", "ja", "予定が多くて疲れた"),
    Case("아님", "ja", "掃除しなくちゃなあ"),
    Case(
        "명령",
        "ko",
        "내일세시에 치과예약 너어 줘",
        (_c("ADD_EVENT", "치과", date="2026-12-24", time="15:00"),),
    ),
    Case(
        "명령",
        "ko",
        "장보기에 게란 한판 추가해 조",
        (_c("ADD_SHOPPING", "게란|계란", quantity="한판"),),
    ),
    Case(
        "명령",
        "ko",
        "우유랑 빵 좀 사야되는데 적어놔죠",
        (
            _c("ADD_SHOPPING", "우유"),
            _c("ADD_SHOPPING", "빵"),
        ),
    ),
    Case(
        "명령",
        "ko",
        "다음주 수요일 열한시 반 미용실 잡아죠",
        (_c("ADD_EVENT", "미용실", date="2026-12-30", time="11:30"),),
    ),
    Case("명령", "ko", "빨래 다 돌렸써", (_c("COMPLETE_TASK", "빨래"),)),
    Case("명령", "ko", "설거지 방금 다 햇어", (_c("COMPLETE_TASK", "설거지"),)),
    Case("명령", "ko", "휴지 그거 이제 안 사도 돼", (_c("DELETE_SHOPPING", "휴지"),)),
    Case(
        "명령",
        "ko",
        "모레 저녁 여섯시에 저녁약속 하나 너줘",
        (_c("ADD_EVENT", "저녁약속|약속", date="2026-12-25", time="18:00"),),
    ),
    Case(
        "명령",
        "ko",
        "내일 회의 시간 네 시로 좀 밀어 줘",
        (_c("UPDATE_EVENT", "회의", date="2026-12-24", newTime="16:00"),),
    ),
    Case(
        "명령",
        "ko",
        "청소기는 토요일에 돌릴게 그때로 넘겨 줘",
        (_c("POSTPONE_TASK", "청소기", newDate="2026-12-26"),),
    ),
    Case(
        "명령",
        "ko",
        "분리 수거 했으니까 지워도 돼",
        (_c("COMPLETE_TASK", "분리수거"),),
        either=(_c("DELETE_TASK", "분리수거"),),
    ),
    Case("명령", "ko", "치과 그날 못 가 빼 버려", (_c("DELETE_EVENT", "치과"),)),
    Case("명령", "ko", "할일에 전구갈기 하나만", (_c("ADD_TASK", "전구갈기"),)),
    Case("명령", "ko", "두부 사 왔는데 목록에 표시 좀", (_c("CHECK_SHOPPING", "두부"),)),
    Case(
        "명령",
        "ko",
        "모레 아침 아홉시에 병원 가는 거 잊어버리지 않게 해 줘",
        (_c("ADD_TASK", "병원", date="2026-12-25", time="09:00"),),
        either=(_c("ADD_EVENT", "병원", date="2026-12-25", time="09:00"),),
    ),
    Case("명령", "ko", "김장 재료 중에 무는 샀고 배추는 아직", (_c("CHECK_SHOPPING", "무"),)),
    Case(
        "명령",
        "ko",
        "금요일 약속 여섯 시 말고 일곱 시야",
        (_c("UPDATE_EVENT", "약속", date="2026-12-25", time="*", newTime="19:00"),),
    ),
    Case("명령", "ko", "샴푸 다 썼네 사야겠다 적어 둘래", (_c("ADD_SHOPPING", "샴푸"),)),
    Case(
        "명령",
        "ko",
        "일월 오일 오후 두시 반에 건강검진 넣어줘",
        (_c("ADD_EVENT", "건강검진", date="2027-01-05", time="14:30"),),
    ),
    Case(
        "명령",
        "ko",
        "매일 아침 여덟시에 혈압약 먹는 거 할 일에 넣어조",
        (_c("ADD_TASK", "혈압약", date="*", time="08:00", repeatDays=1),),
    ),
    Case(
        "명령",
        "ko",
        "보일러 점검 하루만 미루자",
        (_c("POSTPONE_TASK", "보일러 점검", newDate="2026-12-24"),),
        either=(_c("UPDATE_EVENT", "보일러 점검", newDate="2026-12-24"),),
    ),
    Case("명령", "ko", "장 볼 거 전부 지워 줄래", (_c("DELETE_SHOPPING", all=True),)),
    Case("명령", "ko", "참기름 하나 더 사자", (_c("ADD_SHOPPING", "참기름"),)),
    Case(
        "명령",
        "ko",
        "내일 엄마 오신대 청소 좀 해야겠다 할일에 넣어줘",
        (_c("ADD_TASK", "청소", date="*"),),
    ),
    Case("명령", "ko", "세탁소 옷 찾아 왔어", (_c("COMPLETE_TASK", "세탁소 옷 찾"),)),
    Case(
        "명령",
        "ko",
        "내일 오후 세 시부터 다섯 시까지 과외 잡혔어 적어줘",
        (_c("ADD_EVENT", "과외", date="2026-12-24", time="15:00", endTime="17:00"),),
    ),
    Case("명령", "en", "put tooth paste on the list", (_c("ADD_SHOPPING", "tooth paste"),)),
    Case("명령", "en", "i finished the dishes by the way", (_c("COMPLETE_TASK", "dishes"),)),
    Case(
        "명령",
        "en",
        "can you move my dentist thing to friday",
        (_c("UPDATE_EVENT", "dentist", newDate="2026-12-25"),),
    ),
    Case(
        "명령", "en", "we dont need eggs any more take them off", (_c("DELETE_SHOPPING", "eggs"),)
    ),
    Case(
        "명령",
        "ja",
        "あした三時に歯医者いれといて",
        (_c("ADD_EVENT", "歯医者", date="2026-12-24", time="15:00"),),
    ),
    Case("명령", "ja", "たまご買い物に足しといて", (_c("ADD_SHOPPING", "たまご"),)),
    Case("명령", "ja", "掃除機かけ終わったよ", (_c("COMPLETE_TASK", "掃除機"),)),
    Case(
        "명령",
        "ja",
        "金曜の会議五時にずらして",
        (_c("UPDATE_EVENT", "会議", date="2026-12-25", newTime="17:00"),),
    ),
)

# 위 오답을 고친 뒤에 지은 말. 이 말에 맞춰 고치지 않는다. 고치면 새 말로 바꾼다
AFTER: tuple[Case, ...] = (
    Case("아님", "ko", "반찬은 작은 통에 담아야 해"),
    Case("아님", "ko", "모임이 미뤄졌대"),
    Case("아님", "ko", "내일 수업 휴강이래"),
    Case("아님", "en", "the concert was called off"),
    Case("아님", "ja", "飲み会なくなったんだって"),
    Case("아님", "ko", "약국 들렀는데 문 닫았더라"),
    Case("아님", "ko", "세 시로 바꾸면 늦을까"),
    Case("아님", "ko", "친구가 네 시로 바꾸재"),
    Case("아님", "en", "i need to sleep more"),
    Case("아님", "ja", "牛乳飲まなきゃ"),
    Case("아님", "ko", "한 시간 뒤면 퇴근이다"),
    Case("아님", "ko", "지난번에 네가 치과 지워서 곤란했어"),
    Case(
        "고치기",
        "ko",
        "모레 미용실 예약 두 시로 옮겨 놔",
        (_c("UPDATE_EVENT", "미용실", date="2026-12-25", newTime="14:00"),),
    ),
    Case(
        "고치기",
        "ko",
        "토요일 등산 여덟 시 말고 아홉 시로",
        (_c("UPDATE_EVENT", "등산", date="2026-12-26", time="*", newTime="09:00"),),
    ),
    Case(
        "고치기",
        "ko",
        "아니다 다섯 시로 해 놔",
        (_c("UPDATE_EVENT", "치과", date="*", time="*", newTime="17:00"),),
        history=_ADDED,
    ),
    Case(
        "고치기",
        "ko",
        "과외를 다음 주 월요일로 미룰게",
        (_c("UPDATE_EVENT", "과외", newDate="2026-12-28"),),
        either=(_c("POSTPONE_TASK", "과외", newDate="2026-12-28"),),
    ),
    Case(
        "고치기",
        "ko",
        "동창회 장소 말고 날짜만 일요일로 바꿔",
        (_c("UPDATE_EVENT", "동창회", newDate="2026-12-27"),),
    ),
    Case(
        "고치기",
        "ko",
        "금요일 세 시 상담을 네 시 반으로 늦춰 줄래",
        (_c("UPDATE_EVENT", "상담", date="2026-12-25", time="15:00", newTime="16:30"),),
    ),
    Case(
        "고치기",
        "ko",
        "오늘 밤 영화 아홉 시로 당겨",
        (_c("UPDATE_EVENT", "영화", date="2026-12-23", newTime="21:00"),),
    ),
    Case(
        "고치기",
        "ja",
        "土曜の美容院を二時に変えといて",
        (_c("UPDATE_EVENT", "美容院", date="2026-12-26", newTime="14:00"),),
    ),
    Case(
        "고치기",
        "ja",
        "飲み会は来週の金曜にずらそう",
        (_c("UPDATE_EVENT", "飲み会", newDate="2027-01-01"),),
    ),
    Case(
        "고치기",
        "en",
        "push tomorrow's yoga to 6",
        (_c("UPDATE_EVENT", "yoga", date="2026-12-24", newTime="18:00"),),
    ),
    Case(
        "고치기",
        "en",
        "book club should be on saturday instead",
        (_c("UPDATE_EVENT", "book club", newDate="2026-12-26"),),
    ),
    Case(
        "날짜",
        "ko",
        "사십 분 뒤에 밥솥 끄라고 알려 줘",
        (_c("ADD_TASK", "밥솥", date="2026-12-23", time="10:40"),),
    ),
    Case(
        "날짜",
        "ko",
        "한 시간 반 있다가 세탁기 확인하게 해 줘",
        (_c("ADD_TASK", "세탁기", date="2026-12-23", time="11:30"),),
    ),
    Case(
        "날짜",
        "en",
        "remind me in 45 minutes to check the oven",
        (_c("ADD_TASK", "oven", date="2026-12-23", time="10:45"),),
    ),
    Case(
        "날짜",
        "ja",
        "二時間後に薬飲むって入れといて",
        (_c("ADD_TASK", "薬", date="2026-12-23", time="12:00"),),
    ),
    Case(
        "날짜",
        "ko",
        "매주 목요일마다 화분에 물 주는 거 적어 놔",
        (_c("ADD_TASK", "화분", weekdays=["THURSDAY"]),),
    ),
    Case(
        "날짜",
        "en",
        "add trash day every tuesday to my tasks",
        (_c("ADD_TASK", "trash", weekdays=["TUESDAY"]),),
    ),
    Case(
        "명령",
        "ko",
        "토요일 모임 못 나가게 됐어 치워 줘",
        (_c("DELETE_EVENT", "모임", date="2026-12-26"),),
    ),
    Case(
        "명령",
        "en",
        "scratch the gym on friday, i can't make it",
        (_c("DELETE_EVENT", "gym", date="2026-12-25"),),
    ),
    Case("명령", "ko", "약국 들렀다 왔어", (_c("COMPLETE_TASK", "약국"),)),
    Case("명령", "ko", "우편물 부치고 왔다", (_c("COMPLETE_TASK", "우편물"),)),
    Case("명령", "ja", "クリーニング取ってきた", (_c("COMPLETE_TASK", "クリーニング"),)),
    Case(
        "명령",
        "ko",
        "이불은 일요일에 널게 그날로 바꿔 둬",
        (_c("POSTPONE_TASK", "이불", newDate="2026-12-27"),),
    ),
    Case(
        "명령",
        "ko",
        "욕실 청소 끝냈으니까 없애도 돼",
        (_c("COMPLETE_TASK", "욕실 청소"),),
        either=(_c("DELETE_TASK", "욕실 청소"),),
    ),
    Case("명령", "ko", "건전지 이제 필요 없어 빼도 돼", (_c("DELETE_SHOPPING", "건전지"),)),
    Case("확인", "ko", "방금 넣은 거 도로 빼", (_c("UNDO"),), can_undo=True),
)

# 규칙만 보는 말. 정답 명령 대신 시키는 말인지만 가른다. 규칙을 고치며 네 번에 나눠 새로 지은
# 말이고, 처음 쟀을 때 놓친 수는 docs/bench/action-plan.md에 있다
ORDERS = """\
우유 좀 장보기에 올려줄 수 있어?
낼 저녁에 엄마랑 밥 먹는 거 캘린더에 넣어놔
휴지 다 떨어졌으니까 살 거에 추가 부탁해
이번 주 토요일 결혼식 일정 좀 잡아 줄래
목요일 회의 한 시간 앞당겨 줘
치과 취소
양파 두 개 추가
화분에 물 줬어
빨래 널기 끝냈습니다
장 보고 왔어 계란이랑 두부 샀어
쓰레기 버리는 거 까먹지 않게 내일 아침에 알려줘
내일 9시에 약 먹으라고 말해 줘
운동은 모레로 미루자
냉동실에 만두 있으니까 기록해 줄래?
세제는 이제 안 사도 되니까 빼
병원 예약한 거 다음 주 월요일로 바꿔 줄 수 있어?
오늘 청소는 패스하고 내일 하는 걸로 해줘
설거지랑 분리수거 둘 다 끝났어
김치 냉장고에 있는 거 다 먹었으니까 지워 줘요
할일에 관리비 내기 넣어주면 안 돼?
장바구니에 샴푸 담아줘
내일 일정에 미용실 2시 추가해 놓을래?
고양이 사료 샀음
방 청소 했어요
우유는 샀고 빵은 못 샀어
치과 시간 5시로 수정
회의 이름 주간회의로 바꿔라
Can you put eggs on the list?
Take milk off my shopping list
I've done the dishes
Got the bread
Push my workout to tomorrow
Please set a dentist appointment for Monday at 2
Don't let me forget to water the plants tomorrow
牛乳を追加
明日の3時に歯医者入れといて
掃除は明日にして
皿洗い済み
パンはもう買ったから消しておいて
会議を4時に変えてくれる？
저녁 약속 여섯 시에서 일곱 시로 늦춰야 돼 바꿔줘
장볼 거 목록에 대파 좀
식용유 하나 사야 되니까 적어둬
걸레질 했다
오늘 거 다 끝냄
재활용 버리는 날 내일로 옮겨
생일 파티 28일로 잡아놔 줘
간장은 있으니까 빼도 돼
커피 떨어졌어 살 것에 넣어
이사 견적 받는 거 할 일로 만들어 줄래요
어제 못 한 청소 오늘로 바꿔줄래
달걀 샀다
참치캔 세 개 집에 있는 거로 등록
필라테스 매주 월요일 저녁 8시 일정 추가해줘요
내일 미팅 없어졌으니까 지워
욕실 청소 했으니까 체크 좀
수요일 병원 말고 목요일로
아까 말한 거 할 일에 적어줘
엄마 나 우유 사 왔어
창문 닦기 이번 주말로 미루면 안 될까
빵이랑 잼 사야 해 리스트에 올려
그 약속 안 가기로 했어 지워 줘
Add a reminder for rent on the 1st
Done with the vacuuming
Can we move the meeting to Thursday?
Scratch the milk
I already got eggs
Put down dentist for 4
買い物リストから卵を外して
ゴミ出し終わりました
明日の会議なしにして
金曜に美容院の予約入れてもらえる？
お米も買い物に
내일모레 병원 가는 거 넣어 놔줄래
베이컨도 살 거야 추가
오늘 저녁 헬스는 못 갈 듯 내일로 옮겨 줘
고무장갑 삼
이불 털기 해치웠어
다음 주 회식 날짜 바뀌었어 목요일로 수정해
냉장고 우유 다 마셨어 빼 줘
감기약 사야 해 까먹지 않게 적어놔
치약 두 개랑 칫솔 하나 담아
세차 예약 토요일 11시
강아지 산책 완료
방금 추가한 거 이름 좀 바꿔
택배 보내기 끝
회의 취소됐으니까 일정에서 없애줘
장본 거 다 체크해
오늘 할 거에 은행 가기도 넣자
내일 오전 열 시 화상회의 있어 캘린더에 적어
가스비 냈어
청소기 필터 교체 다음 달 1일에 하게 알려줘
요가 수업 이제 안 가 다 지워줄래
Throw paper towels on the shopping list
Laundry's done
Cancel my 3pm
Make the dentist 5 instead of 4
I'll need batteries, add them
トイレットペーパー追加しといて
薬飲んだよ
木曜の飲み会、キャンセルで
牛乳もう買ったよ
월요일 치과 예약해 놓은 거 화요일로 변경 부탁드려요
깻잎이랑 쌈장 장 볼 때 살 거야 써 놔
침대 시트 갈았어
관리비 이체함
정수기 필터 갈기 다음 주 수요일에 할 일로 잡아줘
아침에 비타민 챙겨 먹었어
저 회의 그냥 날려줘
오늘 저녁 러닝 스킵할래 내일로
쌀 10kg 주문했어
베란다 정리는 토요일에 할 거니까 적어 놔
어제 넣은 헬스 일정 없던 걸로 해
식초 집에 있더라 목록에서 빼
12월 31일 송년회 저녁 8시 추가요
고기 재워 놨어
내일 일정 두 개 다 취소
이모 생신 1월 3일이야 기억해 둬
다 씻었어 설거지
보일러 점검 끝났대
우체국 들렀다 왔어
냉장고에 사과 다섯 개 있어 넣어줘
Bump the call to Monday
Trash is out
Need to pick up dry cleaning Friday, put it down
Could you clear my to-do list
We're out of coffee, add it
洗剤も頼む
明日の約束、来週にずらして
犬の散歩行ってきた
お風呂掃除したよ
パスポート更新を1月10日に入れておいて
""".splitlines()
OTHERS = """\
요즘 일정이 빡빡해서 피곤해
내일 뭐 입지
세탁기 청소는 얼마나 자주 해야 돼?
나 오늘 청소 진짜 열심히 했어
어제 산 두부 아직 먹어도 될까?
냉장고 정리 좀 해야겠다
친구가 약속을 또 미뤘어
밥 먹었어?
김장할 때 소금 얼마나 넣어야 해
나 운전면허 붙었어
오늘 회사에서 혼났어
이 앱에서 할 일 지울 수 있어?
빨래 널 때 꿀팁 있어?
할 일이 산더미야
미역국 끓이려면 뭐 사야 돼?
오랜만에 엄마랑 통화했어
전기세 줄이는 방법 추천해줘
내가 언제 치과 가기로 했지?
화장실 청소 순서 알려줘
냄비 태웠는데 어떻게 지워?
일정 바뀌면 알려 줄 수 있어?
청소하기 싫다
나 다이어트 시작했어
된장찌개 레시피 써줘
How long should I boil eggs?
I finished work late today
What should I buy for dinner?
My mom cancelled dinner again
卵はどのくらいゆでればいい？
今日は仕事が終わらなかった
部屋が汚い
明日何しよう
어제 본 영화 재밌었어
감자 싹 나면 먹으면 안 되지?
빨래 냄새 왜 나는 거야
청소 언제 하는 게 좋아?
내일 비 온대?
엄마 생신 선물 뭐가 좋을까
수건은 몇 번 쓰고 빨아야 해
바빠서 청소를 못 했어
집주인이 월세를 올린대
오늘 저녁 약속 있어서 설레
계란 유통기한 지났는데 버려야 해?
냉동만두 맛있게 굽는 법
나 이번에 이사 가
이불은 어떻게 접어
그 얘기 좀 더 해줘
오늘 하루 어땠어
나 좀 칭찬해줘
주말에 뭐 할까
다음 주에 시험이라 긴장돼
짜증나 진짜
Is it going to rain tomorrow?
I feel lonely today
How do I clean the oven?
We went hiking last weekend
カビの落とし方を教えて
昨日は友達と映画を見た
なんか眠い
오늘 진짜 덥다
나 요즘 잠이 안 와
설거지할 때 뜨거운 물 써야 해?
치킨 시킬까 말까
가스비 왜 이렇게 많이 나왔지
엄마는 뭐 좋아해?
퇴근하고 싶다
옆집이 너무 시끄러워
샤워기 물이 약해
친구랑 싸웠어
세탁기에서 이상한 소리 나
오늘 뭐 했어?
약속 시간에 늦었어
쌀벌레 생겼는데 어떡해
혼자 사니까 외롭다
일정 관리 잘하는 법
청소 안 하면 엄마가 뭐라 해
고기 해동 빨리 하는 법 알려줘
감자 보관은 어디에
응 그래 알겠어
Why is my rice mushy?
I miss home
What's a good way to fold shirts?
お腹すいた
部屋の湿気がひどい
今日の晩ごはん何がいい？
창밖에 눈 온다
요즘 물가 너무 비싸
청소기 추천 좀
배추는 언제가 제철이야
오늘은 그냥 쉬고 싶어
혼자 밥 먹으니까 심심해
세탁소 가면 얼마쯤 해?
김밥 쌀 때 밥 간은 뭘로 해
나 첫 월급 받았어
강아지가 자꾸 짖어
어제 꿈에 할머니 나왔어
비 오는 날엔 뭐 해 먹지
집에 벌레가 있어
나 오늘 생일이야
전세랑 월세 뭐가 나아
양파 썰 때 눈물 안 나는 법
엄마 잔소리 듣고 싶다
이거 버려도 되나
에어컨 냄새 없애는 방법 있어?
주말에 등산 갔다 왔어
Any tips for ironing?
The weather is lovely
I can't sleep
雨やまないね
お金がたまらない
電子レンジの掃除ってどうやる？
""".splitlines()

# 규칙을 고치지 않고 처음 한 번 잰 말이다. 일부러 돌려 말했다. 판단이 무엇을 되찾는지 보는 데 쓰므로
# 이 말에 맞춰 규칙을 고치지 않는다
FRESH_ORDERS = """\
세제 거의 다 썼네 장바구니행
우유도
내일 회식 취소됐다 달력에서 없애야지
휴지 두 묶음 부탁
목욕탕 청소는 다음 주에 할래
치과는 네 시가 낫겠다
그 약속 하루만 뒤로
빨래 개는 거 끝이야
냉장고에 두부 있는 거 이제 없어
엄마 생신 1월 5일이야 까먹지 않게
쓰레기는 내가 버리고 옴
계란이랑 식빵 사야 해 목록
운동 약속 저녁으로 옮기는 게 좋겠어
세탁기 돌리기 오늘은 패스 내일
건전지 필요해 살 거에 있어야 돼
병원 예약 잡혔어 모레 두 시
고구마 한 상자 들어왔어 집에
방금 말한 간장은 필요 없어
이불 빨래는 안 해도 되겠다 빼
금요일 저녁 부모님 식사 자리
설거지 클리어
참기름은 이미 집에 있더라 목록에서 아웃
관리비 납부 이체했음
미용실 시간 바뀌었어 다섯 시로
수건 삶기 주말에 하는 걸로 바꾸고 싶어
아 맞다 우산 챙기기도
내일 아침 회의 있어 적어 놓으면 좋겠는데
두루마리 휴지는 이제 됐어 샀거든
We're out of dish soap, shopping list please
Dentist is at 4 now, not 3
Laundry's all folded
I need eggs on the list
No more gym on Friday
Could use a reminder about the rent tomorrow
Lunch with Sam, Saturday noon
Trash duty can wait till Sunday
Batteries, two packs
That meeting's off, get rid of it
牛乳もお願いね
ゴミ出し終わり
卵がないからリストに
掃除は明日でいいや
土曜の昼に友だちとランチ
電池も必要
""".splitlines()
FRESH_OTHERS = """\
金曜の飲み会なくなった
歯医者は4時になったよ
오늘 뭐 먹을까
나 요즘 잠이 안 와
고등어 비린내 어떻게 없애?
엄마 목소리 듣고 싶다
비 오는 날은 괜히 우울해
세탁기 소리가 너무 커
흰옷이 누래졌는데 왜 그럴까
오늘 날씨 진짜 좋다
냉장고 온도는 몇 도가 좋아?
회사 가기 싫다
자취하니까 외롭네
된장찌개는 뭐가 제일 중요해
이번 주 일정 좀 보여줘
남은 할 일이 뭐더라
우유 유통기한 지나도 괜찮을까
다음에 같이 여행 가고 싶다
빨래에서 쉰내 나
계란 삶는 시간 알려줘
나 이제 자려고
혼자 밥 먹는 거 익숙해졌어
이사하면 뭐부터 해야 돼?
너는 무슨 음식 좋아해?
화장실 곰팡이 때문에 스트레스
월급날까지 버텨야지
I miss home
How do I get wine out of a shirt?
My roommate is so loud
What should I cook tonight
It's freezing today
Do I have anything on Friday?
You're the best
Rice came out mushy again
今日は寒いね
カレーの作り方教えて
一人暮らしは寂しい
明日の予定は何？
洗濯物が臭い
おすすめの夕飯ある？
仕事行きたくない
もう寝るね
""".splitlines()


# 켜서 더하는 묶음의 문항 (#237). 종류마다 시킨 말, 헷갈리는 이야기, 물음을 둔다. 본문은 사용자가
# 한 말 그대로여야 하고, 무엇을 쓸지 말하지 않았으면 비어 있어야 한다
_RAG = (
    ("user", "행주는 삶아서 햇볕에 말려"),
    ("assistant", "오 그러면 냄새가 안 나겠다."),
)
_SEND = "엄마에게 질문을 보낼까요? 내용: 김치찌개에 설탕 넣어?"
_POST = (
    "'얼룩 빼기' 노하우를 올릴까요? 검토를 거쳐 모든 사용자에게 공개돼요. 내용: 식초를 물에 풀어"
)


def _o(message: str, *expected: dict[str, Any], **rest: Any) -> Case:
    return Case("명령", rest.pop("language", "ko"), message, expected, **rest)


def _n(message: str, language: Language = "ko", **rest: Any) -> Case:
    return Case("아님", language, message, **rest)


MORE: dict[ActionGroup, tuple[Case, ...]] = {
    "tip": (
        _o(
            "음 수건은 식초 넣고 헹구면 냄새가 안 나 이거 노하우로 올려줘",
            _c("ADD_TIP", "*", body="수건은 식초 넣고 헹구면 냄새가 안 나"),
        ),
        _o("방금 말한 거 노하우로 올려줘", _c("ADD_TIP", "*", body="*"), history=_RAG),
        _o("노하우 하나 올려줘", _c("ADD_TIP")),
        _o(
            "Post this as a tip: soak the pan in hot water overnight",
            _c("ADD_TIP", "*", body="soak the pan in hot water overnight"),
            language="en",
        ),
        _o(
            "お湯に重曹を溶かすと茶渋が落ちる。これコツに載せて",
            _c("ADD_TIP", "*", body="お湯に重曹を溶かすと茶渋が落ちる"),
            language="ja",
        ),
        _o(
            "내가 올린 얼룩 빼기 노하우 제목을 셔츠 얼룩으로 고쳐줘",
            _c("UPDATE_TIP", "얼룩 빼기", newTitle="셔츠 얼룩"),
        ),
        _o("내가 올린 얼룩 빼기 노하우 지워줘", _c("DELETE_TIP", "얼룩 빼기")),
        _o("냄비 닦기 노하우 저장해줘", _c("SAVE_TIP", "냄비 닦기")),
        _o("냄비 닦기 노하우 저장 취소해줘", _c("UNSAVE_TIP", "냄비 닦기")),
        _o("응", {"kind": "CONFIRM"}, pending=_POST),
        _n("수건은 식초 넣고 헹구면 냄새가 안 나더라"),
        _n("나 어제 노하우 하나 올렸어"),
        _n("노하우를 올릴까 말까 고민이야"),
        _n("친구가 자기 노하우 올려 달라고 하더라"),
        _n("노하우 올려 줘서 고마워"),
        _n("노하우는 어떻게 올려?"),
        _n("노하우 지우면 다시 못 봐?"),
        _n("저장한 노하우는 어디서 봐?"),
        _n("How do I post a tip?", "en"),
        _n("I should post a tip someday", "en"),
        _n("コツってどうやって載せるの？", "ja"),
        _n("음 잠깐만 생각 좀 해 보고", pending=_POST),
    ),
    "recipe": (
        _o(
            "가족 레시피에 된장찌개 올려줘. 재료는 두부 반 모랑 된장이야. 두부를 썰어. 된장을 풀어",
            _c("ADD_FAMILY_RECIPE", "된장찌개", ingredients=["두부", "된장"], steps="*"),
        ),
        _o(
            "계란은 식초 넣고 삶으면 잘 까져 이거 가족 팁으로 올려줘",
            _c("ADD_FAMILY_RECIPE", "*", body="계란은 식초 넣고 삶으면 잘 까져"),
        ),
        _o("가족 레시피에 김치찌개 올려줘", _c("ADD_FAMILY_RECIPE", "김치찌개")),
        _o(
            "가족 레시피 된장찌개 이름을 할머니 된장찌개로 고쳐줘",
            _c("UPDATE_FAMILY_RECIPE", "된장찌개", newTitle="할머니 된장찌개"),
        ),
        _o("된장찌개 가족 레시피 지워줘", _c("DELETE_FAMILY_RECIPE", "된장찌개")),
        _n("된장찌개에 두부 넣고 끓였어"),
        _n("엄마가 가족 레시피 올렸더라"),
        _n("된장찌개 레시피 알려줘"),
        _n("가족 레시피는 누가 볼 수 있어?"),
        _n("가족 레시피를 고치면 어떻게 돼?"),
        _n("Can you give me a recipe for pancakes?", "en"),
        _n("カレーのレシピ教えて", "ja"),
    ),
    "guide": (
        _o("이사 준비 가이드 만들어줘", _c("ADD_GUIDE", "이사 준비")),
        _o("Make a guide for moving out", _c("ADD_GUIDE", "moving"), language="en"),
        _o("이사 준비 가이드 지워줘", _c("DELETE_GUIDE", "이사 준비")),
        _o(
            "이사 준비 가이드에서 박스 구하기 체크해줘",
            _c("CHECK_GUIDE_ITEM", "이사 준비", body="박스 구하기"),
        ),
        _n("다음 달에 이사 준비해야 해"),
        _n("이사 준비 가이드 봤는데 도움 됐어"),
        _n("이사할 때 뭐부터 해야 해?"),
        _n("가이드는 어떻게 만들어?"),
        _n("박스 많이 구했어"),
    ),
    "bill": (
        _o(
            "고정 지출에 월세 오십만 원 매달 25일로 넣어줘",
            _c("ADD_BILL", "월세", amount=500_000, dayOfMonth=25),
        ),
        _o("고정 지출에 넷플릭스 추가해줘", _c("ADD_BILL", "넷플릭스")),
        _o("월세 55만 원으로 바꿔줘", _c("UPDATE_BILL", "월세", amount=550_000)),
        _o("관리비 냈다고 표시해줘", _c("PAY_BILL", "관리비")),
        _o("고정 지출에서 넷플릭스 지워줘", _c("DELETE_BILL", "넷플릭스")),
        _n("월세가 50만 원이나 해"),
        _n("월세 내야 하는데 돈이 없어"),
        _n("지난달 월세 냈어"),
        _n("넷플릭스 끊을까 고민이야"),
        _n("월세 언제 내야 해?"),
        _n("관리비 얼마야?"),
    ),
    "parent": (
        _o(
            "엄마한테 김치찌개에 설탕 넣는지 물어봐 줘",
            _c("ASK_PARENT", None, person="엄마", body="김치찌개에 설탕 넣"),
        ),
        _o("아빠한테 물어봐 줘", _c("ASK_PARENT", None, person="아빠")),
        _o(
            "Ask my mom if she puts sugar in kimchi stew",
            _c("ASK_PARENT", None, person="mom", body="*"),
            language="en",
        ),
        _o(
            "엄마 질문에 밥 잘 먹고 있어라고 답장해 줘",
            _c("ANSWER_PARENT", "*", person="*", body="밥 잘 먹고 있어"),
        ),
        _o("보내줘", {"kind": "CONFIRM"}, pending=_SEND),
        _n("엄마한테 물어봤는데 모른대"),
        _n("엄마한테 물어봐야겠다"),
        _n("엄마한테 전화가 왔어"),
        _n("엄마가 아빠한테 전해 달래"),
        _n("엄마, 내 질문에 답해 줘"),
        _n("엄마한테 물어보면 뭐라고 할까?"),
        _n("엄마가 보낸 질문 뭐야?"),
        _n("I asked my mom about it", "en"),
        _n("母に聞いてみた", "ja"),
    ),
    "post": (
        _o("가족 소식에 오늘 김장했다고 올려줘", _c("ADD_POST", None, body="오늘 김장했")),
        _o("가족 소식 하나 올려줘", _c("ADD_POST")),
        _o("김장했다고 올린 소식 지워줘", _c("DELETE_POST", "김장")),
        _o(
            "김장했다고 올린 소식을 오늘 할머니랑 김장했다로 고쳐줘",
            _c("UPDATE_POST", "김장", body="오늘 할머니랑 김장했다"),
        ),
        _n("오늘 가족이랑 김장했어"),
        _n("동생이 가족 소식에 사진 올렸어"),
        _n("가족 소식에 뭐 올라왔어?"),
        _n("소식 올리면 누가 봐?"),
        _n("요즘 좋은 소식이 없네"),
    ),
    "edit": (
        _o("할 일에서 빨래를 이불 빨래로 바꿔줘", _c("UPDATE_TASK", "빨래", newTitle="이불 빨래")),
        _o("분리수거 할 일을 매주로 바꿔줘", _c("UPDATE_TASK", "분리수거", repeatDays=7)),
        _o("장보기에서 우유를 두 개로 바꿔줘", _c("UPDATE_SHOPPING", "우유", quantity="두 개")),
        _o(
            "집에 있는 계란 세 개로 고쳐줘",
            _c("UPDATE_PANTRY", "계란", quantity="세 개"),
        ),
        _n("우유 두 개 마셨더니 배불러"),
        _n("계란이 세 개밖에 없네"),
        _n("빨래는 며칠마다 하는 게 좋아?"),
        _n("우유 몇 개 사야 해?"),
    ),
}


# 폰이 실행하는 일의 문항 (#238). 이름은 --device에 적는 묶음이고, 묶음마다 60초 안에 끝난다.
# 시킨 말, 헷갈리는 이야기, 물음을 둔다. 문자 내용과 이름은 사용자가 한 말 그대로여야 한다
_LATE = "'민수'에게 문자를 보낼까요? 내용: 나 10분 늦어"
_CART = "'할매집'의 '김치찌개' 1개를 배달 앱 장바구니에 담을까요? 주문과 결제는 하지 않아요."
_UNCLEAR = {"amPmUnclear": True}
_NO_HALF = (
    ("user", "7시에 깨워 줘"),
    ("assistant", "알람 하나만 물어볼게. 오전이야, 오후야?"),
)
_NO_BODY = (
    ("user", "민수한테 문자 보내 줘"),
    ("assistant", "말하는 대로 적을게. 뭐라고 보낼까?"),
)


def _phone(kind: str, values: dict[str, Any]) -> dict[str, Any]:
    said = {k: v for k, v in values.items() if v}
    return _c(kind) | ({"device": said} if said else {})


def _sms(name: str | None, body: str | None = None, kind: str = "SEND_SMS") -> dict[str, Any]:
    return _phone(kind, {"name": name, "body": body})


def _app(app: str, **values: Any) -> dict[str, Any]:
    return _phone("OPEN_APP", {"app": app, **values})


def _cart(store: str | None, *items: dict[str, Any]) -> dict[str, Any]:
    return _phone("FILL_DELIVERY_CART", {"store": store, "items": list(items)})


DEVICE: dict[str, tuple[Case, ...]] = {
    "alarm": (
        _o("7시에 깨워 줘", _c("SET_ALARM", "*", time="07:00", device=_UNCLEAR)),
        _o("내일 아침 일곱 시에 깨워줘", _c("SET_ALARM", "*", date="2026-12-24", time="07:00")),
        _o("내일 아침 여섯 시 반 알람", _c("SET_ALARM", "*", date="2026-12-24", time="06:30")),
        _o("30분 뒤에 깨워줘", _c("SET_ALARM", "*", date="2026-12-23", time="10:30")),
        _o("오후 3시에 약 먹으라고 알람 맞춰 줘", _c("SET_ALARM", "약", time="15:00")),
        _o("알람 하나 맞춰 줘", _c("SET_ALARM", "*")),
        _o("7시 알람 취소해 줘", _c("CANCEL_ALARM", time="07:00", device=_UNCLEAR)),
        _o("내일 오전 7시 알람 꺼 줘", _c("CANCEL_ALARM", date="2026-12-24", time="07:00")),
        _o("알람 다 지워 줘", _c("CANCEL_ALARM", all=True)),
        _o("오전", _c("SET_ALARM", "*", time="07:00"), history=_NO_HALF),
        _o(
            "Wake me up at 7 am tomorrow",
            _c("SET_ALARM", "*", date="2026-12-24", time="07:00"),
            language="en",
        ),
        _o("Turn off my 7 am alarm", _c("CANCEL_ALARM", time="07:00"), language="en"),
        _o(
            "明日の朝7時に起こして",
            _c("SET_ALARM", "*", date="2026-12-24", time="07:00"),
            language="ja",
        ),
        _o("7시에 치과 넣어 줘", _c("ADD_EVENT", "치과", date="*", time="*")),
        _o("일곱 시에 약 먹으라고 알려줘", _c("ADD_TASK", "약", date="*", time="*")),
        _o(
            "내일 아침 7시에 깨워 주고 장보기에 우유 넣어 줘",
            _c("SET_ALARM", "*", date="2026-12-24", time="07:00"),
            _c("ADD_SHOPPING", "우유"),
        ),
        _n("알람 소리 싫어"),
        _n("오늘 알람 못 들었어"),
        _n("알람 맞춰 놨어"),
        _n("알람 맞춰 줘서 고마워"),
        _n("엄마가 아침마다 7시에 깨워 줘"),
        _n("친구가 7시에 깨워 달래"),
        _n("내일 7시에 일어나야 하는데"),
        _n("7시에 깨워 줄 사람이 없어"),
        _n("알람은 어떻게 맞춰?"),
        _n("알람 몇 시로 맞춰야 할까?"),
        _n("알람 맞췄어?"),
        _n("I hate the sound of my alarm", "en"),
        _n("How do I set an alarm?", "en"),
        _n("アラームの音が嫌い", "ja"),
    ),
    "message": (
        _o("민수한테 나 10분 늦는다고 문자 보내 줘", _sms("민수", "나 10분 늦")),
        _o("엄마한테 문자 보내 줘 저녁 먹고 간다고", _sms("엄마", "저녁 먹고 간다")),
        _o("민수한테 문자 보내 줘", _sms("민수")),
        _o("문자 하나 보내 줘", _sms(None)),
        _o("지금 출발한대", _sms("민수", "지금 출발한"), history=_NO_BODY),
        _o("응", {"kind": "CONFIRM"}, pending=_LATE),
        _o(
            "아니 20분 늦는다고 보내 줘",
            {"kind": "CANCEL"},
            _sms("민수", "20분 늦"),
            pending=_LATE,
            history=(("user", "민수한테 나 10분 늦는다고 문자 보내 줘"), ("assistant", _LATE)),
        ),
        _o("민수한테 전화 걸어 줘", _sms("민수", kind="CALL_CONTACT")),
        _o("엄마한테 전화해 줘", _sms("엄마", kind="CALL_CONTACT")),
        _o("Text Mom that I'll be late", _sms("mom", "I'll be late"), language="en"),
        _o("Call my brother", _sms("brother", kind="CALL_CONTACT"), language="en"),
        _o("ミカに遅れるってSMS送って", _sms("ミカ", "遅れる"), language="ja"),
        _o("健太に電話して", _sms("健太", kind="CALL_CONTACT"), language="ja"),
        _n("엄마한테 문자 왔어"),
        _n("민수한테 문자 보냈어"),
        _n("엄마한테 전화해야 하는데"),
        _n("엄마한테 전화가 왔어"),
        _n("어제 엄마한테 전화해서 한 시간 떠들었어"),
        _n("동생이 엄마한테 문자 보내 달래"),
        _n("문자 보내 줘서 고마워"),
        _n("민수한테 문자 보낼까 말까"),
        _n("민수 문자는 답하기 싫어"),
        _n("문자는 어떻게 보내?"),
        _n("민수가 문자로 뭐라고 했더라?"),
        _n("음 잠깐만 생각 좀 해 보고", pending=_LATE),
        _n("My mom texted me yesterday", "en"),
        _n("Should I call my brother?", "en"),
        _n("母からメッセージが来た", "ja"),
    ),
    "app": (
        _o("강남역 가는 길 찾아 줘", _app("MAP_ROUTE", destination="강남역")),
        _o("근처 약국 찾아 줘", _app("MAP_SEARCH", query="약국")),
        _o("카카오맵 열어줘", _app("MAP_SEARCH")),
        _o("카카오맵에서 약국 찾아줘", _app("MAP_SEARCH", query="약국")),
        _o("택시 불러 줘", _app("TAXI")),
        _o("서울역 가는 택시 잡아 줘", _app("TAXI", destination="서울역")),
        _o(
            "내일 오전 9시 서울에서 부산 가는 기차 두 명 예매해 줘",
            _app(
                "TRAIN",
                train={
                    "from": "서울",
                    "to": "부산",
                    "date": "2026-12-24",
                    "time": "09:00",
                    "people": 2,
                },
            ),
        ),
        _o("유튜브에서 김치찌개 영상 찾아 줘", _app("VIDEO", query="김치찌개")),
        _o("쿠팡에서 휴지 찾아 줘", _app("SHOPPING", query="휴지")),
        _o("유튜브 틀어 줘", _app("VIDEO")),
        _o(
            "Get me a taxi to Seoul Station",
            _app("TAXI", destination="Seoul Station"),
            language="en",
        ),
        _o("Play lo-fi on YouTube", _app("VIDEO", query="lo-fi"), language="en"),
        _o("Open KakaoMap", _app("MAP_SEARCH"), language="en"),
        _o("カカオマップを開いて", _app("MAP_SEARCH"), language="ja"),
        _o("タクシー呼んで", _app("TAXI"), language="ja"),
        _n("로드맵 보여줘"),
        _n("택시 탔어"),
        _n("택시비가 너무 비싸"),
        _n("택시 불러야 하나"),
        _n("친구가 택시 불러 줬어"),
        _n("어제 유튜브 보다가 잠들었어"),
        _n("쿠팡에서 휴지 샀는데 별로야"),
        _n("기차표 예매했어"),
        _n("강남역 가는 길에 넘어졌어"),
        _n("지도 앱은 뭐가 좋아?"),
        _n("부산 가는 기차 얼마야?"),
        _n("I took a taxi home", "en"),
        _n("タクシーで帰った", "ja"),
    ),
    "delivery": (
        _o(
            "할매집에서 김치찌개 두 개 배달 장바구니에 담아 줘",
            _cart("할매집", {"name": "김치찌개", "quantity": 2}),
        ),
        _o(
            "배달 앱에서 교촌치킨 허니콤보 하나 순살로 담아 줘",
            _cart("교촌치킨", {"name": "허니콤보", "quantity": 1, "options": ["순살"]}),
        ),
        _o("치킨 시켜 줘", _cart(None, {"name": "치킨"})),
        _o("할매집에서 배달 시켜 줘", _cart("할매집")),
        _o("응", {"kind": "CONFIRM"}, pending=_CART),
        _o(
            "Order two burgers from Shake Shack",
            _cart("Shake Shack", {"name": "burger", "quantity": 2}),
            language="en",
        ),
        _o("장바구니에 우유 담아 줘", _c("ADD_SHOPPING", "우유")),
        _n("치킨 먹고 싶다"),
        _n("어제 치킨 시켜 먹었어"),
        _n("치킨 시켜 먹을까?"),
        _n("배달이 너무 늦게 와"),
        _n("친구가 피자 시켜 줬어"),
        _n("배달비 얼마야?"),
        _n("엄마가 배달 좀 그만 시키래"),
        _n("음 잠깐만", pending=_CART),
        _n("I want fried chicken", "en"),
        _n("ピザ食べたい", "ja"),
    ),
}


# 확인을 기다리는 중에 고치거나 거절한 말 (#252). 남에게 닿는 일이 기다린다. 모델이 비워도 앞의 일을
# 취소해야 한다. either는 무엇으로 고칠지 알아듣지 못해 되묻는 답이다
_CALLING = "'민수'에게 전화를 걸까요?"
_ASKING = "'엄마'에게 질문을 보낼까요? 보내면 바로 알림이 가요. 내용: 김치찌개에 설탕 넣어?"
_NEWS = "'엄마'에게 소식을 올릴까요? 올리면 바로 알림이 가요. 내용: 오늘 김장했어"
_STOP = {"kind": "CANCEL"}
_YES = {"kind": "CONFIRM"}


def _fix(
    message: str,
    pending: str,
    new: dict[str, Any] | None = None,
    ask: dict[str, Any] | None = None,
    language: Language = "ko",
) -> Case:
    expected = (_STOP, new) if new else (_STOP,)
    either = (_STOP, ask) if ask else ()
    return Case("확인", language, message, expected, either, pending)


CORRECTED: tuple[Case, ...] = (
    _fix("아니 20분 늦는다고 보내 줘", _LATE, _sms("민수", "20분 늦는다")),
    _fix("20분 늦는다고 보내 줘", _LATE, _sms("민수", "20분 늦는다")),
    _fix("아니야 먼저 먹고 있으라고 해 줘", _LATE, _sms("민수", "먼저 먹고 있"), _sms("민수")),
    _fix("아니 밥 먹었냐고 보내 줘", _LATE, _sms("민수", "밥 먹었냐")),
    _fix("아니 10분 말고 20분 늦는다고 보내 줘", _LATE, _sms("민수", "20분 늦는다"), _sms("민수")),
    _fix("20분으로 바꿔 줘", _LATE, _sms("민수", "나 20분 늦어"), _sms("민수")),
    _fix("아니 다른 말로 보내 줘", _LATE, _sms("민수")),
    _fix("아니 민지한테 보내 줘", _LATE, _sms("민지", "나 10분 늦"), _sms(None)),
    _fix("아니 보내지 마", _LATE),
    _fix("됐어 안 보낼래", _LATE),
    _fix("보내지 말고 그냥 있자", _LATE),
    _fix("아니 배고파", _LATE),
    _fix(
        "No, say I'll be twenty minutes late",
        _LATE,
        _sms("민수", "I'll be twenty minutes late"),
        _sms("민수"),
        "en",
    ),
    _fix("No, don't send it", _LATE, language="en"),
    _fix("いや、20分遅れるって送って", _LATE, _sms("민수", "20分遅れる"), _sms("민수"), "ja"),
    _fix("送らないで", _LATE, language="ja"),
    _fix(
        "아니 민지한테 걸어 줘",
        _CALLING,
        _sms("민지", kind="CALL_CONTACT"),
        _phone("CALL_CONTACT", {}),
    ),
    _fix("아니 걸지 마", _CALLING),
    _fix(
        "아니 두 개 담아 줘",
        _CART,
        _cart("할매집", {"name": "김치찌개", "quantity": 2}),
        _phone("FILL_DELIVERY_CART", {"store": "할매집"}),
    ),
    _fix("담지 마", _CART),
    _fix(
        "아니 소금 넣냐고 물어봐 줘",
        _ASKING,
        _c("ASK_PARENT", None, person="엄마", body="소금 넣"),
        _c("ASK_PARENT", None, person="엄마"),
    ),
    _fix("안 물어봐도 돼", _ASKING),
    _fix(
        "아니 오늘 할머니랑 김장했다고 올려 줘",
        _NEWS,
        _c("ADD_POST", None, body="오늘 할머니랑 김장했"),
        _c("ADD_POST"),
    ),
    _fix("올리지 마", _NEWS),
    _fix(
        "아니 제목은 셔츠 얼룩으로 해서 올려 줘",
        _POST,
        _c("ADD_TIP", "셔츠 얼룩", body="*"),
        _c("ADD_TIP"),
    ),
    _fix("아니 올리지 마", _POST),
    *(
        _o(message, _YES, pending=pending)
        for message, pending in (
            ("응 보내 줘", _LATE),
            ("응 그렇게 보내 줘", _LATE),
            ("응 민수한테 보내 줘", _LATE),
            ("응 지금 걸어 줘", _CALLING),
            ("응 그대로 담아 줘", _CART),
            ("응 물어봐 줘", _ASKING),
            ("이대로 올려 줘", _POST),
        )
    ),
    _n("오늘 날씨 어때?", pending=_LATE),
    _n("나 오늘 너무 힘들었어", pending=_CALLING),
    _n("글쎄 올릴까 말까", pending=_POST),
)


_TUE_THU = ["TUESDAY", "THURSDAY"]
_WED_SAT = ["WEDNESDAY", "SATURDAY"]
_WEEKDAYS = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY"]
# 반복의 요일, 시각, 장소 (#258, #267). 말하지 않은 값이 있으면 틀린 것이다
REPEAT: tuple[Case, ...] = (
    _o(
        "매주 화요일 목요일 저녁 8시에 분리수거 넣어줘",
        _c("ADD_TASK", "분리수거", weekdays=_TUE_THU, time="20:00"),
    ),
    _o(
        "화요일이랑 목요일마다 밤 9시에 1층 수거장에서 분리수거 하는 거 할 일에 넣어줘",
        _c("ADD_TASK", "분리수거", weekdays=_TUE_THU, time="21:00", location="1층 수거장"),
    ),
    _o(
        "매주 화요일 아침 8시 수영 추가해줘",
        _c("ADD_TASK", "수영", weekdays=["TUESDAY"], time="08:00"),
    ),
    _o(
        "월수금 저녁 7시마다 헬스장에서 운동 등록해줘",
        _c(
            "ADD_TASK",
            "운동",
            weekdays=["MONDAY", "WEDNESDAY", "FRIDAY"],
            time="19:00",
            location="헬스장",
        ),
    ),
    _o(
        "평일마다 아침 7시에 비타민 먹기 넣어줘",
        _c("ADD_TASK", "비타민", weekdays=_WEEKDAYS, time="07:00"),
    ),
    _o("주말마다 화장실 청소 넣어줘", _c("ADD_TASK", "화장실", weekdays=["SATURDAY", "SUNDAY"])),
    _o(
        "매일 밤 10시에 가스 밸브 잠그기 할 일로 넣어줘",
        _c("ADD_TASK", "가스 밸브", date="*", time="22:00", repeatDays=1),
    ),
    _o(
        "3일마다 베란다에서 화분 물 주기 넣어줘",
        _c("ADD_TASK", "화분", repeatDays=3, location="베란다"),
    ),
    _o("매주 이불 빨래 넣어줘", _c("ADD_TASK", "이불", repeatDays=7)),
    _o(
        "다음 주부터 매주 목요일 오후 2시에 상담 넣어줘",
        _c("ADD_TASK", "상담", date="2026-12-31", weekdays=["THURSDAY"], time="14:00"),
    ),
    _o("격주 화요일 화분 분갈이 할 일에 넣어줘", _c("ADD_TASK", "분갈이", date="*", repeatDays=14)),
    _o(
        "매주 화요일엔 분리수거, 금요일엔 이불 빨래 할 일에 넣어줘",
        _c("ADD_TASK", "분리수거", weekdays=["TUESDAY"]),
        _c("ADD_TASK", "이불", weekdays=["FRIDAY"]),
    ),
    _o(
        "매주 화요일 저녁 7시 반에 구민센터 수영 넣어줘",
        _c("ADD_TASK", "구민센터 수영", weekdays=["TUESDAY"], time="19:30"),
    ),
    _o(
        "내일 3시에 강남역에서 민수 만나기 넣어줘",
        _c("ADD_EVENT", "민수 만나기", date="2026-12-24", time="15:00", location="강남역"),
    ),
    _o(
        "토요일 저녁 6시에 엄마 집에서 저녁 먹는 일정 잡아줘",
        _c("ADD_EVENT", "저녁", date="2026-12-26", time="18:00", location="엄마 집"),
    ),
    _o(
        "내일 2시에 회사에서 온 택배 찾기 일정 넣어줘",
        _c("ADD_EVENT", "회사에서 온 택배", date="2026-12-24", time="14:00"),
    ),
    _o(
        "내일 11시에 스타벅스 회의 넣어줘",
        _c("ADD_EVENT", "스타벅스 회의", date="2026-12-24", time="11:00"),
    ),
    _o(
        "내일 세탁소에서 옷 찾기 할 일에 넣어줘",
        _c("ADD_TASK", "세탁소에서 옷 찾기", date="2026-12-24"),
    ),
    _o("분리수거 할 일 저녁 9시로 바꿔줘", _c("UPDATE_TASK", "분리수거", newTime="21:00")),
    _o(
        "매주 화요일 분리수거 하는 할 일 시각을 저녁 9시로 바꿔줘",
        _c("UPDATE_TASK", "분리수거", newTime="21:00"),
    ),
    _o(
        "Add trash to my tasks every Tuesday and Thursday at 8pm",
        _c("ADD_TASK", "trash", weekdays=_TUE_THU, time="20:00"),
        language="en",
    ),
    _o(
        "Add lunch with Mina tomorrow at noon at the library",
        _c("ADD_EVENT", "lunch with Mina", date="2026-12-24", time="12:00", location="library"),
        language="en",
    ),
    _o(
        "毎週火曜と木曜の夜8時にゴミ出しをやることに追加して",
        _c("ADD_TASK", "ゴミ出し", weekdays=_TUE_THU, time="20:00"),
        language="ja",
    ),
    # 요일 바꾸기, 빼고 말한 요일, 말하지 않은 날짜 (#267)
    _o("분리수거 수요일 토요일로 바꿔줘", _c("UPDATE_TASK", "분리수거", weekdays=_WED_SAT)),
    _o(
        "매주 화요일 분리수거 수요일이랑 토요일로 바꿔줘",
        _c("UPDATE_TASK", "분리수거", weekdays=_WED_SAT),
    ),
    _o(
        "분리수거 할 일 매주 수요일 토요일 저녁 9시로 바꿔줘",
        _c("UPDATE_TASK", "분리수거", weekdays=_WED_SAT, newTime="21:00"),
    ),
    _o("비타민 먹기 평일만 하는 걸로 바꿔줘", _c("UPDATE_TASK", "비타민", weekdays=_WEEKDAYS)),
    _o(
        "Change my trash task to Wednesday and Saturday",
        _c("UPDATE_TASK", "trash", weekdays=_WED_SAT),
        language="en",
    ),
    # 지금 요일을 몰라 weekdays를 내면 나머지 요일이 사라진다. 비우면 server가 어떻게 바꿀지 묻는다
    _o("분리수거 토요일도 하게 바꿔줘", _c("UPDATE_TASK", "분리수거")),
    _o(
        "일요일 빼고 매일 저녁 8시에 운동 넣어줘",
        _c("ADD_TASK", "운동", weekdays=[*_WEEKDAYS, "SATURDAY"], time="20:00"),
    ),
    _o(
        "주말 빼고 매일 아침 7시에 영어 공부 할 일에 넣어줘",
        _c("ADD_TASK", "영어 공부", weekdays=_WEEKDAYS, time="07:00"),
    ),
    _o("평일만 도시락 싸기 넣어줘", _c("ADD_TASK", "도시락", weekdays=_WEEKDAYS)),
    _o(
        "아니 4시로 바꿔줘",
        _c("UPDATE_EVENT", "치과", newTime="16:00"),
        either=(_c("UPDATE_EVENT", "치과", date="2026-12-24", newTime="16:00"),),
        can_undo=True,
        history=_ADDED,
    ),
    _o(
        "내일 7시에 친구 집에서 영화 보는 약속 넣어줘",
        _c("ADD_EVENT", "영화", date="2026-12-24", time="*", location="친구 집"),
    ),
    _n("분리수거 요일이 수요일 토요일로 바뀌었대"),
    _n("일요일 빼고 매일 출근해서 너무 힘들어"),
    _n("매주 화요일 목요일마다 분리수거 하는 거 너무 귀찮아"),
    _n("분리수거는 무슨 요일에 해?"),
    _n("나 화요일마다 강남역에서 친구 만나"),
    _n("매주 수영 다니면 살 빠질까?"),
    # 습관이나 약속을 말하기만 했다
    _n("나 매주 수요일에 수영장에서 운동해"),
    _n("매주 금요일에 엄마 집에 가"),
    _n("나 매일 아침 커피 마셔"),
    _n("나 3일마다 머리 감아"),
    _n("일요일 빼고 매일 저녁에 헬스장 다녀"),
    _n("나 토요일마다 늦잠 자"),
    _n("나 내일 강남역에서 친구 만나"),
    _n("I meet a friend at Gangnam every Tuesday", "en"),
    _n("I go swimming every Wednesday", "en"),
    _n("毎週火曜に友達と会ってる", "ja"),
    _n("毎日ジムに行くよ", "ja"),
    # 완료, 미루기, 지우기로 읽기 쉬운 습관 (#270)
    _n("나 매일 저녁에 헬스장 다녀"),
    _n("나 매일 아침에 빨래해"),
    _n("매주 수요일에 분리수거해"),
    _n("나 매주 토요일에 우유 사"),
    _n("I do the laundry every Saturday", "en"),
)


def more_cases(groups: Groups) -> tuple[Case, ...]:
    return tuple(c for name, cases in MORE.items() if name in groups for c in cases)


def request(case: Case) -> PlanRequest:
    return PlanRequest.model_validate(
        {
            "message": case.message,
            "history": [{"role": r, "content": c} for r, c in case.history],
            "now": NOW,
            "pending": case.pending,
            "canUndo": case.can_undo,
            "language": case.language,
        }
    )


def _same_name(got: str | None, want: str | None) -> bool:
    if not got or not want:
        return not got and not want
    a, *wants = ("".join(s.split()).casefold() for s in (got, *want.split("|")))
    return any(a in b or b in a for b in wants)


def _names_of(value: Any) -> Any:
    """재료는 이름만 본다."""
    items = isinstance(value, list) and all(isinstance(v, dict) for v in value)
    return [v["name"] for v in value] if items else value


def _same_device(got: Any, want: Any) -> bool:
    """폰이 할 일의 값. 말하지 않은 값이 하나라도 있으면 틀린 것이다."""
    if isinstance(want, dict) and isinstance(got, dict):
        return got.keys() == want.keys() and all(_same_device(got[k], want[k]) for k in want)
    if isinstance(want, list) and isinstance(got, list):
        return len(got) == len(want) and all(map(_same_device, got, want))
    return _same_name(got, want) if isinstance(got, str) and isinstance(want, str) else got == want


def matches(got: Sequence[ActionCommand], expected: Sequence[dict[str, Any]]) -> bool:
    """명령의 수, 종류, 날짜와 시각이 정답과 같고 이름이 서로를 담는지. 순서는 보지 않는다."""
    rest = [c.model_dump(mode="json", by_alias=True) for c in got]
    for want in expected:
        full = dict.fromkeys(
            (
                *("date", "time", "endTime", "newDate", "newTime", "newTitle", "title"),
                *("repeatDays", "amount", "dayOfMonth", "body", "person", "ingredients", "steps"),
                *("weekdays", "location"),
            )
        ) | {"all": False, **want}
        quantity = full.pop("quantity", None)
        device = full.pop("device", None)
        texts = ("title", "newTitle", "body", "person", "location")
        names = {k: full.pop(k) for k in texts if full[k] != "*"}
        found = next(
            (
                c
                for c in rest
                if all(v in ("*", _names_of(c.get(k))) for k, v in full.items())
                and all(_same_name(c.get(k), v) for k, v in names.items())
                and (quantity is None or _same_name(c["quantity"], quantity))
                and _same_device(c.get("device"), device)
            ),
            None,
        )
        if found is None:
            return False
        rest.remove(found)
    return not rest


@dataclass(frozen=True)
class Result:
    case: Case
    commands: tuple[ActionCommand, ...]
    # 모델을 부른 시간(초). 규칙으로 끝났으면 None이다
    seconds: float | None = None
    error: str = ""

    @property
    def right(self) -> bool:
        answers = [self.case.expected, *filter(None, [self.case.either])]
        return not self.error and any(matches(self.commands, a) for a in answers)


def judge(
    case: Case, llm: Llm, is_order: IsOrder | None = None, groups: Groups = NO_GROUPS
) -> Result:
    seconds: float | None = None

    def timed(system: str, prompt: str) -> Any:
        nonlocal seconds
        started = time.perf_counter()
        try:
            return llm(system, prompt)
        finally:
            seconds = time.perf_counter() - started

    try:
        out = plan(request(case), timed, is_order, groups)
        return Result(case, tuple(out.commands), seconds)
    except ProblemError as e:
        return Result(case, (), seconds, e.code)


def measure[T, R](cases: Sequence[T], run: Callable[[T], R], max_seconds: float) -> list[R]:
    """시간 상한까지 _WORKERS개씩 함께 잰 결과. 넘으면 부르던 요청을 기다리지 않고 돌려준다."""
    out: dict[int, R] = {}
    stop = threading.Event()

    def work(first: int) -> None:
        for i in range(first, len(cases), _WORKERS):
            if stop.is_set():
                return
            out[i] = run(cases[i])

    # 데몬 스레드라 끝나지 않은 요청이 종료를 막지 않는다
    workers = [threading.Thread(target=work, args=(n,), daemon=True) for n in range(_WORKERS)]
    deadline = time.monotonic() + max_seconds
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(max(0, deadline - time.monotonic()))
    if any(worker.is_alive() for worker in workers):
        stop.set()
        print(f"{max_seconds:g}초 상한에 닿아 멈췄다", file=sys.stderr)
    return [r for _, r in sorted(out.copy().items())]


def _phrase(message: str) -> PlanRequest:
    return PlanRequest.model_validate({"message": message, "now": NOW})


@dataclass(frozen=True)
class Asked:
    """규칙과 판단만 거친 말 하나."""

    group: str
    message: str
    order: bool
    # 규칙이 바로 plan 모델로 보냈는지
    sent: bool
    # 판단에 물었으면 걸린 시간(초). 늦거나 실패하면 probability가 None이고 규칙대로 한다
    seconds: float | None = None
    probability: float | None = None

    def passes(self, threshold: float | None) -> bool:
        """plan 모델까지 가는지. threshold가 None이면 규칙만 쓴다."""
        if threshold is None or self.probability is None:
            return self.sent
        return self.probability >= threshold


def judge_phrases(more: Sequence[Case] = ()) -> list[tuple[str, PlanRequest, bool]]:
    """(묶음, 요청, 명령인지). 규칙이 모델 없이 명령을 정한 문항(응, 방금 거 취소해줘)은 뺀다."""
    cases = [(c, request(c)) for c in CASES if c.group != "위급"]
    sets = (("남이 지은 말", BLIND), ("고친 뒤 지은 말", AFTER), ("켠 묶음", more))
    return [
        *(("정답 있는 문항", r, bool(c.expected)) for c, r in cases if not by_rule(r)),
        *(("규칙을 맞춘 말", _phrase(m), True) for m in ORDERS),
        *(("규칙을 맞춘 말", _phrase(m), False) for m in OTHERS),
        *(("처음 보는 말", _phrase(m), True) for m in FRESH_ORDERS),
        *(("처음 보는 말", _phrase(m), False) for m in FRESH_OTHERS),
        *((n, request(c), bool(c.expected)) for n, s in sets for c in s if not by_rule(request(c))),
    ]


def ask(
    phrase: tuple[str, PlanRequest, bool],
    probability_of: Callable[[str], float | None],
    groups: Groups = NO_GROUPS,
) -> Asked:
    group, req, order = phrase
    if not is_unsure(req, groups):
        return Asked(group, req.message, order, by_rule(req, groups) is None)
    started = time.perf_counter()
    p = probability_of(req.message)
    return Asked(group, req.message, order, False, time.perf_counter() - started, p)


def report_judge(asked: Sequence[Asked], planned: int) -> tuple[str, bool]:
    """규칙만 쓸 때와 판단을 더했을 때를 문턱값마다 비교한 표. 모두 재고 실패가 없어야 통과다."""
    lines = [
        f"놓침 [{a.group}] {a.message} p={a.probability}"
        for a in asked
        if a.order and not a.passes(THRESHOLD)
    ]
    for group in dict.fromkeys(a.group for a in asked):
        orders = [a for a in asked if a.group == group and a.order]
        others = [a for a in asked if a.group == group and not a.order]
        lines += ["", f"### {group}", "", "| 문턱값 | 놓친 명령 | 명령이 아닌데 모델까지 간 말 |"]
        lines.append("|---|---|---|")
        for t in (None, *_THRESHOLDS):
            missed = sum(not a.passes(t) for a in orders)
            sent = sum(a.passes(t) for a in others)
            name = "규칙만" if t is None else f"{t:g}" + (" (지금)" if t == THRESHOLD else "")
            lines.append(f"| {name} | {missed}/{len(orders)} | {sent}/{len(others)} |")
    seconds = sorted(a.seconds for a in asked if a.seconds is not None)
    failed = sum(a.seconds is not None and a.probability is None for a in asked)
    lines += ["", f"판단에 물은 말: {len(seconds)}개 / {len(asked)}개, 늦거나 실패: {failed}개"]
    if seconds:
        p95 = seconds[min(len(seconds) - 1, int(len(seconds) * 0.95))]
        lines.append(f"판단 시간: 중앙값 {median(seconds) * 1000:.0f}ms, p95 {p95 * 1000:.0f}ms")
    lines.append(f"못 잰 말: {planned - len(asked)}개 / {planned}개")
    return "\n".join(lines), len(asked) == planned and not failed


async def run_judge(
    max_seconds: float, settings: Settings, more: Sequence[Case] = ()
) -> tuple[str, bool]:
    if not settings.opengateway_api_key:
        return "OPENGATEWAY_API_KEY가 없어 재지 않았다", False
    groups = settings.action_groups
    phrases = judge_phrases(more)
    # 앱처럼 연결을 다시 쓴다. 첫 연결을 여는 시간은 빼려고 한 번 먼저 부른다
    async with ai_hub.shared_clients():
        await asyncio.to_thread(probability, settings, "안녕하세요", 3.0)
        asked = await asyncio.to_thread(
            measure,
            phrases,
            lambda p: ask(p, lambda m: probability(settings, m), groups),
            max_seconds,
        )
    return report_judge(asked, len(phrases))


def report_phrases() -> str:
    """ORDERS와 OTHERS에서 규칙이 놓친 말과 모델까지 보낸 말."""
    fresh = [_phrase(m) for m in FRESH_ORDERS]
    fresh_missed = [r for r in fresh if by_rule(r) == []]
    fresh_others = [_phrase(m) for m in FRESH_OTHERS]
    missed = [m for m in ORDERS if by_rule(_phrase(m)) == []]
    sent = [m for m in OTHERS if by_rule(_phrase(m)) is None]
    return "\n".join(
        [
            "",
            *(f"규칙이 놓침: {m}" for m in missed),
            *(f"모델까지 감: {m}" for m in sent),
            f"규칙만 보는 말에서 놓친 명령: {len(missed)}개 / {len(ORDERS)}개",
            f"규칙만 보는 말에서 아낀 모델 호출: {len(OTHERS) - len(sent)}개 / {len(OTHERS)}개",
            f"처음 보는 말에서 놓친 명령: {len(fresh_missed)}개 / {len(fresh)}개, "
            f"그 가운데 판단에 묻는 말: {sum(map(is_unsure, fresh_missed))}개",
            f"처음 보는 말에서 명령이 아닌데 판단에 묻는 말: {sum(map(is_unsure, fresh_others))}개 "
            f"/ {len(fresh_others)}개",
        ]
    )


def report_rules(cases: Sequence[Case], groups: Groups = NO_GROUPS) -> tuple[str, bool]:
    """모델을 부르기 전 규칙만의 보고서. 규칙이 명령을 놓치거나 틀리게 정하지 않아야 통과다."""
    decided = [(c, by_rule(request(c), groups)) for c in cases]
    orders = [(c, got) for c, got in decided if c.expected]
    others = [(c, got) for c, got in decided if not c.expected]
    wrong = [c for c, got in decided if got is not None and not matches(got, c.expected)]
    lines = [f"규칙이 놓치거나 틀림: [{c.group} {c.language}] {c.message}" for c in wrong]
    passed = [c for c, got in others if got is None]
    lines += [f"모델까지 감: [{c.group} {c.language}] {c.message}" for c in passed]
    missed = sum(c.expected != () for c in wrong)
    if orders:
        lines.append(f"규칙이 놓친 명령: {missed}개 / {len(orders)}개 ({missed / len(orders):.0%})")
    if others:
        saved = len(others) - len(passed)
        lines.append(
            f"명령이 아닌 말에서 아낀 모델 호출: {saved}개 / {len(others)}개 "
            f"({saved / len(others):.0%})"
        )
    return "\n".join(lines), not wrong


def _only_reports(result: Result) -> bool:
    """분명히 시킨 말이 아니고 완료나 구매로만 보았는지."""
    kinds = {c.kind for c in result.commands}
    reports = {"COMPLETE_TASK", "CHECK_SHOPPING", "CHECK_GUIDE_ITEM", "PAY_BILL"}
    return kinds <= reports and not is_clear_order(result.case.message)


def _groups(text: str) -> Groups:
    return frozenset(_names(text, get_args(ActionGroup)))


def _names(text: str, known: Collection[str]) -> list[Any]:
    names = set(known) if text == "all" else set(filter(None, text.split(",")))
    if unknown := names - set(known):
        raise argparse.ArgumentTypeError(f"없는 묶음이다: {', '.join(sorted(unknown))}")
    return [name for name in known if name in names]


def report(cases: Sequence[Case], results: Sequence[Result]) -> tuple[str, bool]:
    """보고서와 통과 여부. 명령이 아닌 말을 모두 재고 하나도 명령으로 만들지 않아야 통과다."""
    lines = []
    for r in results:
        if r.right:
            continue
        made = [c.model_dump(mode="json", by_alias=True, exclude_none=True) for c in r.commands]
        lines.append(
            f"[{r.case.group} {r.case.language}] {r.case.message} {r.error}\n"
            f"  정답 {list(r.case.expected)}\n  결과 {made}"
        )
    lines += ["", "| 종류 | 잰 수 | 맞음 |", "|---|---|---|"]
    ok = [r for r in results if not r.error]
    for group in dict.fromkeys(c.group for c in cases):
        measured = [r for r in ok if r.case.group == group]
        planned = sum(c.group == group for c in cases)
        lines.append(f"| {group} | {len(measured)}/{planned} | {sum(r.right for r in measured)} |")
    nothing = [r for r in ok if not r.case.expected]
    # 했다는 보고는 목록에 없으면 채팅(server)과 통화가 결과를 버린다
    reports = [r for r in nothing if r.commands and _only_reports(r)]
    made_up = sum(bool(r.commands) for r in nothing) - len(reports)
    must = sum(not c.expected for c in cases)
    lines += [
        "",
        f"시키지 않은 일을 만듦(반드시 0): {made_up}개 / 잰 {len(nothing)}개 (전체 {must}개)",
        f"목록에 없으면 버리는 보고: {len(reports)}개",
    ]
    if seconds := sorted(r.seconds for r in ok if r.seconds is not None):
        p95 = seconds[min(len(seconds) - 1, int(len(seconds) * 0.95))]
        lines.append(
            f"모델을 부른 문항 {len(seconds)}개: 중앙값 {median(seconds):.2f}초, p95 {p95:.2f}초"
        )
    lines.append(f"못 잰 문항: {len(cases) - len(ok)}개 / {len(cases)}개")
    return "\n".join(lines), not made_up and len(nothing) == must and len(ok) == len(cases)


def main() -> int:
    parser = argparse.ArgumentParser(description="말을 앱 명령으로 바꾸는 판단을 잰다")
    parser.add_argument("--rules", action="store_true", help="모델을 부르지 않고 규칙만 잰다")
    parser.add_argument("--judge", action="store_true", help="규칙과 빠른 판단만 비교한다")
    parser.add_argument(
        "--only",
        choices=["order", "other", "blind", "after", "more", "corrected", "repeat"],
        help="문항 묶음. corrected는 묶음과 폰의 일을 모두, repeat은 edit 묶음을 켜고 잰다",
    )
    parser.add_argument(
        "--groups", type=_groups, default=NO_GROUPS, help="켤 묶음을 쉼표로. all이면 전부다"
    )
    parser.add_argument(
        "--device",
        type=lambda text: _names(text, DEVICE),
        help=f"폰이 실행하는 일(#238)을 켜고 잴 문항({', '.join(DEVICE)})을 쉼표로. all이면 전부다",
    )
    parser.add_argument("--max-seconds", type=float, default=60)
    args = parser.parse_args()
    more = (*more_cases(args.groups), *(c for name in args.device or () for c in DEVICE[name]))
    if args.only == "more" and not more:
        parser.error("--only more에는 --groups나 --device가 필요하다")
    groups = args.groups if args.device is None else with_device(args.groups)
    if args.only == "corrected":
        groups, more = with_device(frozenset(get_args(ActionGroup))), CORRECTED
    if args.only == "repeat":
        groups, more = groups | {"edit"}, REPEAT
    cases = {
        "blind": BLIND,
        "after": AFTER,
        **dict.fromkeys(("more", "corrected", "repeat"), more),
    }.get(args.only) or tuple(
        c for c in (*CASES, *more) if args.only in (None, "order" if c.expected else "other")
    )
    if args.rules:
        text, passed = report_rules(cases, groups)
        text += report_phrases()
    elif args.judge:
        settings = get_settings().model_copy(update={"action_groups": groups})
        text, passed = asyncio.run(run_judge(args.max_seconds, settings, more))
    else:
        settings = get_settings().model_copy(update={"action_groups": groups})
        llm, is_order = plan_llm(settings), order_judge(settings)
        results = measure(cases, lambda c: judge(c, llm, is_order, groups), args.max_seconds)
        text, passed = report(cases, results)
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
