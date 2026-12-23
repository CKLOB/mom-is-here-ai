"""냉장고 사진 모델 비교 (#169).

공개 라이선스 사진을 앱과 같은 경로(메타데이터 제거, 프롬프트, 응답 검증, 안전 필터)로 여러 모델에
보내 재료 누락, 지어낸 재료, 확인 필요 표시, 시간, 비용을 잰다. 대체 모델 없이 재므로 실패가 그대로
보인다. 읽는 법과 켜는 절차: docs/bench/fridge-models.md

실행:
  uv run python -m evals.fridge_models --dry-run
  uv run python -m evals.fridge_models
  uv run python -m evals.fridge_models --baseline --runs 1

사진은 처음 실행할 때 Wikimedia Commons에서 out/fridge_models/photos/로 받는다. 사용자의 사진은 넣지
않는다. 키(환경변수 또는 .env): OPENGATEWAY_API_KEY. --baseline은 AI_HUB_API_KEY도 쓴다.
"""

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from threading import Lock, local
from unittest.mock import patch

import httpx
from pydantic import SecretStr

from app import ai_hub
from app.config import Settings
from app.fridge.router import recognize_photo
from app.fridge.schemas import IngredientCandidate
from app.fridge.service import _sniff
from app.llm import Image
from evals.call_latency import percentile
from evals.reply_models import PRICES as _REPLY_PRICES
from evals.task_models import Usage, _price
from evals.turn_end import _error_name, _table

# .gitignore에 있는 폴더다
OUT = Path(__file__).resolve().parent.parent / "out" / "fridge_models"
# 이미지 입력을 받는 모델. 100만 토큰당 USD (https://apis.opengateway.ai/v1/models, 2026-12-23)
MODELS = (
    "openai/gpt-6-luna",
    "openai/gpt-6.1-terra",
    "google/gemini-3.1-flash-lite",
    "anthropic/claude-haiku-5-5",
)
PRICES = _REPLY_PRICES | {"openai/gpt-6.1-terra": (1.0, 5.0)}
# 사진 한 장의 최대 비용 어림: 앱처럼 두 번까지 부르고, 사진과 지시문은 1만 토큰으로 넉넉히 잡는다
_MAX_CALLS, _MAX_INPUT_TOKENS, _MAX_OUTPUT_TOKENS = 2, 10_000, 2048
_COMMONS = "https://thumb.wikimedia.org/wikipedia/commons/thumb"


@dataclass(frozen=True)
class Photo:
    name: str
    file: str  # Commons의 파일 이름
    license: str
    author: str
    url: str
    # 분명히 보이는 재료. 하나마다 맞다고 볼 이름들이다
    must: tuple[tuple[str, ...], ...] = ()
    # 가려졌거나 포장이라 적어도, 안 적어도 되는 것
    may: tuple[str, ...] = ()

    @property
    def page(self) -> str:
        return f"https://commons.wikimedia.org/wiki/File:{self.file}"


def _photo(
    name: str,
    folder: str,
    file: str,
    license: str,
    author: str,
    must: tuple[tuple[str, ...], ...] = (),
    may: tuple[str, ...] = (),
    width: int = 1920,
) -> Photo:
    # 원본은 몇 장만 받아도 10분 막힌다. 축소본은 앱이 줄여 보내는 사진과 크기도 비슷하다
    url = f"{_COMMONS}/{folder}/{file}/{width}px-{file}"
    return Photo(name, file, license, author, url, must, may)


# 정답은 사람이 아니라 이 이슈를 작업한 에이전트가 사진을 보고 적었다
PHOTOS = (
    _photo(
        "채소 칸",
        "e/e3",
        "Open_crisper_drawers.jpg",
        "CC BY-SA 4.0",
        "Yoninah",
        must=(
            ("오렌지", "귤", "자몽", "감귤", "만다린"),
            ("사과",),
            ("당근",),
            ("가지",),
            ("오이",),
            ("애호박", "주키니", "호박"),
        ),
        may=("콜라", "음료", "음료수", "물", "생수", "상추", "시금치", "잎채소", "채소", "야채")
        + ("고추", "피망", "허브", "토마토", "파프리카", "브로콜리", "딸기", "반찬", "샐러드"),
    ),
    _photo(
        "음료와 가공식품",
        "0/09",
        "Food_into_a_refrigerator_-_20111002.jpg",
        "CC0",
        "Bretwa",
        must=(
            ("달걀", "계란"),
            ("요거트", "요구르트"),
            ("음료", "음료수", "주스", "쥬스", "소다", "오랑지나", "사이다", "환타", "에이드"),
        ),
        may=("치즈", "당근", "당근채", "샐러드", "햄", "소시지", "베이컨", "생선", "연어", "버터")
        + ("빵", "물", "생수", "우유", "디저트", "푸딩", "초콜릿", "반죽", "파이지", "고기", "피자")
        + ("필레", "필레트", "훈제연어", "바게트", "샌드위치", "살라미", "커스터드", "생지"),
    ),
    _photo(
        "문 쪽 소스",
        "f/fd",
        "Fridge_contents.jpg",
        "CC BY-SA 4.0",
        "Panamitsu",
        must=(("버터",), ("케첩", "케찹", "토마토소스"), ("치즈",), ("마늘",)),
        may=("소스", "마요네즈", "머스터드", "겨자", "시럽", "토핑", "캐러멜", "카라멜", "요거트")
        + (
            "요구르트",
            "드레싱",
            "간장",
            "피클",
            "올리브",
            "잼",
            "식초",
            "크림",
            "주스",
            "아이올리",
        ),
    ),
    _photo(
        "과일 하나",
        "0/09",
        "Empty_fridge.jpg",
        "CC BY-SA 3.0",
        "matthew098",
        must=(("오렌지", "귤", "레몬", "감귤", "자몽"),),
    ),
    _photo(
        "포장 식품",
        "f/f0",
        "2022-05-04_13_00_22_Interior_of_an_old_Kenmore_refrigerator-freezer_in_the_Franklin_"
        "Farm_section_of_Oak_Hill%2C_Fairfax_County%2C_Virginia.jpg",
        "CC BY-SA 4.0",
        "Famartin",
        must=(("요거트", "요구르트"), ("베이글", "빵")),
        may=("달걀", "계란", "젤리", "젤로", "푸딩", "마가린", "버터", "스프레드", "레몬즙", "레몬")
        + ("레몬주스", "우유", "음료", "크리머", "커피크림", "시럽", "주스", "감자", "감자튀김")
        + (
            "테이터토츠",
            "너겟",
            "치즈",
            "과자",
            "스낵",
            "고기",
            "닭고기",
            "두부",
            "소스",
            "사과소스",
        ),
    ),
    _photo(
        "한식 반찬",
        "4/4c",
        "Five_different_Kimchi.jpg",
        "CC0",
        "Brücke-Osteuropa",
        must=(
            ("깍두기", "무김치", "석박지", "섞박지"),
            ("오이김치", "오이소박이", "오이무침", "오이"),
        ),
        # "김치"는 오이김치의 말끝과도 맞아 배추김치를 찾았는지 가리지 못한다
        may=(
            "김치",
            "겉절이",
            "무생채",
            "생채",
            "무침",
            "무",
            "배추",
            "당근",
            "파",
            "쪽파",
            "대파",
            "국",
            "국물",
        )
        + (
            "부추",
            "나물",
            "청경채",
            "시금치",
            "애호박",
            "채소",
            "갓",
            "미나리",
            "열무",
            "고춧가루",
        ),
    ),
    _photo("빈 냉장고", "b/b0", "0416999-2k.JPG", "CC BY-SA 3.0", "Kshew12"),
    _photo("책상", "6/63", "CleancubicleSouth20050109.jpg", "Public domain", "AlainV", width=1280),
)


@dataclass(frozen=True)
class Outcome:
    model: str
    photo: str
    must: int  # 사진에 분명히 보이는 재료 수. 0이면 음식이 없는 사진이다
    seconds: float
    calls: int
    cost: float
    found: int = 0
    missed: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)
    uncertain: int = 0
    sure_invented: int = 0
    error: str = ""
    output: list[dict[str, object]] = field(default_factory=list)


def _key(name: str) -> str:
    return re.sub(r"\([^)]*\)|\W", "", name)


def _matches(item: IngredientCandidate, names: Sequence[str]) -> bool:
    # ponytail: 말끝만 비교한다("빨간 사과"는 사과, "사과주스"는 아니다). 목록에 없는 다른 이름은
    # 지어낸 것으로 센다. 보고서의 목록을 사람이 읽고 may에 더한다
    return _key(item.name).endswith(tuple(_key(n) for n in names))


def score(
    photo: Photo, items: Sequence[IngredientCandidate]
) -> tuple[list[str], list[IngredientCandidate]]:
    """(놓친 재료, 사진에 없는 재료)."""
    missed = [names[0] for names in photo.must if not any(_matches(i, names) for i in items)]
    known = (*photo.may, *(n for names in photo.must for n in names))
    return missed, [i for i in items if not _matches(i, known)]


# 모델마다 스레드 하나다. 함께 쓰는 클라이언트의 응답을 그 스레드가 재는 사진에 붙인다
_current = local()


@contextmanager
def recording() -> Iterator[None]:
    """앱의 호출에서 비용을 읽는다."""
    hooks = {"response": [lambda response: _current.usage.record(response)]}
    with httpx.Client(event_hooks=hooks) as client, patch.object(ai_hub, "_shared", client):
        yield


def measure(
    settings: Settings, model: str, photo: Photo, image: Image, price: tuple[float, float] | None
) -> Outcome:
    usage = _current.usage = Usage(price)
    started = time.perf_counter()
    items: list[IngredientCandidate] = []
    error = ""
    try:
        items = recognize_photo(image, "ko", settings).ingredients
    except Exception as e:  # 한 장의 실패로 나머지를 버리지 않는다
        error = _error_name(e)
    seconds = time.perf_counter() - started
    missed, invented = score(photo, items)
    return Outcome(
        model=model,
        photo=photo.name,
        must=len(photo.must),
        seconds=seconds,
        calls=usage.calls,
        cost=usage.cost,
        found=len(items),
        missed=missed,
        invented=[i.name for i in invented],
        uncertain=sum(i.uncertain for i in items),
        sure_invented=sum(not i.uncertain for i in invented),
        error=error,
        output=[i.model_dump() for i in items],
    )


class Limits:
    """모든 모델이 함께 쓰는 비용과 시간의 상한. 부르기 전에 최대 비용을 잡아 둔다."""

    def __init__(self, max_cost: float, max_seconds: float) -> None:
        self._cost_left = max_cost
        self._ends = time.perf_counter() + max_seconds
        self._lock = Lock()
        self.stopped = ""

    def reserve(self, worst: float) -> bool:
        with self._lock:
            if time.perf_counter() > self._ends:
                self.stopped = "시간"
            elif worst > self._cost_left:
                self.stopped = "비용"
            else:
                self._cost_left -= worst
                return True
            return False

    def settle(self, worst: float, outcome: Outcome) -> None:
        # 응답이 없으면(시간 초과) 얼마가 나갔는지 몰라 최대로 둔다
        with self._lock:
            self._cost_left += worst - outcome.cost if outcome.calls else 0.0


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.0%})" if total else "0/0"


def format_report(outcomes: Sequence[Outcome]) -> str:
    rows = []
    for model in dict.fromkeys(o.model for o in outcomes):
        group = [o for o in outcomes if o.model == model]
        ok = [o for o in group if not o.error]
        blank = [o for o in ok if not o.must]
        seconds = [o.seconds for o in group]
        found = sum(o.found for o in ok)
        # 실패한 사진에서는 재료를 하나도 찾지 못한 것이다
        missed = sum(o.must if o.error else len(o.missed) for o in group)
        rows.append(
            f"{model} | {len(ok)}/{len(group)} | {_rate(missed, sum(o.must for o in group))} "
            f"| {_rate(sum(len(o.invented) for o in ok), found)} "
            f"| {sum(bool(o.found) for o in blank)}/{len(blank)} "
            f"| {sum(o.uncertain for o in ok)}/{found} | {sum(o.sure_invented for o in ok)} "
            f"| {sum(o.calls for o in group) / len(group):.1f} "
            f"| {median(seconds):.2f} / {percentile(seconds, 90):.2f} / {max(seconds):.2f}초 "
            f"| ${sum(o.cost for o in group) / len(group) * 1000:.2f}"
        )
    head = "모델 | 성공 | 누락 | 지어냄 | 음식 없는 사진에서 지어냄 | 확인 필요 표시"
    head += " | 표시 없이 지어냄 | 평균 호출 수 | 시간 p50 / p90 / 최대 | 1,000장당 비용"
    return _table(head, rows)


def _details(outcomes: Sequence[Outcome]) -> str:
    return _table(
        "모델 | 사진 | 놓침 | 사진에 없거나 목록에 없는 이름 | 오류",
        [
            f"{o.model} | {o.photo} | {', '.join(o.missed)} | {', '.join(o.invented)} | {o.error}"
            for o in outcomes
            if o.missed or o.invented or o.error
        ],
    )


def _download(folder: Path) -> list[tuple[Photo, Image]]:
    """사진을 받아 둔다. 이미 받은 것은 다시 받지 않는다. 받지 못하면 ValueError다."""
    folder.mkdir(parents=True, exist_ok=True)
    photos: list[tuple[Photo, Image]] = []
    with httpx.Client(headers={"User-Agent": "fridge-photo-eval/1.0"}, timeout=30) as client:
        for photo in PHOTOS:
            path = folder / photo.url.rsplit("/", 1)[1][-80:]
            if not path.exists():
                response = client.get(photo.url)
                if response.status_code != 200 or not _sniff(response.content):
                    raise ValueError(f"{photo.name} (HTTP {response.status_code}) {photo.url}")
                path.write_bytes(response.content)
            data = path.read_bytes()
            if kind := _sniff(data):
                photos.append((photo, (kind, data)))
    return photos


def _settings(model: str) -> Settings | None:
    """model만 쓰는 설정. 빈 문자열은 지금 모델(AI Hub)이다. 키가 없으면 None이다."""
    base = Settings(service_token=SecretStr(os.environ.get("SERVICE_TOKEN") or "eval"))
    key = base.opengateway_api_key if model else base.ai_hub_api_key
    if not key:
        return None
    # 대체 모델이 답해 실패가 가려지지 않게 한쪽 키만 남긴다
    return base.model_copy(
        update={
            "llm_provider": "ai_hub",
            "ai_hub_api_key": None if model else key,
            "vision_model": model,
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="냉장고 사진 모델을 비교한다")
    parser.add_argument("--models", nargs="+", default=list(MODELS), help="OpenGateway 모델 ID")
    parser.add_argument("--runs", type=int, default=2, help="사진마다 부르는 횟수")
    parser.add_argument("--baseline", action="store_true", help="지금 모델(AI Hub)도 한 번씩 잰다")
    parser.add_argument("--max-cost", type=float, default=0.5, help="총비용 상한(USD)")
    parser.add_argument("--max-seconds", type=float, default=300, help="전체 시간 상한")
    parser.add_argument("--price", type=_price, action="append", default=[], help="모델=입력,출력")
    parser.add_argument("--dry-run", action="store_true", help="부르지 않고 계획만 본다")
    args = parser.parse_args(argv)
    prices = PRICES | dict(args.price)
    if unknown := [m for m in args.models if m not in prices]:
        parser.error(f"단가를 모르는 모델입니다. --price로 주세요: {', '.join(unknown)}")

    def worst(model: str) -> float:
        prompt, completion = prices.get(model, (0.0, 0.0))  # AI Hub는 단가를 모른다
        return _MAX_CALLS * (_MAX_INPUT_TOKENS * prompt + _MAX_OUTPUT_TOKENS * completion) / 1e6

    total = sum(worst(m) for m in args.models) * len(PHOTOS) * args.runs
    print(
        f"모델 {len(args.models)}개 × 사진 {len(PHOTOS)}장 × {args.runs}번, "
        f"최대 ${total:.3f}, 상한 ${args.max_cost:.2f}, {args.max_seconds:.0f}초"
    )
    for model in args.models:
        print(f"- {model}: 100만 토큰당 입력 ${prices[model][0]:g}, 출력 ${prices[model][1]:g}")
    if args.baseline:
        print(f"AI Hub는 최대 {len(PHOTOS) * _MAX_CALLS}번 부른다 (운영과 하루 한도 공유)")
    if args.dry_run:
        return 0

    plan: list[tuple[str, Settings, int]] = []
    for model, runs in [(m, args.runs) for m in args.models] + [("", 1)] * args.baseline:
        if settings := _settings(model):
            plan.append((model, settings, runs))
        else:
            print(f"SKIP: {'OPENGATEWAY' if model else 'AI_HUB'}_API_KEY가 없어 건너뜁니다.")
    if not plan:
        return 1
    try:
        photos = _download(OUT / "photos")
    except (ValueError, httpx.HTTPError) as e:
        print(f"사진을 받지 못했습니다. 10분 뒤 다시 실행하세요: {e}")
        return 1

    limits = Limits(args.max_cost, args.max_seconds)

    def run(model: str, settings: Settings, runs: int) -> list[Outcome]:
        outcomes = []
        for photo, image in photos * runs:
            if not limits.reserve(worst(model)):
                break
            name = model or settings.main_model
            outcomes.append(measure(settings, name, photo, image, prices.get(model)))
            limits.settle(worst(model), outcomes[-1])
        return outcomes

    # 모델끼리만 함께 부른다. 한 모델의 사진은 차례로 보내 시간이 부풀지 않게 한다
    with recording(), ThreadPoolExecutor(len(plan)) as pool:
        outcomes = [o for group in pool.map(lambda job: run(*job), plan) for o in group]

    cost = sum(o.cost for o in outcomes)
    report = f"총비용 ${cost:.4f} (AI Hub는 단가를 몰라 제외)"
    if limits.stopped:
        report += f"\n\n주의: {limits.stopped} 상한에 닿아 일부만 쟀습니다."
    print(f"\n{report}")
    if not outcomes:
        print("잰 것이 없습니다.")
        return 1
    report = f"{format_report(outcomes)}\n\n{report}\n\n{_details(outcomes)}"
    folder = OUT / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(report + "\n", encoding="utf-8")
    (folder / "results.json").write_text(
        json.dumps([asdict(o) for o in outcomes], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n{report}\n\n결과 저장: {folder}")
    return 1 if limits.stopped or any(o.error for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
