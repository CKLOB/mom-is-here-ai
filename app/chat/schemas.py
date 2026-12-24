from typing import Annotated, Literal

from pydantic import Field, field_validator

from app.actions.results import ActionResult
from app.knowledge.sources import Category
from app.language import LanguageModel
from app.life import LifeContext, MemoryFact
from app.prompt import clean_user_text
from app.schemas import CamelModel
from app.style import StyleId


class ChatTurn(CamelModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ParentProfileItem(CamelModel):
    """clone ProfileItem과 같은 모양에 server의 항목 id를 더한다."""

    id: str = Field(min_length=1, max_length=100, description="server의 프로필 항목 id")
    text: str = Field(min_length=1, max_length=500, description="부모가 승인한 항목 요약")
    quotes: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(
        min_length=1,
        max_length=5,
        description="부모 답변 원문 인용. AI는 이것만 부모 말로 인용한다",
    )


ProfileItems = Annotated[list[ParentProfileItem], Field(default=[], max_length=20)]


class ParentProfile(CamelModel):
    label: Literal["엄마", "아빠"] = Field(description="답변에서 부를 부모 호칭")
    lifestyle_tips: ProfileItems
    advice: ProfileItems
    expression_traits: ProfileItems


class CustomPersona(CamelModel):
    """사용자가 직접 설정한 AI 페르소나."""

    name: str = Field(min_length=1, max_length=20, description="사용자가 설정한 캐릭터 이름")
    relation_label: str = Field(
        min_length=1,
        max_length=10,
        description="사용자가 설정한 관계 호칭 (예: 엄마, 아빠, 할머니)",
    )
    traits: str | None = Field(
        default=None,
        max_length=500,
        description="말버릇·성격·자주 하는 말 등 캐릭터 특징",
    )

    @field_validator("name", "relation_label")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not clean_user_text(value, max_length=len(value)):
            raise ValueError("공백이나 제어문자만으로 이루어질 수 없습니다")
        return value


class ChatRequest(LanguageModel):
    message: str = Field(min_length=1, max_length=2000, description="이번 사용자 메시지")
    history: list[ChatTurn] = Field(
        default=[], max_length=20, description="최근 대화. 오래된 것부터. server가 고른다"
    )
    style: StyleId = Field(description="안내 스타일 (AI-02)")
    parent_profile: ParentProfile | None = Field(
        default=None, description="부모가 승인한 프로필 (AI-03). 없으면 기본 엄빠 AI로 답한다"
    )
    custom_persona: CustomPersona | None = Field(
        default=None,
        description=(
            "사용자 지정 페르소나. parentProfile과 함께 오면 캐릭터 설정은 customPersona가 우선한다"
        ),
    )
    family_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "주면 이 가족이 승인한 팁·레시피(KNW-03)도 찾아 근거로 쓴다. 없으면 공통 지식만 쓴다"
        ),
    )
    life_context: LifeContext | None = Field(
        default=None,
        description="사용자 본인의 생활 정보. 통화와 같은 모양이다. 없으면 쓰지 않는다",
    )
    remember: bool = Field(
        default=False,
        description="true면 이번 메시지에서 사용자가 말한 오래가는 생활 사실을 memories로 돌려준다",
    )
    action_results: list[ActionResult] | None = Field(
        default=None,
        max_length=50,
        description=(
            "이번 메시지가 시킨 일을 server가 실행한 결과. 있으면 답변은 여기 적힌 사실만 말한다. "
            "plan이 실패했으면 FAILED 결과를 넣는다. "
            "되돌리기나 확인의 결과는 명령보다 많을 수 있다. 없거나 비면 지금과 같다"
        ),
    )
    actions_truncated: bool = Field(
        default=False,
        description=(
            "`/v1/actions/plan`의 `truncated` 그대로. true면 답변이 나머지는 하지 못했다고 "
            "말한다. actionResults가 없으면 쓰지 않는다"
        ),
    )
    can_search: bool = Field(
        default=False,
        description=(
            "true면 밖의 사실을 물은 말에 웹에서 찾아 답한다. 메시지 하나에 많아야 한 번이다. AI의 "
            "WEB_SEARCH가 꺼져 있으면 false와 같다"
        ),
    )


class ChatDelta(CamelModel):
    """SSE `delta` 이벤트. 답변 텍스트 조각이다. 이어 붙이면 답변 전체가 된다."""

    text: str


class ChatSource(CamelModel):
    origin: Literal["common"] = Field(description="공통 지식")
    id: str = Field(description="공통 지식 청크 id")
    title: str
    category: Category
    source_name: str
    source_url: str


class ProfileSource(CamelModel):
    origin: Literal["parentProfile"] = Field(description="승인된 부모 프로필")
    id: str = Field(description="부모 프로필 항목 id")
    label: Literal["엄마", "아빠"]
    text: str = Field(description="항목 요약")


class FamilySource(CamelModel):
    origin: Literal["family"] = Field(description="가족이 승인한 팁·레시피")
    id: str = Field(description="server가 준 가족 지식 itemId")
    kind: Literal["tip", "recipe"]
    title: str


class WebSource(CamelModel):
    """요청의 canSearch가 true일 때만 온다. 앱은 누를 수 있는 링크로 보여 준다."""

    origin: Literal["web"] = Field(description="방금 웹에서 찾은 글")
    title: str
    url: str = Field(description="http나 https 주소")


class AskParent(CamelModel):
    """실제 부모에게 질문 전달 제안 (CON-03). server는 사용자가 승인한 뒤에만 보낸다."""

    question: str = Field(description="부모에게 보낼 질문. 자녀가 부모에게 묻는 말투로 다듬었다")
    reason: str = Field(description="제안 이유. 사용자에게 보여 준다")


class TaskCandidate(CamelModel):
    # 구조화 출력 스키마로도 쓰므로 길이 제약을 두지 않는다. 길이는 프롬프트로 정한다
    title: str = Field(description="작업 이름 (예: 수건 삶기)")
    due_hint: str | None = Field(
        default=None,
        description=(
            "답변에 나온 시점 표현 그대로 (예: 오늘 저녁, 이번 주말). 날짜 계산은 server가 한다"
        ),
    )


class ChatDone(CamelModel):
    """SSE `done` 이벤트. 스트림의 마지막 이벤트다."""

    sources: list[
        Annotated[
            ChatSource | FamilySource | ProfileSource | WebSource, Field(discriminator="origin")
        ]
    ] = Field(
        description=(
            "답변 근거. 공통 지식과 가족 지식은 검색해 넘긴 것 전부, 부모 프로필은 답변이 쓴 "
            "것으로 추출된 항목만, 웹에서 찾은 글은 최대 3개. 날씨와 환율은 찾았어도 웹 출처가 "
            "없을 수 있다"
        )
    )
    task_candidates: list[TaskCandidate] = Field(description="사용자가 작업으로 등록할 만한 일")
    ask_parent: AskParent | None = Field(
        default=None,
        description=(
            "부모 연결(familyId나 parentProfile)이 있는데 가족 지식과 부모 프로필이 이 질문을 "
            "다루지 못했을 때만 있다. 자동으로 보내지 않는다"
        ),
    )
    memories: list[MemoryFact] = Field(
        default=[],
        exclude_if=lambda v: not v,
        description="요청의 remember가 true이고 남길 사실이 있을 때만 있다. 저장은 server가 한다",
    )
    searched: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "이번 답에서 웹 검색을 실제로 보냈을 때만 있고 true다. 찾지 못했거나 시간이 넘었어도 "
            "있다. server가 하루 한도를 셀 때 쓴다"
        ),
    )
